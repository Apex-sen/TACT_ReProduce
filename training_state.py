"""Source training protocol, reproducible epoch checkpoints and atomic weights."""

import hashlib
import json
import os
from pathlib import Path
import random
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
WEIGHT_NAMES = {'resnet34': 'resnet34-333f7ec4.pth', 'segformer-b0': 'segformer_b0_backbone_weights.pth'}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_initial_weights(path):
    """Only the pinned official PyTorch ResNet-34 archive needs the legacy TAR loader."""
    import tempfile
    import torch
    path = Path(path)
    if path.name == WEIGHT_NAMES['resnet34']:
        payload = path.read_bytes()
        # https://download.pytorch.org/models/resnet34-333f7ec4.pth
        if hashlib.sha256(payload).hexdigest() == '333f7ec4c6338da2cbed37f1fc0445f9624f1355633fa1d7eab79a91084c6cef':
            # The legacy reader requires fileno(). Use the exact bytes verified above.
            with tempfile.TemporaryFile() as archive:
                archive.write(payload)
                archive.seek(0)
                return torch.load(archive, map_location='cpu', weights_only=False)
        del payload
    return torch.load(path, map_location='cpu', weights_only=True)


def augmentation_protocol(benchmark):
    return {'name': 'no-geometry-v1' if benchmark == 'polyp' else 'paired-mask-nearest-v2',
            'transform_sha256': sha256_file(ROOT / benchmark / 'dataloaders' / 'transform.py')}


def read_train_record(checkpoint, benchmark, data, digest):
    """Verify provenance without requiring a training dataset on an evaluation-only machine."""
    from reproduction_metrics import domain_csvs
    path = checkpoint.with_name('train_complete.json')
    if not path.is_file():
        raise ValueError(f'Missing training completion marker: {path}')
    saved = json.loads(path.read_text(encoding='utf-8'))
    source = checkpoint.parent.name
    settings = saved.get('settings') if isinstance(saved, dict) else None
    if not isinstance(settings, dict) or not isinstance(settings.get('csv_sha256'), dict):
        raise ValueError(f'Invalid training record: {path}')
    if saved.get('checkpoint_sha256') != digest or saved.get('checkpoint') != str(checkpoint.resolve()):
        raise ValueError(f'Trained checkpoint path or SHA-256 mismatch: {checkpoint}')
    if (settings.get('source') != source or settings.get('benchmark') != benchmark
            or settings.get('data') != str(data) or settings.get('augmentation') != augmentation_protocol(benchmark)):
        raise ValueError(f'Training source, data path or augmentation changed: {path}. Use a new --name.')
    names = domain_csvs(source)
    if set(settings['csv_sha256']) != set(names):
        raise ValueError(f'Unexpected source CSVs: {path}')
    for name in names:
        if (data / name).is_file() and sha256_file(data / name) != settings['csv_sha256'][name]:
            raise ValueError(f'Source CSV changed since training: {data / name}')
    return saved


def training_profile(record):
    """Fields that must match across independently trained source domains."""
    return {key: value for key, value in record['settings'].items() if key not in ('source', 'csv_sha256')}


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_signature(config, csv_names, benchmark):
    keys = ('Source_Dataset', 'backbone', 'in_ch', 'out_ch', 'image_size', 'num_epochs', 'batch_size',
            'optimizer', 'lr_scheduler', 'lr', 'momentum', 'weight_decay', 'beta1', 'beta2', 'seed',
            'num_workers')
    signature = {key: getattr(config, key) for key in keys}
    signature['lossmap'] = sorted(config.lossmap)
    signature['dataset_root'] = os.path.abspath(config.dataset_root)
    signature['csv_sha256'] = {name: sha256_file(Path(config.dataset_root) / name) for name in csv_names}
    signature['benchmark'] = benchmark
    signature['augmentation'] = augmentation_protocol(benchmark)
    root = Path(os.environ.get('TACT_PRETRAINED_ROOT', ROOT / 'models' / 'pretrained'))
    backbone = 'segformer-b0' if config.backbone == 'b0' else config.backbone
    name = WEIGHT_NAMES.get(backbone, 'resnet50-19c8e357.pth' if backbone == 'resnet50' else None)
    if not name:
        raise ValueError(f'No pretrained file configured for {backbone}')
    signature['pretrained_sha256'] = sha256_file(root / name)
    return signature


def capture_rng_state():
    import numpy as np
    import torch
    # Store NumPy keys as ordinary integers so weights_only=True can load the state.
    algo, keys, pos, has_gauss, cached = np.random.get_state()
    state = {'torch': torch.get_rng_state(), 'python': random.getstate(),
             'numpy': (algo, keys.tolist(), pos, has_gauss, cached)}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    import numpy as np
    import torch
    torch.set_rng_state(state['torch'])
    random.setstate(state['python'])
    algo, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    if 'cuda' in state and torch.cuda.is_available():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count changed since the last checkpoint')
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_torch_save(payload, path):
    import torch
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_training_state(path, state):
    atomic_torch_save(state, path)


def load_training_state(path):
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception as error:
        raise ValueError(f'Incompatible or damaged training state {path}. '
                         'Use a new experiment name or restart with --no-resume.') from error


def resume_training(trainer):
    if not trainer.resume or not Path(trainer.state_path).is_file():
        return 0, float('inf'), 0
    state = load_training_state(trainer.state_path)
    if state['signature'] != trainer.signature:
        raise ValueError(f'{trainer.state_path}: training settings changed. Use a new experiment name.')
    epoch = state['epoch']
    if not 0 < epoch <= trainer.num_epochs:
        raise ValueError(f'Invalid completed epoch {epoch}')
    trainer.model.load_state_dict(state['model'])
    trainer.optimizer.load_state_dict(state['optimizer'])
    if trainer.scheduler is not None:
        trainer.scheduler.load_state_dict(state['scheduler'])
    restore_rng_state(state['rng'])
    print(f'Resuming source training after epoch {epoch}/{trainer.num_epochs}')
    return epoch, state['best_loss'], state['best_epoch']


def save_epoch_state(trainer, epoch, best_loss, best_epoch):
    if not trainer.resume or (epoch % trainer.state_every and epoch != trainer.num_epochs):
        return
    save_training_state(trainer.state_path, {
        'signature': trainer.signature, 'epoch': epoch,
        'model': trainer.model.state_dict(), 'optimizer': trainer.optimizer.state_dict(),
        'scheduler': trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
        'best_loss': float(best_loss), 'best_epoch': best_epoch, 'rng': capture_rng_state(),
    })
