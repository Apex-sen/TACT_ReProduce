import argparse
import os
from pathlib import Path
import subprocess
import sys

from reproduction_metrics import domain_csvs
from training_state import WEIGHT_NAMES


ROOT = Path(__file__).resolve().parent
TACT_REVISION = 'TACT-Official@90d15bc8b86fe907b7a3e7f0d00c469f00d223ea'
DOMAINS = {
    'OPTIC': ('RIM_ONE_r3', 'REFUGE', 'ORIGA', 'REFUGE_Valid', 'Drishti_GS'),
    'Prostate': ('BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL'),
    'polyp': ('BKAI', 'CVC-ClinicDB', 'ETIS-LaribPolypDB', 'Kvasir-SEG'),
}
DEFAULT_SIZES = {'OPTIC': 512, 'Prostate': 384, 'polyp': 352}
ENTRIES = {'train': 'train_source.py', 'source-only': 'baseline_only_source.py', 'tact': 'TACT.py'}


def configure_tact_device(device):
    """Route upstream .cuda() calls to the requested device in the test process."""
    import torch
    target = torch.device(device)
    if target.type == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        if torch.cuda.is_available():
            raise RuntimeError('Run CPU TACT in a fresh process with CUDA_VISIBLE_DEVICES empty')
    elif target.type == 'cuda' and target.index is not None:
        torch.cuda.set_device(target)


def main():
    parser = argparse.ArgumentParser(description='Run the TACT paper benchmarks in their published domain order.')
    parser.add_argument('benchmark', choices=DOMAINS)
    parser.add_argument('--data', required=True, type=Path, help='Directory containing the data CSVs')
    parser.add_argument('--models', required=True, type=Path, help='Directory containing the source checkpoints')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    parser.add_argument('--method', choices=[*ENTRIES, 'both'], default='both')
    parser.add_argument('--backbone', choices=['resnet34', 'segformer-b0'], default='resnet34')
    parser.add_argument('--source', help='One source domain. Omit to evaluate every source domain.')
    parser.add_argument('--targets', nargs='+', help='Explicit target order for a single source')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device, for example cuda:0 or cpu')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=1, help='Number of torch CPU threads for OPTIC ResUNet evaluation')
    parser.add_argument('--rounds', type=int, default=1, help='Number of continuous passes for TACT')
    parser.add_argument('--image-size', type=int, help='Override the benchmark resolution')
    parser.add_argument('--epochs', type=int, help='Override the number of source training epochs')
    parser.add_argument('--seed', type=int,
                        help='Seed for training and evaluation (default: unseeded training, seed 0 for evaluation)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume source training from the saved epoch state when present')
    parser.add_argument('--state-every', type=int, default=1,
                        help='Epoch interval for saving the resumable training state')
    parser.add_argument('--pretrained-root', type=Path, default=ROOT / 'models' / 'pretrained')
    args = parser.parse_args()
    seed = 0 if args.seed is None else args.seed
    if not 0 <= seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')

    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    domains = DOMAINS[args.benchmark]
    if args.source and args.source not in domains:
        parser.error(f'--source must be one of {", ".join(domains)}')
    if args.targets and (not args.source or args.method == 'train'):
        parser.error('--targets requires a single --source and an evaluation method')
    if args.targets and (len(set(args.targets)) != len(args.targets)
                         or not set(args.targets) <= (set(domains) - {args.source})):
        parser.error('--targets must contain unique domains from the benchmark and exclude the source')
    if args.backbone == 'segformer-b0' and args.benchmark != 'OPTIC':
        parser.error('The paper uses SegFormer-B0 only on OPTIC')
    if args.rounds < 1 or args.workers < 0 or (args.image_size is not None and args.image_size < 1):
        parser.error('Use a positive round count and image size, and a non-negative worker count')
    if args.epochs is not None and (args.method != 'train' or args.epochs < 1):
        parser.error('--epochs requires --method train and a positive value')
    if (args.resume or args.state_every != 1) and args.method != 'train':
        parser.error('--resume and --state-every require --method train')
    if args.state_every < 1:
        parser.error('--state-every must be positive')

    sources = [args.source] if args.source else domains
    methods = ['source-only', 'tact'] if args.method == 'both' else [args.method]
    train = args.method == 'train'
    targets = {source: args.targets or [domain for domain in domains if domain != source] for source in sources}
    data_domains = set(sources) if train else {domain for order in targets.values() for domain in order}
    required = [args.data / csv_name for domain in sorted(data_domains) for csv_name in domain_csvs(domain)]
    if train:
        required.append(args.pretrained_root / WEIGHT_NAMES[args.backbone])
    else:
        required.extend(args.models / source / 'last-Res_Unet.pth' for source in sources)
    missing = [str(path.resolve()) for path in required if not path.is_file()]
    if missing:
        parser.error('Missing experiment inputs:\n  ' + '\n  '.join(missing))

    output_dir = args.out.resolve()

    env = os.environ.copy()
    env['TACT_PRETRAINED_ROOT'] = str(args.pretrained_root.resolve())
    backbone = 'b0' if args.backbone == 'segformer-b0' else 'resnet34'
    prefix = 'segformer_' if backbone == 'b0' else ''
    for source in sources:
        for method in methods:
            entry = ROOT / args.benchmark / (prefix + ENTRIES.get(method, ENTRIES['source-only']))
            command = [
                sys.executable, '-u', str(entry), '--Source_Dataset', source,
                '--dataset_root', str(args.data.resolve()), '--path_save_log', str(output_dir),
                '--device', args.device, '--num_workers', str(args.workers), '--backbone', backbone,
            ]
            name = f'{args.benchmark}/{args.backbone}/{method}'
            if train:
                epochs = args.epochs or (100 if args.benchmark == 'Prostate' or backbone == 'b0' else 200)
                command += [
                    '--path_save_model', str(args.models.resolve()), '--log_name', name,
                    '--num_epochs', str(epochs),
                ]
                if backbone == 'b0':
                    command += ['--lr', '1e-4']
                if args.seed is not None:
                    command += ['--seed', str(args.seed)]
                if args.resume:
                    command += ['--resume', '--state-every', str(args.state_every)]
            else:
                command += [
                    '--exp_name', name, '--model_root', str(args.models.resolve()),
                    '--seed', str(seed), '--Target_Dataset', *targets[source],
                ]
            if args.image_size is not None:
                command += ['--image_size', str(args.image_size)]
            if not train and backbone == 'resnet34':
                command += ['--cpu-threads', str(args.cpu_threads)]
            if method == 'tact':
                print(TACT_REVISION, flush=True)
                command += ['--rounds', str(args.rounds)]
                if backbone == 'b0':
                    command += ['--sparse_thr', '6e-4', '--lr', '1e-5']
            print(f'Running {args.benchmark} {args.backbone} {method} from {source}', flush=True)
            child_env = dict(env, CUDA_VISIBLE_DEVICES='') if method == 'tact' and args.device == 'cpu' else env
            subprocess.run(command, cwd=ROOT, env=child_env, check=True)


if __name__ == '__main__':
    main()
