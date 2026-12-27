import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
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
BASELINES = ('tent', 'cotta', 'sar', 'vida', 'vptta')
COMPARISON_METHODS = ('source-only', 'tact', *BASELINES)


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


def collect_comparison(output_dir, name, source, method):
    metrics_path, = (output_dir / name / source).glob('*/metrics.csv')
    with metrics_path.open(newline='', encoding='utf-8') as metrics:
        reader = csv.DictReader(metrics)
        rows = [{'method': method, **row} for row in reader]
        fields = ['method', *reader.fieldnames]
    path = output_dir / 'comparison.csv'
    with path.open('a', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if output.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)
    print(f'Comparison CSV: {path}', flush=True)


def write_comparison_metadata(output_dir, checkpoint, args, target_order):
    digest = hashlib.sha256()
    with checkpoint.open('rb') as weights:
        for chunk in iter(lambda: weights.read(1024 * 1024), b''):
            digest.update(chunk)
    output_dir.mkdir(parents=True)
    metadata = dict(source=args.source, target_order=target_order, backbone=args.backbone,
                    seed=args.seed if args.seed is not None else 0,
                    checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest.hexdigest(),
                    data=str(args.data.resolve()), image_size=args.image_size or DEFAULT_SIZES[args.benchmark], batch_size=1,
                    dice_summary='equal-weight mean of target-domain Dice', device=args.device,
                    cpu_threads=args.cpu_threads, tact_revision=TACT_REVISION)
    (output_dir / 'protocol.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Run the TACT paper benchmarks in their published domain order.')
    parser.add_argument('benchmark', choices=DOMAINS)
    parser.add_argument('--data', required=True, type=Path, help='Directory containing the data CSVs')
    parser.add_argument('--models', required=True, type=Path, help='Directory containing the source checkpoints')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    parser.add_argument('--method', choices=[*ENTRIES, *BASELINES, 'both', 'compare'], default='both')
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
    parser.add_argument('--adapt-lr', type=float, help='Override the learning rate for an individual new baseline')
    parser.add_argument('--tent-entropy', choices=['binary', 'softmax3'], help='TENT loss (default: binary)')
    parser.add_argument('--sar-reset-threshold', type=float, help='SAR reset threshold (default: 0.2)')
    parser.add_argument('--vida-uncertainty', choices=['logit_var', 'probability_rms'],
                        help='ViDA uncertainty score (default: logit_var)')
    parser.add_argument('--pretrained-root', type=Path, default=ROOT / 'models' / 'pretrained')
    args = parser.parse_args()
    seed = 0 if args.seed is None else args.seed
    if not 0 <= seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')

    compare = args.method == 'compare'
    adapted = args.method in BASELINES
    if args.tent_entropy is not None and args.method != 'tent':
        parser.error('--tent-entropy requires --method tent')
    if args.sar_reset_threshold is not None and (args.method != 'sar'
                                                or not 0 <= args.sar_reset_threshold <= math.log(2)):
        parser.error('--sar-reset-threshold requires --method sar and a value in [0, ln(2)]')
    if args.vida_uncertainty is not None and args.method != 'vida':
        parser.error('--vida-uncertainty requires --method vida')
    if compare and args.source is None:
        args.source = DOMAINS[args.benchmark][0]
    if (compare or adapted) and args.backbone != 'resnet34':
        parser.error('Comparison adapters require ResUNet-34')
    if args.tent_entropy is not None and args.benchmark != 'OPTIC':
        parser.error('--tent-entropy applies only to the two-channel OPTIC model')
    if (compare or adapted) and args.rounds != 1:
        parser.error('The new comparison methods use a single pass over the target stream')
    if args.adapt_lr is not None and (not adapted or not math.isfinite(args.adapt_lr) or args.adapt_lr <= 0):
        parser.error('--adapt-lr requires an individual comparison baseline and a positive value')
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    if (compare or adapted) and args.image_size is not None and (args.image_size < 64 or args.image_size % 32):
        parser.error('The new comparison methods require an image size >=64 divisible by 32')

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
    if compare:
        methods = COMPARISON_METHODS
    else:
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
    if compare:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output_dir = output_dir / f'comparison_{args.source}_{timestamp}'
        checkpoint = args.models / args.source / 'last-Res_Unet.pth'
        write_comparison_metadata(output_dir, checkpoint, args, targets[args.source])
        print(f'Comparison directory: {output_dir}', flush=True)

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
            if method in BASELINES:
                command += ['--method', method]
                if args.adapt_lr is not None:
                    command += ['--adapt-lr', str(args.adapt_lr)]
                if args.tent_entropy is not None:
                    command += ['--tent-entropy', args.tent_entropy]
                if args.sar_reset_threshold is not None:
                    command += ['--sar-reset-threshold', str(args.sar_reset_threshold)]
                if args.vida_uncertainty is not None:
                    command += ['--vida-uncertainty', args.vida_uncertainty]
            if method == 'tact':
                print(TACT_REVISION, flush=True)
                command += ['--rounds', str(args.rounds)]
                if backbone == 'b0':
                    command += ['--sparse_thr', '6e-4', '--lr', '1e-5']
            print(f'Running {args.benchmark} {args.backbone} {method} from {source}', flush=True)
            child_env = dict(env, CUDA_VISIBLE_DEVICES='') if method == 'tact' and args.device == 'cpu' else env
            subprocess.run(command, cwd=ROOT, env=child_env, check=True)
            if compare:
                collect_comparison(output_dir, name, source, method)


if __name__ == '__main__':
    main()
