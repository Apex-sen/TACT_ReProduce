"""Train source models and run the TACT source rotations with one command.

For every benchmark and source domain this entry point
1. trains the source model through ``reproduce.py --method train`` into an isolated
   weights directory, with seeding, resumable epochs and a completion marker;
2. evaluates the comparison methods with ``rotate_benchmarks.py`` using the weights
   that were just trained (or the published weights when requested);
3. rewrites the per-benchmark and cross-benchmark result tables.

Interrupted runs can be restarted with the same command: finished source models and
finished test jobs are reused, and an unfinished source model continues from its last
saved epoch.
"""

import argparse
import csv
from datetime import datetime
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from reproduce import COMPARISON_METHODS, DEFAULT_SIZES, DOMAINS, ROOT, TACT_REVISION
from rotate_benchmarks import (FOLDERS, cached_job, inspect_data, job_settings, rebuild_summary,
                               sha256, source_averages, summary_template)
from training_state import (WEIGHT_NAMES, augmentation_protocol, load_initial_weights, load_training_state,
                            read_train_record)
from reproduction_metrics import domain_csvs


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_write(path, text):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def write_json(path, payload):
    atomic_write(path, json.dumps(payload, indent=2, default=str) + '\n')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write_table(path, rows, leading):
    fields = list(leading)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def published_folder(benchmark, backbone):
    return FOLDERS[benchmark] if backbone == 'resnet34' else 'fundus_segformer_b0'


def default_epochs(benchmark, backbone):
    return 100 if benchmark == 'Prostate' or backbone == 'segformer-b0' else 200


def supported_methods(backbone):
    return COMPARISON_METHODS if backbone == 'resnet34' else COMPARISON_METHODS[:2]


def resolve_sources(benchmark, requested, parser):
    domains = DOMAINS[benchmark]
    if requested == ['all']:
        return list(domains)
    codes = {chr(65 + index): domain for index, domain in enumerate(domains)}
    sources = [codes.get(item.upper(), item) for item in requested]
    if len(set(sources)) != len(sources) or not set(sources) <= set(domains):
        parser.error(f'Select distinct {benchmark} sources from {codes}')
    return sources


def environment_info(request):
    """Run imports and tensor checks in a short-lived process, outside training."""
    import importlib
    import importlib.metadata
    imports = {'torch': 'load', 'numpy': 'asarray', 'pandas': 'read_csv', 'cv2': 'resize',
               'PIL.Image': 'open', 'matplotlib.pyplot': 'figure', 'scipy.ndimage': 'label',
               'batchgenerators.transforms.spatial_transforms': 'SpatialTransform_2',
               'batchgenerators.transforms.color_transforms': 'FancyColorTransform',
               'medpy.metric': 'asd'}
    if any(b != 'polyp' for b in request['benchmarks']):
        imports['sklearn.metrics'] = 'roc_auc_score'
    if request['train']:
        imports['tensorboardX'] = 'SummaryWriter'
    if request['tact']:
        imports['torchvision.transforms'] = 'ColorJitter'
    info = {'missing': [], 'weights_errors': [], 'versions': {}}
    for name, attribute in imports.items():
        try:
            module = importlib.import_module(name)
            getattr(module, attribute)
        except Exception as error:
            info['missing'].append(f'{name}.{attribute}: {error}')
    for name in ('torch', 'numpy', 'torchvision', 'batchgenerators', 'medpy', 'tensorboardX'):
        try:
            info['versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if not any(msg.startswith('torch.') for msg in info['missing']):
        import torch
        cuda = torch.cuda.is_available()
        devices = torch.cuda.device_count() if cuda else 0
        index = request['index']
        info.update(torch=torch.__version__, cuda=cuda, devices=devices,
                    gpu=torch.cuda.get_device_name(index) if 0 <= index < devices else None)
        for path, expected in request.get('partials', []):
            try:
                validate_partial(load_training_state(path), expected)
            except Exception as error:
                info['weights_errors'].append(f'{path}: {error}')
        for path, required in request['weights']:
            try:
                state = load_initial_weights(path)
                for key, shape in required.items():
                    if key not in state or list(state[key].shape) != shape:
                        raise ValueError(f'expected {key} with shape {shape}')
                del state
            except Exception as error:
                info['weights_errors'].append(f'{path}: {error}')
    return info


def probe_environment(problems, args, plans, methods, weights, partials):
    index = args.device.partition(':')[2]
    request = dict(train=args.mode != 'test', tact=args.mode != 'train' and 'tact' in methods,
                   benchmarks=[p['benchmark'] for p in plans], index=int(index or 0), weights=weights, partials=partials)
    code = ('import json, sys; from run_benchmarks import environment_info; '
            'print(json.dumps(environment_info(json.load(sys.stdin))))')
    result = subprocess.run([sys.executable, '-c', code], input=json.dumps(request),
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        problems.append('Python environment probe failed:\n' + (result.stderr or result.stdout).strip())
        return {}
    try:
        info = json.loads(result.stdout.splitlines()[-1])
    except (IndexError, ValueError):
        problems.append('Python environment probe returned unexpected output:\n' + result.stdout)
        return {}
    if info['missing']:
        problems.append('Missing or broken imports: ' + '; '.join(info['missing']))
    problems.extend(info['weights_errors'])
    return info


def weight_shapes(backbone, benchmark=None):
    if backbone == 'segformer-b0':
        if benchmark is None:
            return {'patch_embed1.proj.weight': [32, 3, 7, 7]}
        return {'backbone.patch_embed1.proj.weight': [32, 3, 7, 7],
                'decode_head.linear_pred.weight': [2, 256, 1, 1]}
    if benchmark is None:
        return {'conv1.weight': [64, 3, 7, 7], 'layer3.5.conv2.weight': [256, 256, 3, 3]}
    return {'res.conv1.weight': [64, 1 if benchmark == 'Prostate' else 3, 7, 7],
            'seg_head.weight': [2 if benchmark == 'OPTIC' else 1, 32, 1, 1]}


def check_device(device, info, problems):
    if not device.startswith('cuda'):
        return
    if not info.get('cuda'):
        problems.append(f'Device {device} requested, but torch.cuda.is_available() is False. '
                        'Use --device cpu or install a CUDA build of PyTorch.')
        return
    index = device.partition(':')[2]
    if index and (not index.isdigit() or int(index) >= info.get('devices', 0)):
        problems.append(f'Device {device} requested, but only {info.get("devices", 0)} CUDA device(s) are visible.')


def model_config(args, plan, source):
    return dict(benchmark=plan['benchmark'], backbone=args.backbone, source=source, seed=args.seed,
                epochs=plan['epochs'], image_size=plan['image_size'],
                lr=1e-4 if args.backbone == 'segformer-b0' else 1e-3,
                optimizer='SGD', batch_size=8, workers=args.workers, data=str(plan['data']),
                lr_scheduler='Epoch', momentum=0.99, weight_decay=0.0005, nesterov=True,
                loss=['bce', 'dice'], augmentation=augmentation_protocol(plan['benchmark']))


def train_settings(args, plan, source):
    pretrained = (args.pretrained_root / WEIGHT_NAMES[args.backbone]).resolve()
    return dict(**model_config(args, plan, source),
                pretrained=str(pretrained), pretrained_sha256=sha256(pretrained),
                csv_sha256={name: sha256(plan['data'] / name) for name in domain_csvs(source)})


def verify_trained(args, plan, source, checkpoint):
    if not checkpoint.is_file():
        raise ValueError(f'Missing trained source model: {checkpoint}. Run --mode train first.')
    saved = read_train_record(checkpoint, plan['benchmark'], plan['data'], sha256(checkpoint))
    recorded = saved['settings']
    if args.mode == 'test':
        expected = model_config(args, plan, source)
        # A test-only host does not need the original ImageNet file or source images.
        if not recorded.get('pretrained_sha256') or not recorded.get('pretrained'):
            raise ValueError(f'Missing backbone provenance: {checkpoint}')
    else:
        expected = train_settings(args, plan, source)
    different = [key for key, value in expected.items() if recorded.get(key) != value]
    if different:
        raise ValueError(f'{checkpoint}: training settings differ ({", ".join(different)}). '
                         'Use the original settings or a new --name.')
    return saved


def run_training(args, plan, source):
    benchmark = plan['benchmark']
    weights_root = plan['directory'] / 'models' / args.backbone
    source_dir = weights_root / source
    checkpoint = source_dir / 'last-Res_Unet.pth'
    marker = source_dir / 'train_complete.json'
    if marker.is_file():
        verify_trained(args, plan, source, checkpoint)
        print(f'Reusing {benchmark} {source} source model: {checkpoint}', flush=True)
        return
    settings = train_settings(args, plan, source)

    state = source_dir / 'training_state.pt'
    if not args.resume and state.is_file():
        # Preserve a previous interrupted attempt, but never resume it by accident.
        state.rename(source_dir / f'training_state.previous-{uuid4().hex}.pt')
    if args.resume and state.is_file():
        print(f'{benchmark} {source}: resuming source training from {state}', flush=True)
    log_root = plan['directory'] / 'logs'
    command = [sys.executable, '-u', str(ROOT / 'reproduce.py'), benchmark, '--method', 'train',
               '--source', source, '--data', str(plan['data']), '--models', str(weights_root),
               '--out', str(log_root), '--device', args.device, '--workers', str(args.workers),
               '--backbone', args.backbone, '--seed', str(args.seed), '--epochs', str(plan['epochs']),
               '--image-size', str(plan['image_size']), '--pretrained-root', str(args.pretrained_root.resolve())]
    command += ['--resume', '--state-every', str(args.state_every)]
    print(f'Training {benchmark} {source} for {plan["epochs"]} epochs', flush=True)
    started = time.time()
    subprocess.run(command, cwd=ROOT, check=True)
    if not checkpoint.is_file():
        raise SystemExit(f'Source training finished without writing {checkpoint}')
    if train_settings(args, plan, source) != settings:
        raise ValueError(f'{source}: training inputs changed during the run')
    payload = dict(settings=settings, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint),
                   started_at=datetime.fromtimestamp(started).astimezone().isoformat(timespec='seconds'),
                   finished_at=now(), duration_seconds=round(time.time() - started, 3),
                   log_dir=str((log_root / benchmark / args.backbone / 'train').resolve()))
    write_json(marker, payload)
    if not args.keep_state and state.is_file():
        state.unlink()
    print(f'Saved {benchmark} {source} source model: {checkpoint}', flush=True)


def resolve_weights(args, plan, source):
    if args.weights == 'published':
        if args.mode != 'test':
            raise ValueError('Published weights require --mode test')
        checkpoint = plan['published'] / source / 'last-Res_Unet.pth'
        if not checkpoint.is_file():
            raise ValueError(f'Missing published source model: {checkpoint}')
        return 'published', plan['published'], checkpoint
    models = plan['directory'] / 'models' / args.backbone
    checkpoint = models / source / 'last-Res_Unet.pth'
    verify_trained(args, plan, source, checkpoint)
    return 'trained', models, checkpoint


def validate_partial(state, expected):
    signature = state['signature']
    required = dict(Source_Dataset=expected['source'], benchmark=expected['benchmark'],
                    backbone='b0' if expected['backbone'] == 'segformer-b0' else expected['backbone'],
                    num_workers=expected['workers'], num_epochs=expected['epochs'],
                    dataset_root=expected['data'], lossmap=expected['loss'])
    for key in ('seed', 'image_size', 'batch_size', 'optimizer', 'lr', 'lr_scheduler', 'momentum',
                'weight_decay', 'augmentation', 'pretrained_sha256', 'csv_sha256'):
        required[key] = expected[key]
    if any(signature.get(key) != value for key, value in required.items()):
        raise ValueError('Training state settings changed. Use a new --name or --no-resume.')
    if not 0 < state['epoch'] <= expected['epochs'] or not all(
            key in state for key in ('model', 'optimizer', 'scheduler', 'rng', 'best_loss', 'best_epoch')):
        raise ValueError('Incomplete epoch checkpoint')


def check_inputs(args, plans, methods):
    problems = []
    weights = []
    partials = []
    if args.mode != 'test':
        pretrained = args.pretrained_root / WEIGHT_NAMES[args.backbone]
        if not pretrained.is_file():
            problems.append(f'Missing ImageNet backbone weights for source training: {pretrained.resolve()}')
        else:
            weights.append((str(pretrained.resolve()), weight_shapes(args.backbone)))
    for plan in plans:
        benchmark, sources = plan['benchmark'], plan['sources']
        domains = DOMAINS[benchmark]
        if args.mode == 'train':
            domains = sources
        elif args.mode == 'test' and len(sources) == 1:
            domains = [d for d in domains if d != sources[0]]
        try:
            manifest = inspect_data(plan['data'], benchmark, domains, problems)
        except (OSError, ValueError) as error:
            problems.append(str(error))
            continue
        profile = None
        for source in sources:
            model = plan['directory'] / 'models' / args.backbone / source
            try:
                if args.mode == 'test' or (model / 'train_complete.json').is_file():
                    origin, models, checkpoint = resolve_weights(args, plan, source)
                    weights.append((str(checkpoint), weight_shapes(args.backbone, benchmark)))
                    if args.mode != 'train':
                        digest = sha256(checkpoint)
                        target_info = {d: info for d, info in manifest.items() if d != source}
                        folder = plan['directory'] / 'test' / origin / benchmark / args.backbone
                        code = chr(65 + DOMAINS[benchmark].index(source))
                        for method in methods:
                            expected = job_settings(args, benchmark, plan['data'], models, source,
                                                    target_info, digest, method)
                            if 'training_profile' in expected:
                                if profile is not None and expected['training_profile'] != profile:
                                    raise ValueError(f'{checkpoint}: incompatible training protocols across sources')
                                profile = expected['training_profile']
                            cached_job(folder / f'{code}_{source}' / method, expected)
                elif args.resume and (model / 'training_state.pt').is_file():
                    partials.append((str(model / 'training_state.pt'), train_settings(args, plan, source)))
                elif (model / 'last-Res_Unet.pth').exists() and args.resume:
                    raise ValueError(f'{model}: unverified weights without a completion marker. Use a new --name.')
            except (OSError, ValueError, KeyError, TypeError) as error:
                problems.append(str(error))
    environment = probe_environment(problems, args, plans, methods, weights, partials)
    if 'cuda' in environment:
        check_device(args.device, environment, problems)
    return environment, problems


def run_testing(args, plan, source, methods):
    benchmark = plan['benchmark']
    origin, weights_root, checkpoint = resolve_weights(args, plan, source)
    test_out = plan['directory'] / 'test' / origin
    command = [sys.executable, '-u', str(ROOT / 'rotate_benchmarks.py'), benchmark,
               '--sources', source, '--methods', *methods, '--data', str(plan['data']),
               '--models', str(weights_root), '--out', str(test_out), '--backbone', args.backbone,
               '--device', args.device, '--cpu-threads', str(args.cpu_threads), '--workers', str(args.workers),
               '--seed', str(args.seed), '--rounds', str(args.rounds), '--image-size', str(plan['image_size'])]
    if origin == 'trained':
        command.append('--require-trained')
    if args.sar_reset_threshold is not None:
        command += ['--sar-reset-threshold', str(args.sar_reset_threshold)]
    if args.vida_uncertainty is not None:
        command += ['--vida-uncertainty', args.vida_uncertainty]
    print(f'Testing {benchmark} {source} with {", ".join(methods)} using {origin} weights: {checkpoint}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def write_results(args, plan):
    """Only summarize the verified snapshot for this weight origin."""
    benchmark = plan['benchmark']
    directory = plan['directory']
    origin = args.weights
    rotation = directory / 'test' / origin / benchmark / args.backbone
    sources = read_csv(rotation / 'rotation_sources.csv')
    keys = set()
    for row in sources:
        key = row['source_domain'], row['method'], row['round']
        if key in keys or row['target_domain'] != 'sample_mean':
            raise ValueError(f'Unexpected or duplicate rotation row: {key}')
        keys.add(key)
    if not sources:
        raise ValueError(f'No validated source results in {rotation}')
    averages = source_averages(sources, len(DOMAINS[benchmark]))
    labels = dict(benchmark=benchmark, backbone=args.backbone, weights=origin, seed=args.seed)
    write_table(directory / 'results.csv', [dict(**labels, **row) for row in sources], labels)
    summary = [dict(**labels, **row) for row in averages]
    write_table(directory / 'results_average.csv', summary, labels)
    return summary


def write_train_summary(args, plan):
    benchmark = plan['benchmark']
    directory = plan['directory']
    weights_root = directory / 'models' / args.backbone
    rows = []
    for source in DOMAINS[benchmark]:
        marker = weights_root / source / 'train_complete.json'
        row = dict(benchmark=benchmark, backbone=args.backbone,
                   source_code=chr(65 + DOMAINS[benchmark].index(source)), source_domain=source,
                   epochs=plan['epochs'], seed=args.seed, image_size=plan['image_size'], status='pending')
        if not marker.is_file() and marker.with_name('training_state.pt').is_file():
            row['status'] = 'partial'
        if marker.is_file():
            try:
                saved = verify_trained(args, plan, source, marker.with_name('last-Res_Unet.pth'))
            except (ValueError, OSError) as error:
                row.update(status='invalid', reason=str(error))
                rows.append(row)
                continue
            row.update(status='completed', checkpoint=saved.get('checkpoint'),
                       checkpoint_sha256=saved.get('checkpoint_sha256'),
                       finished_at=saved.get('finished_at'), duration_seconds=saved.get('duration_seconds'),
                       log_dir=saved.get('log_dir'))
        rows.append(row)
    write_table(directory / 'train_summary.csv', rows,
                ('benchmark', 'backbone', 'source_code', 'source_domain', 'status'))


def benchmark_plan(args, experiment_root, benchmark, sources):
    data = args.data if benchmark == args.benchmark else None
    return dict(benchmark=benchmark, sources=sources,
                data=(data or args.data_root / FOLDERS[benchmark]).resolve(),
                published=(args.models_root / published_folder(benchmark, args.backbone)).resolve(),
                epochs=args.epochs or default_epochs(benchmark, args.backbone),
                image_size=args.image_size or DEFAULT_SIZES[benchmark],
                directory=experiment_root / benchmark)


def historical_averages(args, experiment_root, benchmark):
    """Rebuild other benchmarks from completed jobs without trusting an older summary CSV."""
    if args.backbone == 'segformer-b0' and benchmark != 'OPTIC':
        return []
    plan = benchmark_plan(args, experiment_root, benchmark, DOMAINS[benchmark])
    rotation = plan['directory'] / 'test' / args.weights / benchmark / args.backbone
    if not rotation.is_dir():
        return []
    for index, source in enumerate(plan['sources']):
        if not any((rotation / f'{chr(65 + index)}_{source}').glob('*/complete.json')):
            continue
        try:
            _, models, checkpoint = resolve_weights(args, plan, source)
            template = summary_template(args, benchmark, plan['data'], models, source, {}, sha256(checkpoint))
        except (ValueError, OSError, KeyError, TypeError) as error:
            print(f'Excluding historical {benchmark}/{source}: {error}', file=sys.stderr)
            continue
        rows = rebuild_summary(rotation, benchmark, template, persist=False)
        sources = [row for row in rows if row['target_domain'] == 'sample_mean']
        return [dict(benchmark=benchmark, backbone=args.backbone, weights=args.weights, seed=args.seed, **row)
                for row in source_averages(sources, len(plan['sources']))]
    return []


def write_experiment_summary(experiment_root, args, current, averages):
    rows = []
    for benchmark in DOMAINS:
        rows.extend(averages if benchmark == current else historical_averages(args, experiment_root, benchmark))
    write_table(experiment_root / 'summary.csv', rows, ('benchmark', 'backbone', 'weights', 'seed'))


def describe_source(args, plan, source):
    weights_root = plan['directory'] / 'models' / args.backbone
    marker = weights_root / source / 'train_complete.json'
    state = weights_root / source / 'training_state.pt'
    published = plan['published'] / source / 'last-Res_Unet.pth'
    if marker.is_file():
        training = 'trained'
    elif state.is_file():
        training = 'partial'
    else:
        training = 'missing'
    return f'{source} (train={training}, published={"yes" if published.is_file() else "no"})'


def run_benchmark(args, plan, experiment_root, environment, methods):
    benchmark = plan['benchmark']
    directory = plan['directory']
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = now()
    record = dict(experiment=experiment_root.name, benchmark=benchmark, backbone=args.backbone,
                  seed=args.seed, mode=args.mode, sources=plan['sources'], methods=methods,
                  epochs=plan['epochs'], image_size=plan['image_size'], rounds=args.rounds,
                  device=args.device, workers=args.workers, cpu_threads=args.cpu_threads,
                  weights=args.weights, resume=args.resume, state_every=args.state_every,
                  sar_reset_threshold=args.sar_reset_threshold, vida_uncertainty=args.vida_uncertainty,
                  augmentation=augmentation_protocol(benchmark) if args.weights == 'trained' else None,
                  paths=dict(data=str(plan['data']),
                             trained_models=str(directory / 'models' / args.backbone),
                             published_models=str(plan['published']),
                             pretrained_root=str(args.pretrained_root.resolve()),
                             logs=str(directory / 'logs'), tests=str(directory / 'test')),
                  environment=environment, python=sys.version.split()[0], updated_at=timestamp)
    if args.mode != 'train' and 'tact' in methods:
        record['tact_revision'] = TACT_REVISION
    metadata_path = directory / 'experiment.json'
    created = timestamp
    if metadata_path.is_file():
        try:
            created = json.loads(metadata_path.read_text(encoding='utf-8')).get('created_at', timestamp)
        except ValueError:
            created = timestamp
    record['created_at'] = created
    write_json(metadata_path, record)

    for source in plan['sources']:
        code = chr(65 + DOMAINS[benchmark].index(source))
        print(f'\n=== {benchmark} [{code}] {source} ===', flush=True)
        if args.mode in ('all', 'train'):
            run_training(args, plan, source)
            write_train_summary(args, plan)
        if args.mode in ('all', 'test'):
            run_testing(args, plan, source, methods)
            averages = write_results(args, plan)
            write_experiment_summary(experiment_root, args, benchmark, averages)
    filename = 'train_summary.csv' if args.mode == 'train' else 'results.csv'
    print(f'\n{benchmark} results: {directory / filename}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('benchmark', choices=[*DOMAINS, 'all'])
    parser.add_argument('--mode', choices=['all', 'train', 'test'], default='all',
                        help='Train and test (default), train only, or test only')
    parser.add_argument('--sources', nargs='+', default=['all'], help='Source letters or domain names, in order')
    parser.add_argument('--methods', nargs='+', choices=['all', *COMPARISON_METHODS], default=['all'],
                        help='Comparison methods evaluated after each source is trained')
    parser.add_argument('--weights', choices=['auto', 'trained', 'published'], default='trained',
                        help='Use verified trained weights (auto is an alias). Published weights require explicit opt-in.')
    parser.add_argument('--seed', type=int, default=0, help='Seed for source training and all evaluation methods')
    parser.add_argument('--epochs', type=int, help='Override the number of source training epochs')
    parser.add_argument('--image-size', type=int, help='Override the benchmark resolution')
    parser.add_argument('--backbone', choices=['resnet34', 'segformer-b0'], default='resnet34')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=1, help='Continuous passes per source for TACT')
    parser.add_argument('--sar-reset-threshold', type=float, help='Override the SAR recovery threshold')
    parser.add_argument('--vida-uncertainty', choices=['logit_var', 'probability_rms'])
    parser.add_argument('--state-every', type=int, default=1,
                        help='Epoch interval for saving the resumable training state')
    parser.add_argument('--no-resume', dest='resume', action='store_false',
                        help='Restart interrupted source training from scratch instead of resuming')
    parser.add_argument('--keep-state', action='store_true',
                        help='Keep training_state.pt after a source model completes')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--data', type=Path, help='Override the CSV directory for a single benchmark')
    parser.add_argument('--models-root', type=Path, default=ROOT / 'models',
                        help='Directory containing the published source checkpoints')
    parser.add_argument('--pretrained-root', type=Path, default=ROOT / 'models' / 'pretrained',
                        help='Directory containing the ImageNet backbone weights used for source training')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'benchmarks')
    parser.add_argument('--name', help='Experiment directory name (default: backbone, seed, epochs and size)')
    parser.add_argument('--check', action='store_true', help='Check the environment and print the plan without running')
    args = parser.parse_args()

    if args.benchmark == 'all' and args.sources != ['all']:
        parser.error('--sources applies to a single benchmark')
    if args.benchmark == 'all' and args.data:
        parser.error('--data applies to a single benchmark')
    if args.backbone == 'segformer-b0' and args.benchmark != 'OPTIC':
        parser.error('SegFormer-B0 applies to OPTIC')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    if not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', args.device):
        parser.error('--device must be cpu, cuda or cuda:N')
    if args.workers < 0 or args.cpu_threads < 1 or args.rounds < 1 or args.state_every < 1:
        parser.error('Use non-negative workers and positive CPU threads, rounds and state interval')
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.image_size is not None and (args.image_size < 64 or args.image_size % 32):
        parser.error('--image-size must be at least 64 and divisible by 32')
    supported = supported_methods(args.backbone)
    methods = supported if args.methods == ['all'] else args.methods
    if len(set(methods)) != len(methods) or not set(methods) <= set(supported):
        parser.error('Use --methods all by itself or list distinct methods supported by the backbone')
    if args.sar_reset_threshold is not None and ('sar' not in methods
                                                 or not 0 <= args.sar_reset_threshold <= math.log(2)):
        parser.error('--sar-reset-threshold requires SAR and a value in [0, ln(2)]')
    if args.vida_uncertainty is not None and 'vida' not in methods:
        parser.error('--vida-uncertainty requires ViDA')
    if args.weights == 'auto':
        args.weights = 'trained'
    args.require_trained = args.weights == 'trained'
    if args.weights == 'published' and args.mode != 'test':
        parser.error('--weights published requires --mode test')
    if args.name is not None:
        if not args.name or args.name in ('.', '..') or any(separator in args.name for separator in ('/', '\\')):
            parser.error('--name must be a plain directory name')

    benchmarks = tuple(DOMAINS) if args.benchmark == 'all' else (args.benchmark,)
    experiment = args.name or (f'{args.backbone}-seed{args.seed}'
                               + (f'-epochs{args.epochs}' if args.epochs else '')
                               + (f'-size{args.image_size}' if args.image_size else ''))
    experiment_root = (args.out / experiment).resolve()
    if args.weights == 'published':
        experiment_root = experiment_root / 'published'
    plans = []
    for benchmark in benchmarks:
        sources = resolve_sources(benchmark, args.sources, parser)
        plans.append(benchmark_plan(args, experiment_root, benchmark, sources))

    environment, problems = check_inputs(args, plans, methods)
    if problems:
        parser.exit(2, 'Environment check failed:\n  ' + '\n  '.join(problems) + '\n')

    print(f'Experiment directory: {experiment_root}', flush=True)
    print(f'Mode: {args.mode} | backbone: {args.backbone} | seed: {args.seed} | device: {args.device} | '
          f'weights: {args.weights}', flush=True)
    if environment:
        print(f'Torch {environment.get("torch")} | CUDA: {environment.get("cuda")} | GPU: {environment.get("gpu")}',
              flush=True)
    for plan in plans:
        codes = ', '.join(f'{chr(65 + DOMAINS[plan["benchmark"]].index(source))} {source}' for source in plan['sources'])
        print(f'[{plan["benchmark"]}] sources: {codes} | methods: {", ".join(methods)} | '
              f'epochs: {plan["epochs"]} | image size: {plan["image_size"]}', flush=True)
        print(f'  data: {plan["data"]} | trained models: {plan["directory"] / "models" / args.backbone} | '
              f'published models: {plan["published"]}', flush=True)
        if args.check:
            print('  status: ' + '; '.join(describe_source(args, plan, source) for source in plan['sources']),
                  flush=True)
    if args.check:
        return

    for plan in plans:
        run_benchmark(args, plan, experiment_root, environment, methods)
    if args.mode != 'train':
        print(f'Benchmark summary: {experiment_root / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
