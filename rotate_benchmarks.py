"""Run all held-out source rotations through the existing TACT entry points."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from uuid import uuid4

from reproduce import COMPARISON_METHODS, DEFAULT_SIZES, DOMAINS, ROOT, TACT_REVISION
from reproduction_metrics import domain_csvs
from training_state import read_train_record, sha256_file as sha256, training_profile


FOLDERS = {'OPTIC': 'fundus', 'Prostate': 'ProstateSlice', 'polyp': 'polyp'}
IDENTIFIERS = ('round', 'target_domain', 'sample_count')


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, empty_fields=()):
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def inspect_data(root, benchmark, domains, problems):
    manifests = {}
    for domain in domains:
        count = 0
        hashes = {}
        missing = []
        for name in domain_csvs(domain):
            path = root / name
            if not path.is_file():
                missing.append(path)
                continue
            hashes[name] = sha256(path)
            with path.open(newline='', encoding='utf-8-sig') as file:
                reader = csv.DictReader(file)
                if not {'image', 'mask'} <= set(reader.fieldnames or ()):
                    raise ValueError(f'{path}: expected image and mask columns')
                for row in reader:
                    image, mask = row['image'], row['mask']
                    if not image or not mask:
                        raise ValueError(f'{path}:{reader.line_num}: empty image or mask field')
                    if benchmark == 'OPTIC' and mask.endswith('.tif'):
                        mask = mask.removesuffix('.tif') + '-1.tif'
                    missing.extend(root / value for value in (image, mask) if not (root / value).is_file())
                    count += 1
        if missing:
            examples = ', '.join(str(path) for path in missing[:4])
            problems.append(f'{benchmark} {domain}: {len(missing)} missing input(s), including {examples}')
        elif not count:
            problems.append(f'{benchmark} {domain}: the target CSV files contain no samples in {root}')
        manifests[domain] = {'count': count, 'csv_sha256': hashes}
    return manifests


def collect_metrics(path, targets, rounds):
    rows = read_csv(path)
    grouped = defaultdict(list)
    aggregates = {}
    for row in rows:
        number = int(row['round'])
        domain = row['target_domain']
        if domain in ('domain_mean', 'sample_mean'):
            aggregates[number, domain] = row
        else:
            grouped[number].append(row)
    if list(grouped) != list(range(1, rounds + 1)):
        raise ValueError(f'{path}: unexpected rounds')
    result = []
    metrics = [field for field in rows[0] if field not in IDENTIFIERS]
    if 'Dice' not in metrics:
        raise ValueError(f'{path}: missing Dice column')
    for number, entries in grouped.items():
        actual = [(row['target_domain'], int(row['sample_count'])) for row in entries]
        if actual != list(targets.items()):
            raise ValueError(f'{path}: target domains, order or sample counts differ')
        for entry in entries:
            if any(not math.isfinite(float(entry[k])) for k in metrics if 'ASD' not in k):
                raise ValueError(f'{path}: non-finite segmentation score')
        result.extend(entries)
        count = sum(targets.values())
        for name in ('sample_mean', 'domain_mean'):
            weights = [n if name == 'sample_mean' else 1 for _, n in actual]
            means = {key: sum(w * float(row[key]) for w, row in zip(weights, entries)) / sum(weights)
                     for key in metrics if key != 'Emax'}
            if 'Emax' in metrics:
                # Source Emax is the peak of the mean image curve.
                aggregate = aggregates.get((number, name))
                if aggregate is None or int(aggregate['sample_count']) != count:
                    raise ValueError(f'{path}: missing or mismatched {name} Emax aggregate')
                means['Emax'] = float(aggregate['Emax'])
                if not math.isfinite(means['Emax']):
                    raise ValueError(f'{path}: non-finite Emax')
            result.append({'round': number, 'target_domain': name, 'sample_count': count, **means})
    return result


def job_settings(args, benchmark, data, models, source, target_info, checkpoint_hash, method):
    targets = {domain: info['count'] for domain, info in target_info.items()}
    settings = dict(benchmark=benchmark, source=source, target_order=list(targets), targets=target_info,
                    checkpoint=str(models / source / 'last-Res_Unet.pth'), checkpoint_sha256=checkpoint_hash,
                    data=str(data), method=method, backbone=args.backbone,
                    rounds=args.rounds if method == 'tact' else 1, seed=args.seed,
                    batch_size=1, image_size=args.image_size or DEFAULT_SIZES[benchmark], device=args.device,
                    cpu_threads=args.cpu_threads if args.backbone == 'resnet34' else 1, workers=args.workers)
    if method == 'tact':
        settings['tact_revision'] = TACT_REVISION
    if getattr(args, 'require_trained', False):
        record = read_train_record(Path(settings['checkpoint']), benchmark, data, checkpoint_hash)
        settings['training_profile'] = training_profile(record)
    options = {}
    if method == 'sar' and args.sar_reset_threshold is not None:
        options['--sar-reset-threshold'] = args.sar_reset_threshold
    if method == 'vida' and args.vida_uncertainty is not None:
        options['--vida-uncertainty'] = args.vida_uncertainty
    if options:
        settings['adapter_options'] = options
    return settings


def cached_job(job, settings):
    marker = job / 'complete.json'
    if not marker.is_file():
        return None
    saved = json.loads(marker.read_text(encoding='utf-8'))
    # Re-evaluate pre-Official TACT attempts without discarding verified training.
    # A different checkpoint, stream or configuration must still fail closed.
    if settings.get('method') == 'tact' and 'tact_revision' in settings and isinstance(saved, dict):
        if saved.get('settings') == {k: v for k, v in settings.items() if k != 'tact_revision'}:
            return None
    if not isinstance(saved, dict) or saved.get('settings') != settings:
        raise ValueError(f'{job}: input hashes, paths or experiment settings differ. Choose a new output directory.')
    metrics_path = (job / saved['metrics']).resolve()
    if not metrics_path.is_relative_to(job.resolve()) or metrics_path.name != 'metrics.csv':
        raise ValueError(f'{job}: metrics path is outside the job or has an unexpected name')
    if 'training_profile' in settings and not saved.get('metrics_sha256'):
        raise ValueError(f'{job}: missing metrics SHA-256')
    if saved.get('metrics_sha256') and saved['metrics_sha256'] != sha256(metrics_path):
        raise ValueError(f'{metrics_path}: metrics SHA-256 mismatch. Choose a new output directory.')
    targets = {domain: settings['targets'][domain]['count'] for domain in settings['target_order']}
    return collect_metrics(metrics_path, targets, settings['rounds'])


def summary_template(args, benchmark, data, models, source, target_info, digest):
    # Selection controls execution only. Keep previously completed compatible methods visible.
    supported = COMPARISON_METHODS if args.backbone == 'resnet34' else COMPARISON_METHODS[:2]
    return {method: job_settings(args, benchmark, data, models, source, target_info, digest, method)
            for method in supported}


def run_job(args, benchmark, data, models, source, target_info, checkpoint_hash, method, output):
    targets = {domain: info['count'] for domain, info in target_info.items()}
    rounds = args.rounds if method == 'tact' else 1
    job = output / f'{chr(65 + DOMAINS[benchmark].index(source))}_{source}' / method
    marker = job / 'complete.json'
    settings = job_settings(args, benchmark, data, models, source, target_info, checkpoint_hash, method)
    options = settings.get('adapter_options', {})
    result = cached_job(job, settings)
    if result is not None:
        if benchmark != 'polyp' or 'Emax' in result[0]:
            print(f'Reusing {benchmark} {source} {method}', flush=True)
            return result
        print(f'Recomputing {benchmark} {source} {method} to record Emax', flush=True)

    attempt = job / f'attempt-{uuid4().hex}'
    attempt.mkdir(parents=True)
    command = [sys.executable, '-u', str(ROOT / 'reproduce.py'), benchmark, '--method', method,
               '--source', source, '--targets', *targets, '--data', str(data), '--models', str(models),
               '--backbone', args.backbone, '--out', str(attempt), '--device', args.device,
               '--cpu-threads', str(args.cpu_threads), '--workers', str(args.workers),
               '--seed', str(settings['seed']), '--rounds', str(rounds),
               '--image-size', str(settings['image_size'])]
    for flag, value in options.items():
        command.extend((flag, str(value)))
    subprocess.run(command, cwd=ROOT, check=True)
    metrics, = (attempt / benchmark / args.backbone / method / source).glob('*/metrics.csv')
    result = collect_metrics(metrics, targets, rounds)
    if benchmark == 'polyp' and 'Emax' not in result[0]:
        raise ValueError(f'{metrics}: polyp evaluation did not emit Emax')
    if sha256(Path(settings['checkpoint'])) != checkpoint_hash:
        raise ValueError(f'{job}: checkpoint changed while evaluating')
    for info in target_info.values():
        if any(sha256(data / name) != digest for name, digest in info['csv_sha256'].items()):
            raise ValueError(f'{job}: target CSV changed while evaluating')
    temporary = job / f'.complete-{uuid4().hex}.tmp'
    temporary.write_text(json.dumps({'settings': settings, 'metrics': metrics.relative_to(job).as_posix(),
                                     'metrics_sha256': sha256(metrics)},
                                    indent=2) + '\n', encoding='utf-8')
    temporary.replace(marker)
    return result


def rebuild_summary(output, benchmark, template, *, persist=True):
    """Validate each source against live inputs, not another source's stored hashes."""
    rows = []
    manifests = {}
    reference = next(iter(template.values()))
    data = Path(reference['data'])
    models = Path(reference['checkpoint']).parent.parent
    for index, source in enumerate(DOMAINS[benchmark]):
        folder = output / f'{chr(65 + index)}_{source}'
        if not any((folder / method / 'complete.json').is_file() for method in template):
            continue
        checkpoint = models / source / 'last-Res_Unet.pth'
        try:
            digest = sha256(checkpoint)
            order = [d for d in DOMAINS[benchmark] if d != source]
            for domain in order:
                if domain not in manifests:
                    problems = []
                    manifest = inspect_data(data, benchmark, [domain], problems)
                    if problems:
                        raise ValueError('; '.join(problems))
                    manifests.update(manifest)
            if 'training_profile' in reference:
                current = read_train_record(checkpoint, benchmark, data, digest)
                if training_profile(current) != reference['training_profile']:
                    raise ValueError('source training settings differ')
        except (OSError, ValueError) as error:
            print(f'Excluding historical {source}: {error}', file=sys.stderr)
            continue
        target_info = {domain: manifests[domain] for domain in order}
        for method, settings in template.items():
            marker = folder / method / 'complete.json'
            if not marker.is_file():
                continue
            expected = dict(settings, source=source, checkpoint=str(checkpoint), checkpoint_sha256=digest,
                            target_order=order, targets=target_info)
            try:
                result = cached_job(marker.parent, expected)
                if result is None:
                    continue
                if benchmark == 'polyp' and 'Emax' not in result[0]:
                    raise ValueError('missing Emax')
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f'Excluding historical {source}/{method}: {error}', file=sys.stderr)
                continue
            rows.extend(dict(source_code=chr(65 + index), source_domain=source, method=method, **row)
                        for row in result)
    if persist:
        write_summary(output, rows, len(DOMAINS[benchmark]))
    return rows


def source_averages(sources, expected_sources):
    if not sources:
        return []
    groups = defaultdict(list)
    for row in sources:
        groups[row['method'], row['round']].append(row)
    metrics = [field for field in sources[0] if field not in (*IDENTIFIERS, 'source_code', 'source_domain', 'method')]
    averages = [
        dict(method=method, round=number, completed_sources=len(group), expected_sources=expected_sources,
             **{key: fmean(float(row[key]) for row in group) for key in metrics})
        for (method, number), group in groups.items()
    ]
    return averages


def write_summary(output, rows, expected_sources):
    # Empty rebuilds must also invalidate the previous snapshot.
    fields = ('source_code', 'source_domain', 'method', *IDENTIFIERS)
    write_csv(output / 'rotation_domains.csv', rows, fields)
    sources = [row for row in rows if row['target_domain'] == 'sample_mean']
    write_csv(output / 'rotation_sources.csv', sources, fields)
    write_csv(output / 'rotation_average.csv', source_averages(sources, expected_sources),
              ('method', 'round', 'completed_sources', 'expected_sources'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=[*DOMAINS, 'all'])
    parser.add_argument('--sources', nargs='+', default=['all'], help='Source letters or domain names, in order')
    parser.add_argument('--methods', nargs='+', choices=['all', *COMPARISON_METHODS], default=['all'])
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--models-root', type=Path, default=ROOT / 'models')
    parser.add_argument('--data', type=Path, help='Override the CSV directory for one benchmark')
    parser.add_argument('--models', type=Path, help='Override the checkpoint directory for one benchmark')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'rotations')
    parser.add_argument('--backbone', choices=['resnet34', 'segformer-b0'], default='resnet34')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--require-trained', action='store_true',
                        help='Verify train_complete.json for managed source models')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=1, help='Continuous passes per source for TACT')
    parser.add_argument('--sar-reset-threshold', type=float, help='Override the SAR recovery threshold')
    parser.add_argument('--vida-uncertainty', choices=['logit_var', 'probability_rms'])
    parser.add_argument('--image-size', type=int, help='Override the benchmark resolution')
    parser.add_argument('--check', action='store_true', help='Print the rotation plan and check inputs without running')
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    if args.benchmark == 'all' and (args.sources != ['all'] or args.data or args.models):
        parser.error('--sources, --data and --models overrides apply to a single benchmark')
    if args.backbone == 'segformer-b0' and args.benchmark != 'OPTIC':
        parser.error('SegFormer-B0 applies to OPTIC')
    if args.workers < 0 or args.cpu_threads < 1 or args.rounds < 1:
        parser.error('Use non-negative workers, positive CPU threads and positive rounds')
    if args.image_size is not None and (args.image_size < 64 or args.image_size % 32):
        parser.error('--image-size must be at least 64 and divisible by 32')
    supported = COMPARISON_METHODS if args.backbone == 'resnet34' else COMPARISON_METHODS[:2]
    methods = supported if args.methods == ['all'] else args.methods
    if len(set(methods)) != len(methods) or not set(methods) <= set(supported):
        parser.error('Use --methods all by itself or list distinct methods supported by the backbone')
    if args.sar_reset_threshold is not None and ('sar' not in methods
                                                 or not 0 <= args.sar_reset_threshold <= math.log(2)):
        parser.error('--sar-reset-threshold requires SAR and a value in [0, ln(2)]')
    if args.vida_uncertainty is not None and 'vida' not in methods:
        parser.error('--vida-uncertainty requires ViDA')

    benchmarks = DOMAINS if args.benchmark == 'all' else (args.benchmark,)
    plan = []
    problems = []
    for benchmark in benchmarks:
        domains = DOMAINS[benchmark]
        codes = {chr(65 + i): domain for i, domain in enumerate(domains)}
        sources = domains if args.sources == ['all'] else [codes.get(item.upper(), item) for item in args.sources]
        if len(set(sources)) != len(sources) or not set(sources) <= set(domains):
            parser.error(f'Select distinct {benchmark} sources from {codes}')
        folder = FOLDERS[benchmark] if args.backbone == 'resnet34' else 'fundus_segformer_b0'
        data = (args.data or args.data_root / FOLDERS[benchmark]).resolve()
        models = (args.models or args.models_root / folder).resolve()
        target_domains = domains if len(sources) > 1 else [domain for domain in domains if domain != sources[0]]
        manifest = inspect_data(data, benchmark, target_domains, problems)
        rotations = []
        for source in sources:
            target_info = {domain: manifest[domain] for domain in domains if domain != source}
            checkpoint = models / source / 'last-Res_Unet.pth'
            checkpoint_hash = None
            if checkpoint.is_file():
                checkpoint_hash = sha256(checkpoint)
                if args.require_trained:
                    try:
                        read_train_record(checkpoint, benchmark, data, checkpoint_hash)
                    except (OSError, ValueError) as error:
                        problems.append(str(error))
            else:
                problems.append(f'{benchmark} missing checkpoint: {checkpoint}')
            target_count = sum(info['count'] for info in target_info.values())
            print(f'{benchmark} {source} -> {", ".join(target_info)} ({target_count} samples)', flush=True)
            rotations.append((source, target_info, checkpoint_hash))
        plan.append((benchmark, data, models, rotations))
    print(f'Methods: {", ".join(methods)}', flush=True)
    if problems:
        parser.exit(2, 'Missing rotation inputs:\n  ' + '\n  '.join(problems) + '\n')
    if args.check:
        return
    for benchmark, data, models, rotations in plan:
        output = args.out.resolve() / benchmark / args.backbone
        template = summary_template(args, benchmark, data, models, *rotations[0])
        for source, target_info, checkpoint_hash in rotations:
            for method in methods:
                run_job(args, benchmark, data, models, source, target_info, checkpoint_hash, method, output)
                rows = rebuild_summary(output, benchmark, template)
                if not any(row['source_domain'] == source and row['method'] == method for row in rows):
                    raise ValueError(f'Could not verify completed {source}/{method} against current inputs')
        print(f'Rotation summary: {output / "rotation_average.csv"}', flush=True)


if __name__ == '__main__':
    main()
