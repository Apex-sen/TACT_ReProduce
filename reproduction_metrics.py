import csv
from pathlib import Path
from statistics import fmean


def domain_csvs(domain):
    if domain == 'REFUGE_Valid':
        return [f'{domain}.csv']
    return [f'{domain}_train.csv', f'{domain}_test.csv']


def load_target_stream(root, targets, read_csvs):
    images, masks, domains = [], [], []
    for domain in targets:
        domain_images, domain_masks = read_csvs(root, domain_csvs(domain))
        if not domain_images:
            raise ValueError(f'Target domain {domain} has no samples in {root}')
        images.extend(domain_images)
        masks.extend(domain_masks)
        domains.extend([domain] * len(domain_images))
    return images, masks, domains


def write_metrics(path, domains, names, scores, round_number, *, extra_metrics=None):
    grouped = {}
    for index, domain in enumerate(domains):
        grouped.setdefault(domain, []).append(index)
    if not grouped or any(len(values) != len(domains) for values in scores):
        raise ValueError('Expected one metric value per target sample')

    if 'Disc_Dice' in names:
        disc, cup = scores[names.index('Disc_Dice')], scores[names.index('Cup_Dice')]
        names = [*names, 'Dice']
        scores = [*scores, [(d + c) / 2 for d, c in zip(disc, cup)]]

    rows = [
        [round_number, domain, len(indices), *[fmean(values[i] for i in indices) for values in scores]]
        for domain, indices in grouped.items()
    ]
    macro = [fmean(row[column] for row in rows) for column in range(3, 3 + len(names))]
    macro_row = [round_number, 'domain_mean', len(domains), *macro]
    rows.append(macro_row)
    if extra_metrics:
        rows.append([round_number, 'sample_mean', len(domains), *map(fmean, scores)])
        names = [*names, *extra_metrics]
        for row in rows:
            row.extend(values[row[1]] for values in extra_metrics.values())
    path = Path(path)
    with path.open('a', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        if output.tell() == 0:
            writer.writerow(['round', 'target_domain', 'sample_count', *names])
        writer.writerows(rows)
    print('Target-domain mean:', dict(zip(names, macro_row[3:])))
    print('Metrics CSV:', path)
