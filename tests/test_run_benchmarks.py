import argparse
import csv
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rotate_benchmarks
import run_benchmarks
from rotate_benchmarks import job_settings, rebuild_summary


SCORES = {'RIM_ONE_r3': 90.0, 'REFUGE': 80.0, 'ORIGA': 70.0, 'REFUGE_Valid': 60.0, 'Drishti_GS': 50.0}


def write_metrics(path, domains):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [[1, domain, 1, SCORES[domain]] for domain in domains]
    mean = sum(SCORES[domain] for domain in domains) / len(domains)
    rows.append([1, 'domain_mean', len(domains), mean])
    rows.append([1, 'sample_mean', len(domains), mean])
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['round', 'target_domain', 'sample_count', 'Dice'])
        writer.writerows(rows)


class SummaryRebuildTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.args = SimpleNamespace(backbone='resnet34', rounds=1, cpu_threads=1, workers=0,
                                    image_size=64, device='cpu', seed=42, sar_reset_threshold=None,
                                    vida_uncertainty=None)
        self.data = self.output / 'data' / 'fundus'
        self.models = self.output / 'models' / 'fundus'
        self.data.mkdir(parents=True)
        domains = run_benchmarks.DOMAINS['OPTIC']
        for domain in domains:
            for index, csv_name in enumerate(run_benchmarks.domain_csvs(domain)):
                (self.data / csv_name).write_text("image,mask\n" + ("x,y\n" if not index else ""))
            ckpt = self.models / domain / 'last-Res_Unet.pth'
            ckpt.parent.mkdir(parents=True)
            ckpt.write_text(domain)
        for name in ['x', 'y']:
            (self.data / name).touch()
        problems = []
        manifest = rotate_benchmarks.inspect_data(self.data, 'OPTIC', domains, problems)
        self.assertEqual(problems, [])
        self.targets = {src: {d: manifest[d] for d in domains if d != src} for src in domains}
        self.template = {'source-only': self.settings('RIM_ONE_r3', 'source-only')}

    def settings(self, source, method):
        digest = rotate_benchmarks.sha256(self.models / source / 'last-Res_Unet.pth')
        return job_settings(self.args, 'OPTIC', self.data, self.models, source,
                            self.targets[source], digest, method)

    def add_job(self, code, source, method='source-only', **overrides):
        job_dir = self.output / f'{code}_{source}' / method
        target_info = self.targets[source]
        settings = self.settings(source, method)
        settings.update(overrides)
        write_metrics(job_dir / 'metrics.csv', list(target_info))
        (job_dir / 'complete.json').write_text(json.dumps({'settings': settings, 'metrics': 'metrics.csv'}),
                                               encoding='utf-8')

    def test_summary_accumulates_completed_sources_across_calls(self):
        self.add_job('A', 'RIM_ONE_r3')
        rows = rebuild_summary(self.output, 'OPTIC', self.template)
        self.assertEqual({row['source_domain'] for row in rows}, {'RIM_ONE_r3'})
        average = rotate_benchmarks.read_csv(self.output / 'rotation_average.csv')
        self.assertEqual([(row['completed_sources'], row['expected_sources']) for row in average], [('1', '5')])
        self.assertAlmostEqual(float(average[0]['Dice']), 65.0)

        self.add_job('B', 'REFUGE')
        rows = rebuild_summary(self.output, 'OPTIC', self.template)
        self.assertEqual({row['source_domain'] for row in rows}, {'RIM_ONE_r3', 'REFUGE'})
        average = rotate_benchmarks.read_csv(self.output / 'rotation_average.csv')
        self.assertEqual([(row['completed_sources'], row['expected_sources']) for row in average], [('2', '5')])
        self.assertAlmostEqual(float(average[0]['Dice']), 66.25)
        sources = rotate_benchmarks.read_csv(self.output / 'rotation_sources.csv')
        self.assertEqual([row['source_code'] for row in sources], ['A', 'B'])

    def test_partial_method_selection_preserves_other_compatible_jobs(self):
        self.add_job('A', 'RIM_ONE_r3', 'tact')
        self.add_job('B', 'REFUGE', 'source-only')
        digest = rotate_benchmarks.sha256(self.models / 'REFUGE' / 'last-Res_Unet.pth')
        template = rotate_benchmarks.summary_template(self.args, 'OPTIC', self.data, self.models,
                                                       'REFUGE', self.targets['REFUGE'], digest)
        rows = rebuild_summary(self.output, 'OPTIC', template)
        self.assertEqual({(r['source_code'], r['method']) for r in rows}, {('A', 'tact'), ('B', 'source-only')})

    def test_cross_benchmark_summary_ignores_obsolete_tables(self):
        root = self.output
        self.output = root / 'OPTIC' / 'test' / 'published' / 'OPTIC' / 'resnet34'
        self.add_job('A', 'RIM_ONE_r3')
        self.args.weights = 'published'
        self.args.mode = 'test'
        self.args.benchmark = 'polyp'
        self.args.epochs = None
        self.args.data = None
        self.args.data_root = self.data.parent
        self.args.models_root = self.models.parent
        old = root / 'OPTIC' / 'results_average.csv'
        old.write_text('benchmark,backbone,weights,seed,Dice\nOPTIC,resnet34,published,42,999\n')
        current = [dict(benchmark='polyp', backbone='resnet34', weights='published', seed=42, Dice=65.5)]
        run_benchmarks.write_experiment_summary(root, self.args, 'polyp', current)
        rows = run_benchmarks.read_csv(root / 'summary.csv')
        self.assertEqual([(r['benchmark'], float(r['Dice'])) for r in rows], [('OPTIC', 65.), ('polyp', 65.5)])
        (self.models / 'RIM_ONE_r3' / 'last-Res_Unet.pth').write_text('replaced')
        run_benchmarks.write_experiment_summary(root, self.args, 'polyp', current)
        self.assertEqual([r['benchmark'] for r in run_benchmarks.read_csv(root / 'summary.csv')], ['polyp'])
        self.assertFalse((self.output / 'rotation_sources.csv').exists())

    def test_legacy_tact_is_retested_without_relaxing_input_checks(self):
        source = 'RIM_ONE_r3'
        self.add_job('A', source, 'tact')
        job = self.output / 'A_RIM_ONE_r3' / 'tact'
        settings = self.settings(source, 'tact')
        self.assertTrue(settings['tact_revision'].startswith('TACT-Official@90d15bc'))
        self.assertIsNotNone(rotate_benchmarks.cached_job(job, settings))
        marker = job / 'complete.json'
        old = json.loads(marker.read_text())
        del old['settings']['tact_revision']
        marker.write_text(json.dumps(old))
        self.assertIsNone(rotate_benchmarks.cached_job(job, settings))
        self.assertEqual(rebuild_summary(self.output, 'OPTIC', {'tact': settings}), [])
        with self.assertRaises(ValueError):
            rotate_benchmarks.cached_job(job, dict(settings, seed=777))
        self.assertNotIn('tact_revision', self.settings(source, 'source-only'))

    def test_results_must_belong_to_their_job(self):
        self.add_job('A', 'RIM_ONE_r3')
        self.add_job('B', 'REFUGE')
        marker = self.output / 'A_RIM_ONE_r3' / 'source-only' / 'complete.json'
        saved = json.loads(marker.read_text())
        saved['metrics'] = str(self.output / 'B_REFUGE' / 'source-only' / 'metrics.csv')
        marker.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, 'metrics path'):
            rotate_benchmarks.cached_job(marker.parent, saved['settings'])

    def test_summary_ignores_jobs_with_different_settings(self):
        self.add_job('A', 'RIM_ONE_r3')
        self.add_job('B', 'REFUGE', image_size=128)
        rows = rebuild_summary(self.output, 'OPTIC', self.template)
        self.assertEqual({row['source_domain'] for row in rows}, {'RIM_ONE_r3'})


    def test_rebuild_excludes_wrong_path_changed_checkpoint_and_seed(self):
        self.add_job('A', 'RIM_ONE_r3')
        self.add_job('B', 'REFUGE', checkpoint=str(self.models / 'wrong.pth'))
        self.add_job('C', 'ORIGA', seed=7)
        self.add_job('D', 'REFUGE_Valid')
        (self.models / 'REFUGE_Valid' / 'last-Res_Unet.pth').write_text('changed')
        rows = rebuild_summary(self.output, 'OPTIC', self.template)
        self.assertEqual({row['source_code'] for row in rows}, {'A'})
        (self.data / 'ORIGA_train.csv').write_text('image,mask,tag\nx,y,changed\n')
        self.assertEqual(rebuild_summary(self.output, 'OPTIC', self.template), [])
        self.assertEqual(rotate_benchmarks.read_csv(self.output / 'rotation_average.csv'), [])

    def test_rebuild_skips_wrong_order_and_altered_metrics(self):
        self.add_job('A', 'RIM_ONE_r3', target_order=list(reversed(self.targets['RIM_ONE_r3'])))
        self.add_job('B', 'REFUGE')
        job = self.output / 'B_REFUGE' / 'source-only'
        marker = job / 'complete.json'
        saved = json.loads(marker.read_text())
        saved['metrics_sha256'] = rotate_benchmarks.sha256(job / 'metrics.csv')
        marker.write_text(json.dumps(saved))
        (job / 'metrics.csv').write_text((job / 'metrics.csv').read_text().replace('90.0', '11.0'))
        self.assertEqual(rebuild_summary(self.output, 'OPTIC', self.template), [])

    def test_method_launch_uses_seed_and_source(self):
        with patch.object(rotate_benchmarks.subprocess, 'run', side_effect=RuntimeError('captured')) as call:
            with self.assertRaisesRegex(RuntimeError, 'captured'):
                rotate_benchmarks.run_job(self.args, 'OPTIC', self.data, self.models, 'REFUGE',
                                          self.targets['REFUGE'], 'hash', 'tact', self.output)
            cmd = call.call_args.args[0]
        self.assertEqual(cmd[cmd.index('--seed') + 1], '42')
        self.assertEqual(cmd[cmd.index('--source') + 1], 'REFUGE')


class RunBenchmarksTest(unittest.TestCase):
    def test_resolve_sources_accepts_letters_and_names(self):
        parser = argparse.ArgumentParser()
        self.assertEqual(run_benchmarks.resolve_sources('OPTIC', ['A', 'c'], parser), ['RIM_ONE_r3', 'ORIGA'])
        self.assertEqual(run_benchmarks.resolve_sources('polyp', ['D'], parser), ['Kvasir-SEG'])
        self.assertEqual(run_benchmarks.resolve_sources('Prostate', ['all'], parser),
                         list(run_benchmarks.DOMAINS['Prostate']))
        with self.assertRaises(SystemExit):
            run_benchmarks.resolve_sources('OPTIC', ['A', 'A'], parser)
        with self.assertRaises(SystemExit):
            run_benchmarks.resolve_sources('polyp', ['F'], parser)

    def test_defaults_match_reproduce(self):
        self.assertEqual(run_benchmarks.default_epochs('OPTIC', 'resnet34'), 200)
        self.assertEqual(run_benchmarks.default_epochs('Prostate', 'resnet34'), 100)
        self.assertEqual(run_benchmarks.default_epochs('OPTIC', 'segformer-b0'), 100)
        self.assertEqual(run_benchmarks.supported_methods('segformer-b0'), ('source-only', 'tact'))
        self.assertEqual(run_benchmarks.published_folder('OPTIC', 'segformer-b0'), 'fundus_segformer_b0')
        self.assertEqual(run_benchmarks.published_folder('polyp', 'resnet34'), 'polyp')

    def test_write_table_unions_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'table.csv'
            run_benchmarks.write_table(path, [{'a': 1, 'Dice': 2}, {'a': 3, 'Emax': 4}], ('benchmark',))
            rows = run_benchmarks.read_csv(path)
            self.assertEqual(list(rows[0]), ['benchmark', 'a', 'Dice', 'Emax'])
            self.assertEqual(rows[1]['Dice'], '')
            self.assertEqual(rows[1]['Emax'], '4')

    def test_results_isolate_requested_weights_and_recompute_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for origin, dice in (('published', 10.0), ('trained', 20.0)):
                rotation = directory / 'test' / origin / 'OPTIC' / 'resnet34'
                rotation.mkdir(parents=True)
                with (rotation / 'rotation_sources.csv').open('w', newline='', encoding='utf-8') as file:
                    writer = csv.DictWriter(file, fieldnames=['source_code', 'source_domain', 'method', 'round',
                                                              'target_domain', 'sample_count', 'Dice'])
                    writer.writeheader()
                    writer.writerow(dict(source_code='A', source_domain='RIM_ONE_r3', method='source-only', round='1',
                                         target_domain='sample_mean', sample_count='4', Dice=str(dice)))
                (rotation / 'rotation_average.csv').write_text('method,round,Dice\nsource-only,1,999\n')
            for origin, expected in [('trained', 20.0), ('published', 10.0)]:
                args = SimpleNamespace(backbone='resnet34', weights=origin, seed=42)
                run_benchmarks.write_results(args, dict(benchmark='OPTIC', directory=directory))
                for file in ['results.csv', 'results_average.csv']:
                    rows = run_benchmarks.read_csv(directory / file)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]['weights'], origin)
                    self.assertEqual(float(rows[0]['Dice']), expected)
                self.assertEqual(rows[0]['completed_sources'], '1')
                self.assertEqual(rows[0]['expected_sources'], '5')


if __name__ == '__main__':
    unittest.main()
