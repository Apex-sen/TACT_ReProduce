"""Regression cases for the unified training and evaluation protocol."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import reproduce
import rotate_benchmarks as rotate
import run_benchmarks as run
import training_state as state


class UnifiedRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = self.root / 'data'
        self.data.mkdir()
        self.source = 'RIM_ONE_r3'
        self.author = self.root / 'author' / 'fundus'
        self.author_file = self.author / self.source / 'last-Res_Unet.pth'
        self.author_file.parent.mkdir(parents=True)
        self.author_file.write_bytes(b'published')
        self.directory = self.root / 'output' / 'demo' / 'OPTIC'
        self.plan = dict(benchmark='OPTIC', sources=[self.source], data=self.data, published=self.author,
                         directory=self.directory, image_size=64, epochs=2)
        self.args = SimpleNamespace(backbone='resnet34', seed=42, workers=0, weights='trained',
                                    device='cpu', mode='test', rounds=1, cpu_threads=1,
                                    sar_reset_threshold=None, vida_uncertainty=None,
                                    pretrained_root=self.root / 'pretrained')
        self.init = self.args.pretrained_root / state.WEIGHT_NAMES['resnet34']
        self.init.parent.mkdir()
        self.init.write_bytes(b'initial')
        self.checkpoint = self.directory / 'models' / 'resnet34' / self.source / 'last-Res_Unet.pth'
        self.marker = self.checkpoint.with_name('train_complete.json')
        for name in ['x', 'y']:
            (self.data / name).touch()
        for domain in run.DOMAINS['OPTIC']:
            for name in run.domain_csvs(domain):
                (self.data / name).write_text('image,mask\nx,y\n', encoding='utf-8')

    def train_record(self):
        self.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        self.checkpoint.write_bytes(b'own weights')
        saved = dict(settings=run.train_settings(self.args, self.plan, self.source),
                     checkpoint=str(self.checkpoint), checkpoint_sha256=rotate.sha256(self.checkpoint))
        run.write_json(self.marker, saved)

    def cli(self, *options):
        argv = ['run_benchmarks.py', 'OPTIC', '--sources', 'A', '--device', 'cpu', '--seed', '42',
                '--epochs', '2', '--image-size', '64', '--data', str(self.data),
                '--out', str(self.root / 'output'), '--name', 'demo',
                '--models-root', str(self.author.parent), '--pretrained-root', str(self.init.parent),
                *options]
        with patch.object(sys, 'argv', argv), patch.object(run, 'probe_environment', return_value={}), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            run.main()

    def test_test_only_never_falls_back_to_published(self):
        for options in [[], ['--weights', 'auto'], ['--weights', 'trained']]:
            with self.assertRaises(SystemExit) as exc:
                self.cli('--mode', 'test', '--check', *options)
            self.assertEqual(exc.exception.code, 2)
        self.cli('--mode', 'test', '--check', '--weights', 'published')
        self.assertFalse(self.directory.exists())

    def test_check_rejects_unmarked_or_modified_checkpoint(self):
        self.train_record()
        self.marker.unlink()
        with self.assertRaisesRegex(ValueError, 'marker'):
            run.resolve_weights(self.args, self.plan, self.source)
        self.train_record()
        self.checkpoint.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            run.resolve_weights(self.args, self.plan, self.source)
        with self.assertRaises(SystemExit):
            self.cli('--mode', 'test', '--check')

    def test_configuration_and_source_manifest_are_checked(self):
        self.train_record()
        for key, value in [('seed', 0), ('workers', 3), ('augmentation', {})]:
            saved = json.loads(self.marker.read_text())
            saved['settings'][key] = value
            run.write_json(self.marker, saved)
            with self.assertRaises(ValueError):
                run.resolve_weights(self.args, self.plan, self.source)
            self.train_record()
        (self.data / 'RIM_ONE_r3_train.csv').write_text('image,mask\nx,y\nx,y\n')
        with self.assertRaisesRegex(ValueError, 'CSV'):
            run.resolve_weights(self.args, self.plan, self.source)

    def test_train_checks_only_source_and_test_checks_only_targets(self):
        self.train_record()
        self.init.unlink()
        for name in run.domain_csvs(self.source):
            (self.data / name).unlink()
        self.cli('--mode', 'test', '--check')
        with self.assertRaises(SystemExit):
            self.cli('--mode', 'train', '--check')
        self.init.write_bytes(b'initial')
        for name in run.domain_csvs(self.source):
            (self.data / name).write_text('image,mask\nx,y\n')
        (self.data / 'REFUGE_Valid.csv').unlink()
        self.cli('--mode', 'train', '--check')
        with self.assertRaises(SystemExit):
            self.cli('--mode', 'all', '--check')

    def test_all_orders_jobs_and_reuses_checked_model(self):
        events = []
        def train(args, plan, source):
            events.append(('train', source))
        def test(args, plan, source, methods):
            events.append(('test', source))
        with patch.object(run, 'run_training', side_effect=train), patch.object(run, 'run_testing', side_effect=test), \
                patch.object(run, 'write_results'), patch.object(run, 'write_train_summary'):
            self.cli('--sources', 'A', 'B')
        self.assertEqual(events, [('train', self.source), ('test', self.source), ('train', 'REFUGE'), ('test', 'REFUGE')])
        self.train_record()
        self.args.mode = 'all'
        with patch.object(run.subprocess, 'run') as launch:
            run.run_training(self.args, self.plan, self.source)
            launch.assert_not_called()
            self.init.write_bytes(b'new')
            with self.assertRaisesRegex(ValueError, 'pretrained_sha256'):
                run.run_training(self.args, self.plan, self.source)
            launch.assert_not_called()

    def test_training_and_all_methods_propagate_seed(self):
        self.train_record()
        with patch.object(run.subprocess, 'run') as launch:
            run.run_testing(self.args, self.plan, self.source, ['tact', 'tent'])
            cmd = launch.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--seed') + 1], '42')
            self.assertIn('--require-trained', cmd)
            self.assertEqual(cmd[cmd.index('--models') + 1], str(self.checkpoint.parent.parent))
        for method in ['train', *reproduce.COMPARISON_METHODS]:
            argv = ['reproduce.py', 'OPTIC', '--source', self.source, '--data', str(self.data),
                    '--models', str(self.checkpoint.parent.parent), '--method', method,
                    '--seed', '42', '--pretrained-root', str(self.init.parent)]
            with patch.object(sys, 'argv', argv), patch.object(reproduce.subprocess, 'run') as launch:
                reproduce.main()
                cmd = launch.call_args.args[0]
                self.assertEqual(cmd.count('--seed'), 1)
                self.assertEqual(cmd[cmd.index('--seed') + 1], '42')

    def test_bad_seed_and_wrong_device_rejected(self):
        for key, value in [('--seed', '-1'), ('--seed', str(2**32)), ('--device', 'cuda:x')]:
            with self.assertRaises(SystemExit):
                self.cli('--check', key, value)

    def test_no_resume_archives_partial_state_and_writes_a_fresh_model(self):
        self.args.mode = 'train'
        self.args.resume = False
        self.args.keep_state = False
        self.args.state_every = 1
        self.checkpoint.parent.mkdir(parents=True)
        partial = self.checkpoint.with_name('training_state.pt')
        partial.write_bytes(b'previous')
        def train(command, **kwargs):
            self.assertFalse(partial.exists())
            self.assertIn('--resume', command)
            self.checkpoint.write_bytes(b'fresh')
        with patch.object(run.subprocess, 'run', side_effect=train):
            run.run_training(self.args, self.plan, self.source)
        archived, = self.checkpoint.parent.glob('training_state.previous-*.pt')
        self.assertEqual(archived.read_bytes(), b'previous')
        self.assertEqual(self.checkpoint.read_bytes(), b'fresh')
        self.assertTrue(self.marker.is_file())

    def test_invalid_or_incomplete_epoch_checkpoint_rejected(self):
        expected = run.train_settings(self.args, self.plan, self.source)
        keys = ('seed', 'image_size', 'batch_size', 'optimizer', 'lr', 'lr_scheduler', 'momentum',
                'weight_decay', 'augmentation', 'pretrained_sha256', 'csv_sha256', 'benchmark', 'backbone')
        signature = {key: expected[key] for key in keys}
        signature.update(Source_Dataset=self.source, num_workers=0, num_epochs=2,
                         dataset_root=str(self.data), lossmap=['bce', 'dice'])
        partial = dict(signature=signature, model={}, epoch=1, optimizer={}, scheduler={},
                       rng={}, best_loss=1., best_epoch=1)
        run.validate_partial(partial, expected)
        with self.assertRaisesRegex(ValueError, 'settings changed'):
            run.validate_partial(partial, dict(expected, seed=7))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            run.validate_partial(dict(partial, epoch=3), expected)
        del partial['rng']
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            run.validate_partial(partial, expected)

    def test_checkpoint_signature_guards_worker_and_initialization(self):
        cfg = SimpleNamespace(Source_Dataset=self.source, backbone='resnet34', in_ch=3, out_ch=2,
                              image_size=64, num_epochs=2, batch_size=8, optimizer='SGD',
                              lr_scheduler='Epoch', lr=0.001, momentum=0.99, weight_decay=0.0005,
                              beta1=0.9, beta2=0.99, seed=42, num_workers=0,
                              lossmap=['bce', 'dice'], dataset_root=str(self.data))
        with patch.dict('os.environ', {'TACT_PRETRAINED_ROOT': str(self.init.parent)}):
            def signature():
                return state.training_signature(cfg, run.domain_csvs(self.source), 'OPTIC')
            original = signature()
            cfg.num_workers = 3
            self.assertNotEqual(original, signature())
            cfg.num_workers = 0
            self.init.write_bytes(b'changed')
            self.assertNotEqual(original, signature())


class TrainingTest(unittest.TestCase):
    def test_geometric_transforms_move_the_mask_with_the_image(self):
        try:
            from OPTIC.dataloaders import transform as optic
            from Prostate.dataloaders import transform as prostate
        except ModuleNotFoundError as error:
            if error.name != 'batchgenerators':
                raise
            self.skipTest('Install batchgenerators for paired-mask tests')
        mask = np.zeros((1, 64, 64), dtype=np.uint8)
        mask[:, 6:22, 9:21] = 1
        mask[:, 9:14, 12:17] = 2
        for module, channels in [(optic, 3), (prostate, 1)]:
            image = np.repeat((mask > 0).astype(np.float32), channels, axis=0) * 255
            np.random.seed(42)
            transforms = module.get_train_transform((64, 64)).transforms
            spatial, flip = transforms[:2]
            self.assertEqual((spatial.label_key, flip.label_key), ('mask', 'mask'))
            self.assertEqual(spatial.order_seg, 0)
            # Exercise the real collator as well as its configuration.
            out = module.collate_fn_w_transform([(image, mask, str(i)) for i in range(16)], (64, 64))
            labels = out['mask'][:, 0] > 0
            pixels = out['data'][:, 0] > 100
            self.assertTrue((labels != (mask > 0)).any())
            self.assertTrue(np.all((pixels & labels).sum((1, 2)) > 0))
            self.assertTrue(np.isin(out['mask'], [0, 1, 2]).all())
            if module is optic:
                self.assertTrue(np.all(out['mask'][:, 1] <= out['mask'][:, 0]))

    def test_unreadable_checkpoint_fails_closed(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest('Install torch for the resume test')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'training_state.pt'
            path.write_bytes(b'interrupted')
            with self.assertRaisesRegex(ValueError, 'damaged training state'):
                state.load_training_state(path)

    def test_checkpoint_restores_randomness_and_optimizer(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest('Install torch for the resume test')
        import random
        with tempfile.TemporaryDirectory() as tmp:
            def trainer():
                model = torch.nn.Linear(2, 1)
                optim = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
                return SimpleNamespace(model=model, optimizer=optim, scheduler=torch.optim.lr_scheduler.StepLR(optim, 1),
                                       state_path=str(Path(tmp) / 'training_state.pt'), signature={'v': 2},
                                       num_epochs=2, resume=True, state_every=1)
            def step(obj):
                obj.optimizer.zero_grad()
                x = torch.rand(2, 2) + np.random.random() + random.random()
                obj.model(x).square().mean().backward()
                obj.optimizer.step()
                obj.scheduler.step()
            state.set_seed(42)
            one = trainer()
            step(one)
            state.save_epoch_state(one, 1, 0.5, 1)
            step(one)
            two = trainer()
            self.assertEqual(state.resume_training(two), (1, 0.5, 1))
            step(two)
            for left, right in zip(one.model.parameters(), two.model.parameters()):
                self.assertTrue(torch.equal(left, right))
            two.signature['v'] = 3
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                state.resume_training(two)


if __name__ == '__main__':
    unittest.main()
