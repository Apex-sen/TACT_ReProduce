"""Offline checks against the source archive for M4cheal/TACT at 90d15bc.

Use Python text mode to ignore only platform newline differences. The entry
scripts also contain local I/O, logging, and device setup outside these blocks.
"""
from pathlib import Path
import hashlib
import unittest


ROOT = Path(__file__).resolve().parents[1]
# SHA-256 values computed from upstream, never from a local training run.
ENTRY_DIGESTS = {
    'OPTIC/TACT.py': '9f036bca639b6cb470de1129390842be25fb3ade569ae115f4031a66c37387d7',
    'OPTIC/segformer_TACT.py': '25271fff590201de543d955aae33a9e0a63595d66d5b42255216494f2f90f7bf',
    'Prostate/TACT.py': 'a23cb09da300ad0b372285fc27b62a379b2294da51256e8c60deaeecc2f6de79',
    'polyp/TACT.py': '007cf14484a4bfe2efe8d89b33d3952f712396abfe3a04d8a2c4d83b79af5c56',
}
MODULE_DIGESTS = {
    'OPTIC/utils/pixel_contras_loss_our.py': '6ed91434f7e528bb47509ab3f0a4a8c05cbcc2a67f99f68d6a51b0618b107023',
    'OPTIC/utils/memory_fft.py': 'f01439deb8b20216869486d7c0d88cf6c2e016983ad7e8c0e93e8348aae04f16',
    'OPTIC/utils/utils.py': '572d5f26c704517aa1eef11fe1bd7f12eda21386de402b08b95ea79b093f9f13',
    'OPTIC/SaRA/adamw2.py': '9bf88f57a88246959e4820e55a8948c86728234d441f32d0baae342cfd0f8826',
    'OPTIC/networks/ResUnet.py': '52cf7e4dfae9b64026ed228d6fa55f25071d6e648e1561db5b97fba4ce2602a1',
    'OPTIC/utils/config.py': 'c2cac7053290b4ee664fd988b0bbd693dc8de57c464cb063ec683786f1d1218a',
    'OPTIC/networks/segformer/segformer.py': '64a8812cabd3e89ddf9e7162d21d697d1f08cd1699721499c795fa4797d1e6d8',
    'Prostate/utils/pixel_contras_loss_our.py': 'e7432d5ba1be311a73e9e14dd4603eb102d2ff722bbff7d40269f22e115478fc',
    'Prostate/utils/memory_fft.py': '5d8fbc358c079c6d963028884cd15858637b4d6bea5bd4eb610fc4695d8c2a1d',
    'Prostate/utils/utils.py': '572d5f26c704517aa1eef11fe1bd7f12eda21386de402b08b95ea79b093f9f13',
    'Prostate/SaRA/adamw2.py': '9bf88f57a88246959e4820e55a8948c86728234d441f32d0baae342cfd0f8826',
    'Prostate/networks/ResUnet.py': 'eaa184319ec4c12a1863a8d7f195c19159ab8afaaaacfc8b5c5147c8bb4b5a42',
    'Prostate/utils/config.py': 'c2cac7053290b4ee664fd988b0bbd693dc8de57c464cb063ec683786f1d1218a',
    'polyp/utils/pixel_contras_loss_our.py': 'e7432d5ba1be311a73e9e14dd4603eb102d2ff722bbff7d40269f22e115478fc',
    'polyp/utils/memory_fft.py': '5d8fbc358c079c6d963028884cd15858637b4d6bea5bd4eb610fc4695d8c2a1d',
    'polyp/utils/utils.py': '572d5f26c704517aa1eef11fe1bd7f12eda21386de402b08b95ea79b093f9f13',
    'polyp/SaRA/adamw2.py': '9bf88f57a88246959e4820e55a8948c86728234d441f32d0baae342cfd0f8826',
    'polyp/networks/ResUnet.py': '52cf7e4dfae9b64026ed228d6fa55f25071d6e648e1561db5b97fba4ce2602a1',
    'polyp/utils/config.py': 'c2cac7053290b4ee664fd988b0bbd693dc8de57c464cb063ec683786f1d1218a',
}


def digest(source):
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def core(source):
    def section(start, stop):
        left = source.index(start)
        return source[left:source.index(stop, left)].rstrip()

    # PixelContrastLoss defaults to cuda:0 upstream. Explicit placement is the
    # only accommodation inside the initialization block.
    setup = section('        self.image_size = config.image_size', '        # Print Information')
    setup = setup.replace('                                    device=self.device,\n', '', 1)
    return '\n'.join((
        section('@torch.jit.script', 'class TACT'),
        setup,
        section('        self.model.load_state_dict(checkpoint, strict=True)', '    def run('),
        section('            x, y = data', '            save_pred ='),
        section("    parser.add_argument('--optimizer'", "    parser.add_argument('--iters'"),
    ))


class OfficialTactTest(unittest.TestCase):
    def test_adaptation_and_inference(self):
        for name, expected in ENTRY_DIGESTS.items():
            with self.subTest(entry=name):
                source = (ROOT / name).read_text(encoding='utf-8')
                self.assertEqual(digest(core(source)), expected)
                self.assertEqual(source.count('self.model.load_state_dict(self.target_model.state_dict())'), 1)
                self.assertIn('device=self.device,', source)

    def test_original_dependencies(self):
        for name, expected in MODULE_DIGESTS.items():
            with self.subTest(module=name):
                source = (ROOT / name).read_text(encoding='utf-8')
                if name.endswith('/utils/config.py'):
                    # Local checkpoint helpers and Logger are separate from the losses.
                    source = source[source.index('def GDL_loss('):source.index('class EpochLR')]
                self.assertEqual(digest(source), expected)
