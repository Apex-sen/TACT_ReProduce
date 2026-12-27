import unittest

import numpy as np

from polyp.utils.emax import Emax, enhanced_alignment_curve


def reference_curve(probability, foreground):
    levels = (probability * 255).astype(np.uint8)
    centered_reference = foreground - foreground.mean()
    scores = []
    for threshold in range(256):
        mask = levels >= threshold
        if not foreground.any():
            enhanced = ~mask
        elif foreground.all():
            enhanced = mask
        else:
            centered_mask = mask - mask.mean()
            alignment = (2 * centered_mask * centered_reference
                         / (centered_mask**2 + centered_reference**2 + np.spacing(1.0)))
            enhanced = (alignment + 1)**2 / 4
        scores.append(100 * enhanced.sum() / (mask.size - 1 + np.spacing(1.0)))
    return np.array(scores)


class EmaxTest(unittest.TestCase):
    def test_histogram_matches_pixelwise_threshold_scan(self):
        rng = np.random.default_rng(23)
        probability = rng.uniform(size=(11, 13))
        probability[0, :4] = [0, 1 / 255, 128 / 255, 1]
        for foreground in (rng.random(probability.shape) > 0.75,
                           np.zeros_like(probability, dtype=bool),
                           np.ones_like(probability, dtype=bool)):
            with self.subTest(positive_pixels=int(foreground.sum())):
                np.testing.assert_allclose(
                    enhanced_alignment_curve(probability, foreground),
                    reference_curve(probability, foreground),
                    rtol=0, atol=5e-13,
                )

    def test_source_peak_is_taken_after_averaging_images(self):
        foreground = np.tile([[True, False], [False, True]], (4, 4))
        high = np.where(foreground, 0.9, 0.75)
        low = np.where(foreground, 0.3, 0.05)
        evaluator = Emax()
        evaluator.update(np.array([high, high, low])[:, None],
                         np.array([foreground] * 3)[:, None], ['A', 'A', 'B'])
        scores = evaluator.scores()

        weighted = (2 * reference_curve(high, foreground) + reference_curve(low, foreground)) / 3
        self.assertAlmostEqual(scores['sample_mean'], weighted.max())
        self.assertAlmostEqual(scores['domain_mean'], (scores['A'] + scores['B']) / 2)
        self.assertLess(scores['sample_mean'], scores['domain_mean'])


if __name__ == '__main__':
    unittest.main()
