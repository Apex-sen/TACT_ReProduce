"""Threshold-swept enhanced alignment for sigmoid probability maps."""

from collections import defaultdict
from statistics import fmean

import numpy as np


LEVELS = 256
EPS = np.spacing(1.0)


def enhanced_alignment_curve(probability, reference):
    """Return percent E-measure at all 256 ascending thresholds."""
    probability = np.asarray(probability, dtype=np.float64)
    foreground = np.asarray(reference) >= 0.5
    if probability.shape != foreground.shape or probability.size < 2:
        raise ValueError('E-measure requires matching prediction and reference maps with at least two pixels')
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError('E-measure expects finite probabilities in [0, 1]')

    levels = (probability * (LEVELS - 1)).astype(np.uint8)
    positives = np.bincount(levels[foreground], minlength=LEVELS)
    negatives = np.bincount(levels[~foreground], minlength=LEVELS)
    true_positive = positives[::-1].cumsum()[::-1]
    false_positive = negatives[::-1].cumsum()[::-1]
    size = probability.size
    truth_positive = int(foreground.sum())
    predicted_positive = true_positive + false_positive
    if truth_positive == 0:
        enhanced_sum = size - predicted_positive
    elif truth_positive == size:
        enhanced_sum = predicted_positive
    else:
        prediction_mean = predicted_positive / size
        reference_mean = truth_positive / size
        enhanced_sum = np.zeros(LEVELS)
        regions = (
            (true_positive, 1 - prediction_mean, 1 - reference_mean),
            (false_positive, 1 - prediction_mean, -reference_mean),
            (truth_positive - true_positive, -prediction_mean, 1 - reference_mean),
            (size - truth_positive - false_positive, -prediction_mean, -reference_mean),
        )
        for count, centered_prediction, centered_reference in regions:
            alignment = (2 * centered_prediction * centered_reference
                         / (centered_prediction**2 + centered_reference**2 + EPS))
            enhanced_sum += count * (alignment + 1)**2 / 4
    return 100 * enhanced_sum / (size - 1 + EPS)


class Emax:
    """Accumulate image curves by domain and retain a common source-stream threshold."""

    def __init__(self):
        self.curve_sums = defaultdict(lambda: np.zeros(LEVELS))
        self.counts = defaultdict(int)

    def update(self, predictions, references, domains):
        if not len(predictions) == len(references) == len(domains):
            raise ValueError('Expected a reference and target domain for every prediction')
        for prediction, reference, domain in zip(predictions, references, domains):
            self.curve_sums[domain] += enhanced_alignment_curve(prediction[0], reference[0])
            self.counts[domain] += 1

    def scores(self):
        result = {domain: float((curve / self.counts[domain]).max())
                  for domain, curve in self.curve_sums.items()}
        result['domain_mean'] = fmean(result.values())
        result['sample_mean'] = float((sum(self.curve_sums.values()) / sum(self.counts.values())).max())
        return result
