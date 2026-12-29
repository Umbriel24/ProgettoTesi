import math

import numpy as np
import pytest

from dropstudy.evaluation import compute_metrics


def test_known_and_unseen_classes_are_separated():
    # La classe 2 è stata rimossa: i suoi campioni finiscono nella classe 0.
    targets = np.array([0, 0, 1, 1, 2, 2])
    predictions = np.array([0, 0, 1, 1, 0, 0])
    metrics = compute_metrics(targets, predictions, num_classes=3, dropped={2})

    assert metrics.accuracy == pytest.approx(4 / 6)
    assert metrics.accuracy_known == 1.0
    assert metrics.accuracy_unseen == 0.0
    # Falsi positivi della classe rimossa: precision 0.5, F1 2/3 per la classe 0.
    assert metrics.precision_known == pytest.approx((0.5 + 1) / 2)
    assert metrics.f1_known == pytest.approx((2 / 3 + 1) / 2)
    assert metrics.f1_unseen == 0.0
    assert metrics.f1_global == pytest.approx((2 / 3 + 1 + 0) / 3)
    assert [c.seen_in_training for c in metrics.per_class] == [True, True, False]


def test_without_dropped_classes():
    metrics = compute_metrics(np.array([0, 1]), np.array([0, 1]), 2, dropped=())
    assert metrics.f1_known == metrics.f1_global == 1.0
    assert math.isnan(metrics.accuracy_unseen)
