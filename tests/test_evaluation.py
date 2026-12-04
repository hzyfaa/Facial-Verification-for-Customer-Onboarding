"""
Automated checks for src/evaluation.py.

run (from the repository root, in the .venv environment):
    python -m pytest tests/test_evaluation.py -v

Both tests use small made-up scores so answers can be worked out manually.
"""

import numpy as np

from src.evaluation import (
    best_accuracy_threshold,
    classification_metrics,
    decision_rates,
    two_thresholds,
)

# 4 different-person pairs (0) and 4 same-person pairs (1)
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def test_best_accuracy_threshold_and_metrics():
    """The best cutoff is chosen, ties go to the higher cutoff, metrics match."""
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])

    # cutoff 0.4: only the different-person 0.6 is wrong -> 7/8 correct
    # cutoff 0.7: only the same-person 0.4 is wrong -> 7/8 correct
    # tie, so the higher cutoff (fewer false acceptances) is kept
    threshold = best_accuracy_threshold(Y, scores)
    assert threshold == 0.7

    # at 0.7: 3 same-person pairs found, no different-person pair accepted
    metrics = classification_metrics(Y, scores, threshold)
    assert metrics["accuracy"] == 7 / 8
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 3 / 4


def test_two_thresholds_and_rates():
    """With no errors allowed, every uncertain pair goes to review."""
    scores = np.array([0.1, 0.2, 0.4, 0.8, 0.3, 0.5, 0.7, 0.9])

    # no false acceptances: accept only above the highest different-person
    # score (0.8), so from 0.9
    # no false rejections: reject only below the lowest same-person score (0.3)
    reject_below, accept_from = two_thresholds(Y, scores, max_far=0, max_frr=0)
    assert (reject_below, accept_from) == (0.3, 0.9)

    # rejected: 0.1, 0.2, accepted: 0.9, review: the other 5 of 8 pairs
    rates = decision_rates(Y, scores, reject_below, accept_from)
    assert rates["far"] == 0
    assert rates["frr"] == 0
    assert rates["review_rate"] == 5 / 8
