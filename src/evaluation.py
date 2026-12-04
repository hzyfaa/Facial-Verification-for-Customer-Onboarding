"""
Shared evaluation functions for the model comparison and two-threshold notebooks.

Every function takes the labels y (1 = same person, 0 = different people) and a
model's scores (higher means more likely the same person), as saved by
src/model_data.py. Scores can be on any scale (probabilities, cosine similarities,
SVM decision values), because every threshold is chosen from the scores themselves.

Thresholds are always chosen on validation scores and then applied, unchanged,
to test scores.

Decision rules:
    one threshold:   same person if score >= threshold
    two thresholds:  accept if score >= accept_from,
                     reject if score <  reject_below,
                     otherwise send to manual review
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def best_accuracy_threshold(y, scores) -> float:
    """
    The threshold that gives the highest accuracy on these scores.

    Used on validation scores, so each model gets its own fair cutoff.
    """
    y = np.asarray(y)
    # fpr: share of different-person pairs at or above each threshold
    # tpr: share of same-person pairs at or above each threshold
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    n_same, n_diff = (y == 1).sum(), (y == 0).sum()

    # correct = same-person pairs above the threshold
    #         + different-person pairs below it
    accuracy = (tpr * n_same + (1 - fpr) * n_diff) / len(y)

    # thresholds run from high to low, so on a tie, the higher threshold is kept
    # (the one with fewer false acceptances)
    return float(thresholds[np.argmax(accuracy)])


def classification_metrics(y, scores, threshold: float) -> dict:
    """Accuracy, precision, recall and F1 at a threshold, plus ROC-AUC."""
    predicted = (np.asarray(scores) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, scores)
    }


def two_thresholds(y, scores, max_far: float, max_frr: float) -> tuple[float, float]:
    """
    Choose the reject and accept thresholds that meet the error targets.

    max_far: highest allowed share of different-person pairs that are accepted
             (false acceptance rate)
    max_frr: highest allowed share of same-person pairs that are rejected
             (false rejection rate)

    Returns (reject_below, accept_from). Everything in between should be reviewed.
    """
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)

    # const for floating-point rounding
    # a rate exactly at the target (e.g., 125 / 2500 = 5%) counts as meeting it
    tol = 1e-9

    # accept: the lowest threshold that keeps false acceptances within max_far
    accept_from = thresholds[fpr <= max_far + tol].min()

    # reject: the highest threshold that keeps false rejections within max_frr
    # (same-person pairs below the threshold are rejected, so FRR = 1 - tpr)
    reject_below = thresholds[1 - tpr <= max_frr + tol].max()

    # if the two overlap, the model meets both targets without any review
    reject_below = min(reject_below, accept_from)
    return float(reject_below), float(accept_from)


def decision_rates(y, scores, reject_below: float, accept_from: float) -> dict:
    """
    Apply the two thresholds and measure the outcome.

    far: share of different-person pairs accepted
    frr: share of same-person pairs rejected
    review_rate: share of all pairs sent to manual review
    """
    y, scores = np.asarray(y), np.asarray(scores)
    accepted = scores >= accept_from
    rejected = scores < reject_below
    review = ~accepted & ~rejected

    return {
        "far": accepted[y == 0].mean(),
        "frr": rejected[y == 1].mean(),
        "review_rate": review.mean(),
    }
