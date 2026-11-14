"""Metrics: exact-match accuracy with bootstrap CIs, and McNemar's test for paired solvers."""
import numpy as np
from scipy.stats import binomtest

from .data import norm


def correct(preds, golds):
    return np.array([norm(p) == norm(g) for p, g in zip(preds, golds)], dtype=bool)


def bootstrap_ci(hits, n_boot=1000, alpha=0.05, seed=0):
    """95% percentile bootstrap CI for the mean of a 0/1 vector."""
    hits = np.asarray(hits, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(hits, size=(n_boot, len(hits)), replace=True).mean(axis=1)
    return hits.mean(), np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def mcnemar(hits_a, hits_b):
    """Exact McNemar test on paired right/wrong outcomes. Returns (b, c, p) where
    b = A right & B wrong, c = A wrong & B right."""
    a, b_ = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def fmt(acc, lo, hi):
    return f"{100*acc:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
