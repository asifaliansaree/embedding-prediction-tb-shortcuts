"""Metrics from the cheat-sheet. All take y (0/1) and p (probability of TB)."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sens_at_spec(y, p, spec=0.90):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins=15):
    """Binary expected calibration error: |predicted P(TB) - observed TB rate|, bin-weighted."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(y, p, n_bins=10):
    """(mean predicted, observed rate, count) per bin, for reliability diagrams."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [(p[bins == b].mean(), y[bins == b].mean(), int((bins == b).sum()))
            for b in range(n_bins) if (bins == b).any()]


def all_metrics(y, p, prefix=""):
    if len(np.unique(y)) < 2:
        return {}
    return {f"{prefix}auroc": roc_auc_score(y, p), f"{prefix}auprc": average_precision_score(y, p),
            f"{prefix}sens@spec90": sens_at_spec(y, p), f"{prefix}ece": ece(y, p), f"{prefix}n": len(y)}


def bootstrap_ci(y, p, fn=roc_auc_score, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1. Choose it on VALIDATION, apply to test."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sens_spec(y, p, thr, prefix=""):
    y, pred = np.asarray(y), np.asarray(p) >= thr
    return {f"{prefix}sens": float(pred[y == 1].mean()) if (y == 1).any() else np.nan,
            f"{prefix}spec": float((~pred[y == 0]).mean()) if (y == 0).any() else np.nan}
