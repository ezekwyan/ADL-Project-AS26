"""Accuracy, calibration and conformal metrics for multi-label GO predictions.

Conventions: P and Y are dense (n_proteins x n_terms) arrays, P in [0, 1], Y in {0, 1}.
"""
import numpy as np
from sklearn.metrics import average_precision_score


# ---------- accuracy ----------
def fmax(P, Y, thresholds=np.linspace(0.01, 0.99, 99)):
    """CAFA protein-centric Fmax. Precision averaged over proteins with >= 1 prediction,
    recall averaged over all proteins with >= 1 true term."""
    has_true = Y.sum(1) > 0
    P, Y = P[has_true], Y[has_true]
    best = (0.0, 0.0)
    for t in thresholds:
        pred = P >= t
        n_pred = pred.sum(1)
        tp = (pred & (Y > 0)).sum(1)
        covered = n_pred > 0
        if not covered.any():
            continue
        prec = (tp[covered] / n_pred[covered]).mean()
        rec = (tp / Y.sum(1)).mean()
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        if f > best[0]:
            best = (f, t)
    return best


def macro_aupr(P, Y, min_pos=1):
    keep = Y.sum(0) >= min_pos
    return float(np.mean([average_precision_score(Y[:, j], P[:, j]) for j in np.where(keep)[0]]))


# ---------- calibration ----------
def ece_equal_mass(p, y, n_bins=10):
    """ECE with equal-mass (quantile) bins for one term."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)) / len(p))


def per_term_calibration(P, Y, min_pos=30, n_bins=10):
    """Mean equal-mass ECE and Brier over terms with >= min_pos positives in this set."""
    keep = np.where(Y.sum(0) >= min_pos)[0]
    if len(keep) == 0:
        return {"ece": np.nan, "brier": np.nan, "n_terms": 0}
    eces = [ece_equal_mass(P[:, j], Y[:, j], n_bins) for j in keep]
    briers = [np.mean((P[:, j] - Y[:, j]) ** 2) for j in keep]
    return {"ece": float(np.mean(eces)), "brier": float(np.mean(briers)), "n_terms": len(keep)}


def reliability_pooled(P, Y, min_pred=0.01, n_bins=10):
    """Pooled reliability curve (equal-mass bins) ignoring predictions below min_pred."""
    p, y = P.ravel(), Y.ravel()
    m = p >= min_pred
    p, y = p[m], y[m]
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return np.array([[p[b].mean(), y[b].mean(), len(b)] for b in bins if len(b)])


def bootstrap(fn, P, Y, n=200, seed=0, **kw):
    """Bootstrap over proteins; returns (estimate, low, high) for a scalar metric fn(P, Y)."""
    rng = np.random.default_rng(seed)
    est = fn(P, Y, **kw)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(P), len(P))
        vals.append(fn(P[idx], Y[idx], **kw))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi


def risk_coverage(confidence, correct):
    """Selective prediction: sort by confidence, return (coverage, risk) arrays."""
    order = np.argsort(-confidence)
    err = 1 - correct[order]
    k = np.arange(1, len(err) + 1)
    return k / len(err), np.cumsum(err) / k


# ---------- conformal risk control (false negative rate) ----------
def fnr_per_protein(P, Y, lam):
    pos = Y.sum(1)
    missed = ((P < lam) & (Y > 0)).sum(1)
    return np.where(pos > 0, missed / np.maximum(pos, 1), 0.0)


def crc_threshold(P_cal, Y_cal, alpha=0.1, grid=np.concatenate([[0.0], np.logspace(-6, 0, 2001)])):
    """Conformal risk control (Angelopoulos et al. 2022) for FNR, loss bounded by B = 1.
    Largest lambda with  n/(n+1) * Rhat(lambda) + 1/(n+1) <= alpha."""
    keep = Y_cal.sum(1) > 0
    P_cal, Y_cal = P_cal[keep], Y_cal[keep]
    n = len(P_cal)
    best = 0.0
    for lam in grid:  # FNR is monotone non-decreasing in lambda
        r = fnr_per_protein(P_cal, Y_cal, lam).mean()
        if n / (n + 1) * r + 1 / (n + 1) <= alpha:
            best = lam
        else:
            break
    return best


def conformal_report(P_test, Y_test, lam):
    keep = Y_test.sum(1) > 0
    sets = P_test[keep] >= lam
    return {"lambda": lam,
            "fnr": float(fnr_per_protein(P_test[keep], Y_test[keep], lam).mean()),
            "mean_set_size": float(sets.sum(1).mean())}
