"""Accuracy, calibration and conformal metrics for multi-label GO predictions (Person 3).

Conventions: P, Y and mask are dense (proteins x terms) arrays, P in [0, 1], Y in {0, 1}.

`mask` marks the pairs that count: 1 = evaluate, 0 = ignore. The time split hides every
(protein, term) pair that was already known in the old release, which is 63% of the positive
test pairs in time_F. Every metric here therefore takes the mask; leaving it out would credit
the model for pairs it was trained on and make the hardest split look like the easiest.
"""
import numpy as np
from sklearn.metrics import average_precision_score


# ---------- accuracy ----------
def fmax(P, Y, mask, thresholds=np.linspace(0.01, 0.99, 99)):
    """CAFA protein-centric Fmax over the counted pairs. Returns (Fmax, threshold).

    Precision is averaged over proteins with at least one prediction, recall over proteins
    with at least one counted true term.
    """
    M = mask.astype(bool)
    n_true = (M & (Y > 0)).sum(1)
    keep = n_true > 0
    if not keep.any():
        return np.nan, np.nan
    P, Y, M, n_true = P[keep], Y[keep], M[keep], n_true[keep]
    best = (0.0, np.nan)
    for t in thresholds:
        pred = (P >= t) & M
        n_pred = pred.sum(1)
        tp = (pred & (Y > 0)).sum(1)
        covered = n_pred > 0
        if not covered.any():
            continue
        prec = (tp[covered] / n_pred[covered]).mean()
        rec = (tp / n_true).mean()
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        if f > best[0]:
            best = (float(f), float(t))
    return best


def macro_aupr(P, Y, mask, min_pos=1):
    """Mean average precision over terms with >= min_pos counted positives."""
    vals = []
    for j in range(Y.shape[1]):
        m = mask[:, j].astype(bool)
        y = Y[m, j]
        if min_pos <= y.sum() < len(y):
            vals.append(average_precision_score(y, P[m, j]))
    return float(np.mean(vals)) if vals else np.nan


# ---------- calibration ----------
def ece_equal_mass(p, y, n_bins=10):
    """ECE with equal-mass (quantile) bins for one term. p, y are 1-D and already masked."""
    if len(p) == 0:
        return np.nan
    bins = np.array_split(np.argsort(p), n_bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)) / len(p))


def overconfidence(p, y):
    """Signed calibration gap: mean predicted minus observed frequency.

    Positive = the model claims more confidence than it earns. H2 asks for the direction of
    the shift, not only its size, so this is reported next to the (unsigned) ECE.
    """
    return float(np.mean(p) - np.mean(y)) if len(p) else np.nan


def per_term_calibration(P, Y, mask, min_pos=30, n_bins=10):
    """Mean ECE, Brier and signed gap over terms with >= min_pos counted positives."""
    ece, brier, over = [], [], []
    for j in range(Y.shape[1]):
        m = mask[:, j].astype(bool)
        p, y = P[m, j], Y[m, j]
        if y.sum() < min_pos:
            continue
        ece.append(ece_equal_mass(p, y, n_bins))
        brier.append(np.mean((p - y) ** 2))
        over.append(overconfidence(p, y))
    if not ece:
        return {"ece": np.nan, "brier": np.nan, "overconf": np.nan, "n_terms": 0}
    return {"ece": float(np.mean(ece)), "brier": float(np.mean(brier)),
            "overconf": float(np.mean(over)), "n_terms": len(ece)}


def brier_pooled(P, Y, mask):
    """Brier score over all counted pairs (used inside identity bins, where terms are small)."""
    m = mask.astype(bool)
    return float(np.mean((P[m] - Y[m]) ** 2)) if m.any() else np.nan


def reliability_pooled(P, Y, mask, min_pred=0.01, n_bins=10):
    """Pooled reliability curve (equal-mass bins), ignoring predictions below min_pred.

    The proposal asks for this because per-term ECE cannot be drawn: with ~97% near-zero
    negatives the pooled curve is the only readable picture of the whole output.
    Returns rows of (mean predicted, observed fraction, n).
    """
    m = mask.astype(bool) & (P >= min_pred)
    p, y = P[m], Y[m]
    if len(p) == 0:
        return np.empty((0, 3))
    bins = np.array_split(np.argsort(p), n_bins)
    return np.array([[p[b].mean(), y[b].mean(), len(b)] for b in bins if len(b)])


def bootstrap(fn, P, Y, mask, n=200, seed=0):
    """Resample proteins; return (estimate, 2.5th, 97.5th percentile) for a scalar fn(P, Y, mask)."""
    rng = np.random.default_rng(seed)
    est = fn(P, Y, mask)
    vals = [fn(P[i], Y[i], mask[i]) for i in
            (rng.integers(0, len(P), len(P)) for _ in range(n))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


# ---------- selective prediction ----------
def risk_coverage(confidence, correct):
    """Sort by confidence descending; return (coverage, risk) arrays.

    Used to compare the model's own confidence with the identity to the closest training
    protein as the signal for when to abstain.
    """
    order = np.argsort(-confidence)
    err = 1 - correct[order]
    k = np.arange(1, len(err) + 1)
    return k / len(err), np.cumsum(err) / k


# ---------- conformal risk control (false negative rate) ----------
def fnr_per_protein(P, Y, mask, lam):
    """Share of counted true terms per protein that fall below the threshold lam."""
    M = mask.astype(bool)
    pos = (M & (Y > 0)).sum(1)
    missed = (M & (Y > 0) & (P < lam)).sum(1)
    return np.where(pos > 0, missed / np.maximum(pos, 1), 0.0)


def crc_threshold(P_cal, Y_cal, mask_cal, alpha=0.1,
                  grid=np.concatenate([[0.0], np.logspace(-6, 0, 2001)])):
    """Conformal risk control (Angelopoulos et al. 2022) for the FNR, loss bounded by B = 1.

    Largest lambda with  n/(n+1) * Rhat(lambda) + 1/(n+1) <= alpha.
    """
    keep = (mask_cal.astype(bool) & (Y_cal > 0)).sum(1) > 0
    if not keep.any():
        return 0.0
    P_cal, Y_cal, mask_cal = P_cal[keep], Y_cal[keep], mask_cal[keep]
    n = len(P_cal)
    best = 0.0
    for lam in grid:  # the FNR is monotone non-decreasing in lambda
        r = fnr_per_protein(P_cal, Y_cal, mask_cal, lam).mean()
        if n / (n + 1) * r + 1 / (n + 1) <= alpha:
            best = float(lam)
        else:
            break
    return best


def conformal_report(P_test, Y_test, mask_test, lam, n_boot=0, seed=0):
    """Realised FNR and average prediction-set size at threshold lam.

    With n_boot > 0 the realised FNR also gets a percentile interval from resampling the
    test proteins at a fixed lam. That is the interval needed to say whether a measured
    FNR is distinguishable from the target alpha: the identity bins hold as few as 165
    proteins, where the binomial scatter around alpha = 0.1 alone is about 0.023. It does
    not cover the variance of lam itself over calibration draws, which is a separate and
    larger source of spread when the calibration bin is small.
    """
    keep = (mask_test.astype(bool) & (Y_test > 0)).sum(1) > 0
    if not keep.any():
        return {"lambda": lam, "fnr": np.nan, "fnr_lo": np.nan, "fnr_hi": np.nan,
                "mean_set_size": np.nan, "n_proteins": 0}
    P, Y, M = P_test[keep], Y_test[keep], mask_test[keep]
    sets = (P >= lam) & M.astype(bool)
    loss = fnr_per_protein(P, Y, M, lam)
    lo, hi = np.nan, np.nan
    if n_boot:
        rng = np.random.default_rng(seed)
        draws = loss[rng.integers(0, len(loss), (n_boot, len(loss)))].mean(1)
        lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
    return {"lambda": lam,
            "fnr": float(loss.mean()),
            "fnr_lo": lo,
            "fnr_hi": hi,
            "mean_set_size": float(sets.sum(1).mean()),
            "n_proteins": int(keep.sum())}


def calibration_equal_n(P, Y, mask, groups, names, n_draws=50, min_pos=10, n_bins=10, seed=0,
                        common_terms=False):
    """Per-term calibration per group, every group subsampled to the smallest group's size.

    Equal-mass ECE is biased upwards and the bias grows as the sample shrinks (on perfectly
    calibrated synthetic data it runs at 0.086 for n=167 and 0.024 for n=2000). The identity
    bins differ in size by a factor of three, so comparing their raw ECE measures sample size,
    not calibration. H3 therefore has to be read from equal-sized draws.

    With common_terms, every group is scored on the same GO terms: those with >= min_pos
    counted positives in every group. Otherwise each group averages over the terms it happens
    to have enough positives for, and proteins without a close relative carry different
    functions, so the comparison would mix the distance effect with a term-mix effect.

    Returns {name: {"ece", "ece_sd", "overconf", "n_used", "n_total", "n_draws", "n_terms"}}.
    """
    rng = np.random.default_rng(seed)
    idx = {g: np.where(groups == g)[0] for g in names}
    idx = {g: i for g, i in idx.items() if len(i)}
    if not idx:
        return {}
    if common_terms:
        keep = np.ones(Y.shape[1], bool)
        for i in idx.values():
            keep &= ((Y[i] > 0) & mask[i].astype(bool)).sum(0) >= min_pos
        if not keep.any():
            return {}
        P, Y, mask, min_pos = P[:, keep], Y[:, keep], mask[:, keep], 1
    n_use = min(len(i) for i in idx.values())
    out = {}
    for g, i in idx.items():
        ece, over = [], []
        draws = 1 if len(i) == n_use else n_draws
        for _ in range(draws):
            s = i if draws == 1 else rng.choice(i, n_use, replace=False)
            r = per_term_calibration(P[s], Y[s], mask[s], min_pos, n_bins)
            if r["n_terms"]:
                ece.append(r["ece"])
                over.append(r["overconf"])
        out[g] = {"ece": float(np.mean(ece)) if ece else np.nan,
                  "ece_sd": float(np.std(ece)) if ece else np.nan,
                  "overconf": float(np.mean(over)) if over else np.nan,
                  "n_used": n_use, "n_total": len(i), "n_draws": draws,
                  "n_terms": int(Y.shape[1]) if common_terms else np.nan}
    return out


def calibration_at_n(P, Y, mask, n_use, n_draws=30, min_pos=30, n_bins=10, seed=0):
    """Calibration from subsamples of a fixed size, drawn without replacement.

    The equal-mass ECE is biased upwards and the bias grows as n shrinks, so a bootstrap
    with replacement cannot give it a usable interval: a resample holds only about 63% of
    the proteins as distinct values, which makes the bias larger inside every replicate
    than in the original sample. The point estimate then falls below its own percentile
    interval, and the reversed interval does not fix it because the shift is systematic
    rather than symmetric. Drawing a fixed n_use without replacement keeps the bias equal
    across everything compared, which is what makes H2 readable across splits of different
    test-set size (same argument as calibration_equal_n makes across identity bins).

    Returns {"ece", "ece_sd", "overconf", "overconf_sd", "n_used", "n_total", "n_draws"}.
    """
    n_use = min(n_use, len(P))
    rng = np.random.default_rng(seed)
    draws = 1 if n_use == len(P) else n_draws
    ece, over = [], []
    for _ in range(draws):
        s = slice(None) if draws == 1 else rng.choice(len(P), n_use, replace=False)
        r = per_term_calibration(P[s], Y[s], mask[s], min_pos, n_bins)
        if r["n_terms"]:
            ece.append(r["ece"])
            over.append(r["overconf"])
    f = lambda v, g: float(g(v)) if v else np.nan  # noqa: E731
    return {"ece": f(ece, np.mean), "ece_sd": f(ece, np.std),
            "overconf": f(over, np.mean), "overconf_sd": f(over, np.std),
            "n_used": n_use, "n_total": len(P), "n_draws": draws}


def uncertainty_decomposition(P, U, mask):
    """Split an ensemble's predictive variance into an aleatoric and an epistemic part.

    For a 0/1 label and ensemble members with probabilities p_1..p_k, the law of total
    variance gives, per (protein, term) pair:

        p(1 - p)          =  mean_i p_i(1 - p_i)   +   var_i p_i
        total variance       aleatoric part            epistemic part (members disagree)

    `P` is the members' mean and `U` their standard deviation (numpy's default, ddof=0, which
    is what `ens5` stores), so the split is exact and needs no member probabilities.
    Returns the three parts as arrays of the counted pairs.
    """
    m = mask.astype(bool)
    total = (P * (1 - P))[m]
    epistemic = (U ** 2)[m]
    return total, total - epistemic, epistemic
