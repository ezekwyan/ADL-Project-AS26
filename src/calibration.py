"""Post-hoc recalibration fitted on a calibration set (Person 3).

Every calibrator follows the same contract:

    c = Temperature().fit(S_cal, Y_cal, mask_cal)
    P = c.predict(S_test)

`S` is the raw score from MODELS.md (a logit, except for `diamond`, where it is a sequence
identity and not a probability at all). `mask` marks the pairs that may be used; in the time
split the calibration set hides pairs that were already known in 2024, and fitting on them
would tune the calibrator on the model's own training signal.

IdentityAwarePlatt additionally takes `ident`, the identity to the closest training protein,
one value per protein (NaN = no hit). It is the H4 fix: a calibrator that is allowed to know
how far the protein sits from the training set.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-7


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _flat(S, Y, mask):
    """The counted pairs as 1-D arrays."""
    m = mask.astype(bool)
    return S[m], Y[m]


class Identity:
    """No recalibration: the model's own probability, for the 'raw' row of every table."""

    def __init__(self, is_logit=True):
        self.is_logit = is_logit

    def fit(self, S, Y, mask):
        return self

    def predict(self, S):
        return _sigmoid(S) if self.is_logit else np.clip(S, 0, 1)


class Temperature:
    """One global temperature for all terms (Guo et al. 2017), NLL on the counted cal pairs."""

    def fit(self, S, Y, mask):
        s, y = _flat(S, Y, mask)

        def nll(log_t):
            p = _sigmoid(s / np.exp(log_t)).clip(EPS, 1 - EPS)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        self.T = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
        return self

    def predict(self, S):
        return _sigmoid(S / self.T)


class Platt:
    """Per-term Platt scaling; terms with too few counted cal positives fall back to a pooled fit."""

    def __init__(self, min_pos=5):
        self.min_pos = min_pos

    def fit(self, S, Y, mask):
        s, y = _flat(S, Y, mask)
        g = LogisticRegression(C=1e4).fit(s.reshape(-1, 1), y)
        self.ab = np.tile([g.coef_[0, 0], g.intercept_[0]], (S.shape[1], 1))
        self.n_per_term = 0
        for j in range(S.shape[1]):
            m = mask[:, j].astype(bool)
            yj = Y[m, j]
            if self.min_pos <= yj.sum() < len(yj):
                f = LogisticRegression(C=1e4).fit(S[m, j].reshape(-1, 1), yj)
                self.ab[j] = [f.coef_[0, 0], f.intercept_[0]]
                self.n_per_term += 1
        return self

    def predict(self, S):
        return _sigmoid(S * self.ab[:, 0] + self.ab[:, 1])


class Isotonic:
    """Per-term isotonic regression; pooled fallback for rare terms."""

    def __init__(self, min_pos=5):
        self.min_pos = min_pos

    def fit(self, S, Y, mask):
        s, y = _flat(S, Y, mask)
        self.pooled = IsotonicRegression(out_of_bounds="clip").fit(s, y)
        self.models = []
        self.n_per_term = 0
        for j in range(S.shape[1]):
            m = mask[:, j].astype(bool)
            yj = Y[m, j]
            if self.min_pos <= yj.sum() < len(yj):
                self.models.append(IsotonicRegression(out_of_bounds="clip").fit(S[m, j], yj))
                self.n_per_term += 1
            else:
                self.models.append(None)
        return self

    def predict(self, S):
        return np.stack([(m or self.pooled).predict(S[:, j]) for j, m in enumerate(self.models)], 1)


class IdentityAwarePlatt:
    """H4 fix: per-term Platt plus a shared correction that depends on the identity of the
    closest training protein.

        logit p = z + c1*id + c2*id*z + c3*no_hit + c4*no_hit*z,   z = per-term Platt logit

    Fitted in two steps so the per-term shape and the distance effect stay separable.
    """

    def __init__(self, min_pos=5):
        self.platt = Platt(min_pos)

    @staticmethod
    def _feats(z, ident):
        no_hit = np.isnan(ident).astype(float)
        idv = np.nan_to_num(ident, nan=0.0)
        n_terms = z.shape[1]
        idm = np.repeat(idv[:, None], n_terms, 1).ravel()
        nh = np.repeat(no_hit[:, None], n_terms, 1).ravel()
        zz = z.ravel()
        return np.stack([zz, idm, idm * zz, nh, nh * zz], 1)

    def fit(self, S, Y, mask, ident):
        self.platt.fit(S, Y, mask)
        z = _logit(self.platt.predict(S))
        m = mask.astype(bool).ravel()
        self.corr = LogisticRegression(C=1e4).fit(self._feats(z, ident)[m], Y.ravel()[m])
        return self

    def predict(self, S, ident):
        z = _logit(self.platt.predict(S))
        return self.corr.predict_proba(self._feats(z, ident))[:, 1].reshape(S.shape)


#: name -> factory. `diamond` scores are not logits, so `raw` needs to know.
def build(name, is_logit=True):
    return {"raw": lambda: Identity(is_logit),
            "temperature": Temperature,
            "platt": Platt,
            "isotonic": Isotonic,
            "id_platt": IdentityAwarePlatt}[name]()


def cross_fit(name, S, Y, mask, ident=None, is_logit=True, k=5, seed=0):
    """Out-of-fold calibrated scores on the calibration set itself.

    Conformal risk control picks its threshold on the calibration set, and its guarantee
    needs the scores there to be exchangeable with the test scores. A calibrator fitted on
    the calibration set and then applied to it breaks that: on its own fitting data it is
    in-sample, on test it is not. Isotonic regression shows it most clearly - every score
    region without a calibration positive is set to exactly 0, so the calibration set has no
    positive there and the test set does - but every fitted calibrator does it to some
    degree. Each protein's score here comes from a calibrator fitted on the other k-1 folds;
    the test scores still come from one calibrator fitted on the whole calibration set.
    """
    if name == "raw":                       # nothing is fitted, nothing can leak
        return build(name, is_logit).predict(S)
    folds = np.random.default_rng(seed).permutation(len(S)) % k
    P = np.empty(S.shape, dtype=float)
    for f in range(k):
        tr, te = folds != f, folds == f
        if name == "id_platt":
            c = IdentityAwarePlatt().fit(S[tr], Y[tr], mask[tr], ident[tr])
            P[te] = c.predict(S[te], ident[te])
        else:
            P[te] = build(name, is_logit).fit(S[tr], Y[tr], mask[tr]).predict(S[te])
    return P
