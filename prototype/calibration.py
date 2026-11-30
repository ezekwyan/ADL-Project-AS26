"""Post-hoc recalibration fitted on a calibration set: temperature, Platt, isotonic.

All calibrators take score matrices S (n x terms) and labels Y and return a fitted object
with .predict(S) -> probabilities.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


class Identity:
    def __init__(self, is_logit=True):
        self.is_logit = is_logit

    def fit(self, S, Y):
        return self

    def predict(self, S):
        return _sigmoid(S) if self.is_logit else np.clip(S, 0, 1)


class Temperature:
    """One global temperature for all terms (Guo et al. 2017), NLL on the cal set."""

    def fit(self, S, Y):
        s, y = S.ravel(), Y.ravel()

        def nll(log_t):
            p = _sigmoid(s / np.exp(log_t)).clip(1e-7, 1 - 1e-7)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        self.T = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
        return self

    def predict(self, S):
        return _sigmoid(S / self.T)


class Platt:
    """Per-term Platt scaling; terms with < min_pos cal positives fall back to a pooled fit."""

    def __init__(self, min_pos=5):
        self.min_pos = min_pos

    def fit(self, S, Y):
        g = LogisticRegression(C=1e4).fit(S.reshape(-1, 1), Y.ravel())
        self.ab = np.tile([g.coef_[0, 0], g.intercept_[0]], (S.shape[1], 1))
        for j in range(S.shape[1]):
            if Y[:, j].sum() >= self.min_pos and Y[:, j].sum() < len(Y):
                m = LogisticRegression(C=1e4).fit(S[:, [j]], Y[:, j])
                self.ab[j] = [m.coef_[0, 0], m.intercept_[0]]
        return self

    def predict(self, S):
        return _sigmoid(S * self.ab[:, 0] + self.ab[:, 1])


class Isotonic:
    """Per-term isotonic regression; pooled fallback for rare terms."""

    def __init__(self, min_pos=5):
        self.min_pos = min_pos

    def fit(self, S, Y):
        self.pooled = IsotonicRegression(out_of_bounds="clip").fit(S.ravel(), Y.ravel())
        self.models = [IsotonicRegression(out_of_bounds="clip").fit(S[:, j], Y[:, j])
                       if Y[:, j].sum() >= self.min_pos else None for j in range(S.shape[1])]
        return self

    def predict(self, S):
        return np.stack([(m or self.pooled).predict(S[:, j]) for j, m in enumerate(self.models)], 1)


class IdentityAwarePlatt:
    """H4 fix: per-term Platt plus a shared correction that depends on the identity of the
    closest training protein:  logit p = a_j s + b_j + c1*id + c2*id*s + c3*no_hit.
    Fitted in two steps (per-term Platt, then shared correction on its output logit)."""

    def fit(self, S, Y, ident):
        self.platt = Platt().fit(S, Y)
        z = np.log(self.platt.predict(S).clip(1e-7, 1 - 1e-7) / (1 - self.platt.predict(S).clip(1e-7, 1 - 1e-7)))
        self.corr = LogisticRegression(C=1e4).fit(self._feats(z, ident), Y.ravel())
        return self

    @staticmethod
    def _feats(z, ident):
        no_hit = np.isnan(ident).astype(float)
        idv = np.nan_to_num(ident, nan=0.0)
        idm = np.repeat(idv[:, None], z.shape[1], 1).ravel()
        nh = np.repeat(no_hit[:, None], z.shape[1], 1).ravel()
        zz = z.ravel()
        return np.stack([zz, idm, idm * zz, nh, nh * zz], 1)

    def predict(self, S, ident):
        p = self.platt.predict(S).clip(1e-7, 1 - 1e-7)
        z = np.log(p / (1 - p))
        return self.corr.predict_proba(self._feats(z, ident))[:, 1].reshape(S.shape)
