"""Tests for src/calibration.py: a calibrator must fix a known distortion and respect the mask."""
import numpy as np
import pytest

from src import metrics as M
from src.calibration import IdentityAwarePlatt, Identity, Isotonic, Platt, Temperature, build

RNG = np.random.default_rng(0)


def miscalibrated(n=3000, k=20, T=2.5):
    """Scores whose true probability is sigmoid(z) but which are reported as sigmoid(z*T)."""
    z = RNG.normal(0, 2, (n, k))
    Y = (RNG.random((n, k)) < 1 / (1 + np.exp(-z))).astype(np.int8)
    return z * T, Y, np.ones((n, k), np.int8)


def ece_of(P, Y, mask):
    return M.per_term_calibration(P, Y, mask, min_pos=10, n_bins=10)["ece"]


def test_temperature_recovers_a_known_distortion():
    S, Y, m = miscalibrated(T=2.5)
    c = Temperature().fit(S[:1500], Y[:1500], m[:1500])
    assert c.T == pytest.approx(2.5, rel=0.15)
    before = ece_of(Identity().predict(S[1500:]), Y[1500:], m[1500:])
    after = ece_of(c.predict(S[1500:]), Y[1500:], m[1500:])
    assert after < before / 2


@pytest.mark.parametrize("cls", [Temperature, Platt, Isotonic])
def test_every_calibrator_improves_calibration(cls):
    S, Y, m = miscalibrated()
    c = cls().fit(S[:1500], Y[:1500], m[:1500])
    assert ece_of(c.predict(S[1500:]), Y[1500:], m[1500:]) < \
           ece_of(Identity().predict(S[1500:]), Y[1500:], m[1500:])


def test_calibrators_output_valid_probabilities():
    S, Y, m = miscalibrated()
    for cls in (Temperature, Platt, Isotonic):
        P = cls().fit(S, Y, m).predict(S)
        assert P.shape == S.shape and P.min() >= 0 and P.max() <= 1


def test_mask_changes_the_fit():
    """Fitting on masked data must equal fitting on the visible rows alone."""
    S, Y, _ = miscalibrated(n=2000)
    mask = np.ones_like(Y)
    mask[:1000] = 0
    masked = Temperature().fit(S, Y, mask).T
    direct = Temperature().fit(S[1000:], Y[1000:], np.ones_like(Y[1000:])).T
    assert masked == pytest.approx(direct, rel=1e-6)


def test_platt_falls_back_to_pooled_for_rare_terms():
    S, Y, m = miscalibrated(n=500, k=4)
    Y[:, 3] = 0          # no positives at all -> pooled fit
    Y[:2, 2] = 1
    Y[2:, 2] = 0         # 2 positives -> below min_pos -> pooled fit
    c = Platt(min_pos=5).fit(S, Y, m)
    assert c.n_per_term == 2
    assert np.allclose(c.ab[2], c.ab[3])      # both rare terms share the pooled parameters


def test_diamond_style_scores_are_not_treated_as_logits():
    S = np.array([[0.0, 0.5, 1.0]])
    assert np.allclose(Identity(is_logit=False).predict(S), S)   # already a [0, 1] score
    assert not np.allclose(Identity(is_logit=True).predict(S), S)


def test_identity_aware_platt_uses_the_distance():
    """Two groups with the same score but different reliability: plain Platt cannot separate
    them, the identity-aware version can."""
    n, k = 4000, 10
    z = RNG.normal(0, 2, (n, k))
    ident = np.where(np.arange(n) < n // 2, 0.8, np.nan)       # half have a close homolog
    shift = np.where(np.isnan(ident), -1.5, 0.0)[:, None]      # no-hit proteins are over-rated
    Y = (RNG.random((n, k)) < 1 / (1 + np.exp(-(z + shift)))).astype(np.int8)
    m = np.ones((n, k), np.int8)
    tr, te = slice(0, 2000), slice(2000, None)
    plain = Platt().fit(z[tr], Y[tr], m[tr]).predict(z[te])
    aware = IdentityAwarePlatt().fit(z[tr], Y[tr], m[tr], ident[tr]).predict(z[te], ident[te])
    nh = np.isnan(ident[te])
    assert ece_of(aware[nh], Y[te][nh], m[te][nh]) < ece_of(plain[nh], Y[te][nh], m[te][nh])


def test_cross_fit_never_sees_the_labels_it_predicts():
    """Changing the labels of one protein must not change that protein's own score."""
    from src.calibration import cross_fit
    rng = np.random.default_rng(0)
    S = rng.normal(size=(200, 6))
    Y = (rng.random((200, 6)) < 1 / (1 + np.exp(-S))).astype(int)
    mask = np.ones_like(Y)
    for name in ("platt", "isotonic"):
        P1 = cross_fit(name, S, Y, mask, seed=3)
        Y2 = Y.copy()
        Y2[7] = 1 - Y2[7]                   # flip every label of protein 7
        P2 = cross_fit(name, S, Y2, mask, seed=3)
        assert np.allclose(P1[7], P2[7]), name
        assert not np.allclose(P1, P2), name  # ...while other folds do see the change


def test_cross_fit_is_the_plain_prediction_for_raw():
    from src.calibration import cross_fit
    S = np.array([[0.0, 2.0], [-1.0, 1.0]])
    assert np.allclose(cross_fit("raw", S, None, None), build("raw").predict(S))


def test_cross_fit_removes_the_isotonic_zero_region_artefact():
    """In-sample, isotonic puts no calibration positive at exactly 0; out of fold it does,
    just as it will on test. That difference is what broke the conformal threshold."""
    from src.calibration import cross_fit
    rng = np.random.default_rng(1)
    S = rng.normal(size=(600, 4))
    Y = (rng.random((600, 4)) < 1 / (1 + np.exp(-2 * S - 2))).astype(int)
    mask = np.ones_like(Y)
    pos = Y > 0
    in_sample = build("isotonic").fit(S, Y, mask).predict(S)
    oof = cross_fit("isotonic", S, Y, mask)
    assert (in_sample[pos] == 0).mean() == 0
    assert (oof[pos] == 0).mean() > 0
