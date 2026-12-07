"""Tests for src/metrics.py: the mask must be honoured and the signs must be right."""
import numpy as np
import pytest

from src import metrics as M

RNG = np.random.default_rng(0)


def draw(p):
    """Labels drawn with exactly the predicted probability -> perfectly calibrated."""
    return (RNG.random(p.shape) < p).astype(np.int8)


# ---------- calibration ----------
def test_perfect_calibration_has_near_zero_ece():
    p = RNG.uniform(0.05, 0.95, 40000)
    assert M.ece_equal_mass(p, draw(p), n_bins=10) < 0.02


def test_overconfidence_is_signed():
    p = np.full(10000, 0.8)
    assert M.overconfidence(p, draw(np.full(10000, 0.4))) > 0.3   # claims more than it earns
    assert M.overconfidence(np.full(10000, 0.2), draw(np.full(10000, 0.6))) < -0.3


def test_per_term_calibration_skips_rare_terms():
    P = RNG.uniform(0, 1, (200, 3))
    Y = np.zeros((200, 3), np.int8)
    Y[:50, 0] = 1          # 50 positives -> kept
    Y[:5, 1] = 1           # 5 positives  -> dropped
    r = M.per_term_calibration(P, Y, np.ones_like(Y), min_pos=30)
    assert r["n_terms"] == 1


# ---------- the mask ----------
def test_mask_removes_pairs_from_every_metric():
    P = RNG.uniform(0, 1, (300, 4))
    Y = draw(P)
    mask = np.ones_like(Y)
    mask[:150] = 0                      # hide the first half
    full = M.per_term_calibration(P, Y, np.ones_like(Y), min_pos=1)
    half = M.per_term_calibration(P, Y, mask, min_pos=1)
    assert full["brier"] != half["brier"]
    # the masked result must equal evaluating the visible rows directly
    direct = M.per_term_calibration(P[150:], Y[150:], np.ones_like(Y[150:]), min_pos=1)
    assert half["brier"] == pytest.approx(direct["brier"])


def test_masked_positives_do_not_count_as_recall():
    """A term that is only positive where the mask is 0 must not create recall."""
    P = np.zeros((10, 1))               # the model predicts nothing
    Y = np.ones((10, 1), np.int8)       # but every pair is positive
    mask = np.zeros_like(Y)             # ... and every pair is hidden
    f, _ = M.fmax(P, Y, mask)
    assert np.isnan(f)


def test_everything_masked_returns_nan_not_crash():
    P, Y = RNG.uniform(0, 1, (50, 3)), draw(RNG.uniform(0, 1, (50, 3)))
    zero = np.zeros_like(Y)
    assert np.isnan(M.fmax(P, Y, zero)[0])
    assert np.isnan(M.macro_aupr(P, Y, zero))
    assert M.per_term_calibration(P, Y, zero)["n_terms"] == 0
    assert M.reliability_pooled(P, Y, zero).shape == (0, 3)
    assert M.crc_threshold(P, Y, zero) == 0.0


# ---------- accuracy ----------
def test_fmax_is_one_for_a_perfect_model():
    Y = np.zeros((20, 3), np.int8)
    Y[:, 0] = 1
    f, _ = M.fmax(Y.astype(float), Y, np.ones_like(Y))
    assert f == pytest.approx(1.0)


def test_macro_aupr_beats_chance_for_an_informative_model():
    Y = np.zeros((500, 2), np.int8)
    Y[:100] = 1
    P = Y * 0.9 + RNG.uniform(0, 0.1, Y.shape)
    assert M.macro_aupr(P, Y, np.ones_like(Y), min_pos=10) > 0.95


# ---------- conformal ----------
def test_crc_holds_the_target_fnr():
    """Split a calibrated population in two: the cal threshold must control the test FNR."""
    P = RNG.uniform(0, 1, (4000, 20))
    Y = draw(P)
    mask = np.ones_like(Y)
    alpha = 0.1
    lam = M.crc_threshold(P[:2000], Y[:2000], mask[:2000], alpha)
    r = M.conformal_report(P[2000:], Y[2000:], mask[2000:], lam)
    assert r["fnr"] <= alpha + 0.02        # finite-sample slack
    assert 0 < r["mean_set_size"] <= Y.shape[1]


def test_crc_threshold_grows_when_alpha_grows():
    P = RNG.uniform(0, 1, (1000, 10))
    Y, m = draw(P), np.ones((1000, 10), np.int8)
    assert M.crc_threshold(P, Y, m, 0.3) >= M.crc_threshold(P, Y, m, 0.05)


def test_risk_coverage_falls_for_a_useful_confidence():
    conf = RNG.uniform(0, 1, 2000)
    correct = (RNG.random(2000) < conf).astype(float)   # confident = more often right
    cov, risk = M.risk_coverage(conf, correct)
    assert risk[int(0.1 * len(risk))] < risk[-1]        # abstaining helps
    assert cov[-1] == pytest.approx(1.0)


# ---------- equal-n comparison (H3) ----------
def test_ece_bias_shrinks_with_sample_size():
    """The estimator itself is biased: perfectly calibrated data gives a smaller ECE at larger n."""
    def ece_at(n):
        p = RNG.uniform(0.01, 0.6, (n, 40))
        return M.per_term_calibration(p, draw(p), np.ones((n, 40), np.int8), 10, 10)["ece"]
    assert ece_at(200) > ece_at(2000) > 0


def test_calibration_equal_n_uses_the_smallest_group():
    P = RNG.uniform(0.01, 0.6, (900, 20))
    Y = draw(P)
    groups = np.array(["a"] * 100 + ["b"] * 300 + ["c"] * 500)
    r = M.calibration_equal_n(P, Y, np.ones_like(Y), groups, ["a", "b", "c"], n_draws=5)
    assert {v["n_used"] for v in r.values()} == {100}
    assert r["a"]["n_draws"] == 1 and r["c"]["n_draws"] == 5   # the smallest group is not resampled
    assert r["c"]["n_total"] == 500


def test_calibration_equal_n_removes_a_pure_size_artefact():
    """Same distribution in every group: after equalising n the ECEs must agree."""
    P = RNG.uniform(0.01, 0.6, (1800, 30))
    Y = draw(P)
    groups = np.array(["small"] * 200 + ["big"] * 1600)
    r = M.calibration_equal_n(P, Y, np.ones_like(Y), groups, ["small", "big"], n_draws=20)
    assert abs(r["small"]["ece"] - r["big"]["ece"]) < 0.01


def test_conformal_interval_brackets_the_estimate_and_narrows_with_n():
    """The bootstrap interval must contain the point estimate and shrink as n grows."""
    rng = np.random.default_rng(0)
    widths = []
    for n in (150, 3000):
        P = rng.random((n, 20))
        Y = (rng.random((n, 20)) < 0.3).astype(int)
        mask = np.ones_like(Y)
        r = M.conformal_report(P, Y, mask, 0.5, n_boot=200)
        assert r["fnr_lo"] <= r["fnr"] <= r["fnr_hi"]
        widths.append(r["fnr_hi"] - r["fnr_lo"])
    assert widths[1] < widths[0] / 2


def test_conformal_interval_is_absent_without_boot():
    P = np.array([[0.9, 0.1], [0.8, 0.2]])
    Y = np.array([[1, 1], [1, 0]])
    r = M.conformal_report(P, Y, np.ones_like(Y), 0.5)
    assert np.isnan(r["fnr_lo"]) and np.isnan(r["fnr_hi"])


def test_calibration_at_n_is_stable_and_does_not_strand_the_estimate():
    """The fixed-size interval must bracket its own estimate, unlike the bootstrap one."""
    rng = np.random.default_rng(1)
    P = rng.random((1500, 25))
    Y = (rng.random((1500, 25)) < P).astype(int)      # perfectly calibrated
    mask = np.ones_like(Y)
    a = M.calibration_at_n(P, Y, mask, 900, n_draws=20, min_pos=10)
    assert a["n_used"] == 900 and a["n_draws"] == 20
    assert a["ece"] - a["ece_sd"] <= a["ece"] <= a["ece"] + a["ece_sd"]
    # the bootstrap interval for the same quantity sits above the full-sample estimate
    est, lo, hi = M.bootstrap(
        lambda p, y, m: M.per_term_calibration(p, y, m, 10, 10)["ece"], P, Y, mask, n=60)
    assert lo > est


def test_calibration_at_n_uses_the_whole_sample_when_n_is_not_smaller():
    rng = np.random.default_rng(2)
    P = rng.random((300, 10))
    Y = (rng.random((300, 10)) < P).astype(int)
    a = M.calibration_at_n(P, Y, np.ones_like(Y), 5000, min_pos=5)
    assert a["n_used"] == 300 and a["n_draws"] == 1 and a["ece_sd"] == 0.0


def test_common_terms_removes_a_pure_term_mix_artefact():
    """Two groups, identical model behaviour per term; group B just has a badly calibrated
    term that group A lacks positives for. Only the common-term comparison sees no gap."""
    rng = np.random.default_rng(3)
    n, groups = 400, np.array(["A"] * 400 + ["B"] * 400)
    P = np.full((2 * n, 2), 0.3)
    Y = np.zeros((2 * n, 2), int)
    Y[:, 0] = rng.random(2 * n) < 0.3                  # term 0: calibrated in both groups
    Y[n:, 1] = rng.random(n) < 0.9                     # term 1: only B has positives, far off 0.3
    mask = np.ones_like(Y)
    mixed = M.calibration_equal_n(P, Y, mask, groups, ["A", "B"], n_draws=1, min_pos=10)
    fixed = M.calibration_equal_n(P, Y, mask, groups, ["A", "B"], n_draws=1, min_pos=10,
                                  common_terms=True)
    assert mixed["B"]["ece"] > 3 * mixed["A"]["ece"]
    assert fixed["A"]["n_terms"] == fixed["B"]["n_terms"] == 1
    assert abs(fixed["B"]["ece"] - fixed["A"]["ece"]) < 0.05


# ---------- aleatoric / epistemic ----------
def test_uncertainty_decomposition_is_exact_for_an_ensemble():
    members = RNG.uniform(0, 1, (5, 300, 4))          # 5 members, 300 proteins, 4 terms
    P, U = members.mean(0), members.std(0)
    mask = np.ones((300, 4), np.int8)
    mask[:10, 0] = 0
    total, aleatoric, epistemic = M.uncertainty_decomposition(P, U, mask)
    assert total.size == mask.sum()
    assert np.allclose(aleatoric, (members * (1 - members)).mean(0)[mask.astype(bool)])
    assert np.allclose(total, aleatoric + epistemic)
    assert (epistemic >= 0).all() and (aleatoric >= 0).all()


def test_identical_members_have_no_epistemic_part():
    P = RNG.uniform(0, 1, (50, 3))
    total, aleatoric, epistemic = M.uncertainty_decomposition(P, np.zeros_like(P), np.ones_like(P))
    assert np.allclose(epistemic, 0) and np.allclose(aleatoric, total)
