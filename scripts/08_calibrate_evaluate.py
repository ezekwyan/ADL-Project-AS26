"""Step 8 (Person 3): recalibrate on the cal set, evaluate on the test set.

Reads results/predictions/<split>__<aspect>__<model>.npz (format in MODELS.md) and writes
four long-format tables to results/ that the figures and the report are built from:

  metrics.csv       split, aspect, model, calibrator, bin, metric, value, ci_low, ci_high
  conformal.csv     ... mode (global|per_bin), bin, lambda, fnr, fnr_lo, fnr_hi, mean_set_size, degenerate
  reliability.csv   ... mean_pred, frac_pos, n          (pooled reliability curves)
  riskcoverage.csv  ... signal (prob|identity|ensemble), coverage, risk

Calibrators: raw, temperature, platt, isotonic, id_platt (identity-aware). On the identity
splits every calibrator is additionally fitted on cal_iid, the train-like calibration set, and
reported as <name>_iid: that pair is the H4 experiment.

Identity bins are compared with equal sample sizes (metric `ece_eqn`), because the equal-mass
ECE is biased upwards at small n and the bins differ in size by a factor of three.

Usage
  python scripts/08_calibrate_evaluate.py                       # all splits, aspect F
  python scripts/08_calibrate_evaluate.py --splits identity_s1 --models logreg
  python scripts/08_calibrate_evaluate.py --aspect P --boot
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics as M  # noqa: E402
from src.calibration import IdentityAwarePlatt, build, cross_fit  # noqa: E402
from src.common import load_config  # noqa: E402

ALL_SPLITS = ["random_s1", "random_s2", "random_s3",
              "identity_s1", "identity_s2", "identity_s3", "time_{aspect}"]
ALL_MODELS = ["freq", "diamond", "logreg", "mlp", "ens5"]
BIN_ORDER = [">50%", "30-50%", "<30%", "no_hit"]
CALIBRATORS = ["raw", "temperature", "platt", "isotonic", "id_platt"]
COVERAGE_GRID = np.linspace(0.05, 1.0, 40)


def calibrated(z, model, measure):
    """Yield (name, P_cal, P_test) for every calibrator that applies to this model.

    P_cal only feeds the conformal threshold, and it is out-of-fold (see cross_fit): a
    calibrator applied to its own fitting data is in-sample there, which breaks the
    exchangeability between calibration and test scores that the guarantee rests on.
    The *_iid calibrators are fitted on cal_iid, so cal is already out of sample for them.
    """
    is_logit = model != "diamond"
    S, Y, Msk = z["S_cal"], z["Y_cal"], z["mask_cal"]
    ident = {p: z[f"identity{'_cov' if measure == 'bin_cov' else ''}_{p}"] for p in ("cal", "test")}
    has_iid = "S_cal_iid" in z.files

    for name in CALIBRATORS:
        if name == "id_platt":
            if model == "freq":            # one constant score per term: nothing to correct
                continue
            c = IdentityAwarePlatt().fit(S, Y, Msk, ident["cal"])
            yield (name, cross_fit(name, S, Y, Msk, ident["cal"]),
                   c.predict(z["S_test"], ident["test"]))
            continue
        if name == "temperature" and not is_logit:
            continue                       # a sequence identity has no temperature
        c = build(name, is_logit).fit(S, Y, Msk)
        yield name, cross_fit(name, S, Y, Msk, is_logit=is_logit), c.predict(z["S_test"])
        if has_iid and name != "raw":
            # H4: the same calibrator fitted on the train-like cal_iid, applied to the shifted test
            c2 = build(name, is_logit).fit(z["S_cal_iid"], z["Y_cal_iid"], z["mask_cal_iid"])
            yield f"{name}_iid", c2.predict(S), c2.predict(z["S_test"])


def evaluate(P, Y, mask, bins, ev, boot, n_eq=None, common=None):
    """Overall metrics plus per-bin metrics, as (bin, metric, value, lo, hi, n) rows.

    n_eq is the common subsample size for the cross-split ECE (metric `ece_atn`): the splits
    have test sets of different size, and the equal-mass ECE is biased upwards at small n, so
    the raw numbers are not comparable between them. Its interval is +-1 SD over draws.

    `common` are the GO terms with enough test positives in *every* split. `ece_atn` averages
    over whichever terms pass the threshold in its own split - 125 in random_s1, 45 in time_F -
    so it compares different term populations as well as different shifts. `ece_common` holds
    the terms fixed and is the controlled version of the H2 comparison.
    """
    rows = []
    f, thr = M.fmax(P, Y, mask)
    cal = M.per_term_calibration(P, Y, mask, ev["min_test_positives"], ev["n_bins"])
    rows += [("all", "fmax", f, np.nan, np.nan, len(P)),
             ("all", "fmax_threshold", thr, np.nan, np.nan, len(P)),
             ("all", "aupr", M.macro_aupr(P, Y, mask, 10), np.nan, np.nan, len(P)),
             ("all", "n_terms_eval", cal["n_terms"], np.nan, np.nan, len(P))]
    # The ECE gets no bootstrap interval: resampling with replacement inflates its own
    # small-n bias, so the estimate ends up below its percentile interval. It is compared
    # at a fixed subsample size instead (ece_atn). Brier and overconf are unbiased here.
    for k in ("ece", "brier", "overconf"):
        if boot and k != "ece":
            est, lo, hi = M.bootstrap(
                lambda p, y, m, k=k: M.per_term_calibration(
                    p, y, m, ev["min_test_positives"], ev["n_bins"])[k],
                P, Y, mask, n=ev["n_bootstrap"])
        else:
            est, lo, hi = cal[k], np.nan, np.nan
        rows.append(("all", k, est, lo, hi, len(P)))
    if n_eq:
        a = M.calibration_at_n(P, Y, mask, n_eq, ev["n_eq_draws"],
                               ev["min_test_positives"], ev["n_bins"])
        rows += [("all", "ece_atn", a["ece"], a["ece"] - a["ece_sd"],
                  a["ece"] + a["ece_sd"], a["n_used"]),
                 ("all", "overconf_atn", a["overconf"], a["overconf"] - a["overconf_sd"],
                  a["overconf"] + a["overconf_sd"], a["n_used"])]
    if n_eq and common is not None and len(common):
        a = M.calibration_at_n(P[:, common], Y[:, common], mask[:, common], n_eq,
                               ev["n_eq_draws"], 1, ev["n_bins"])
        rows += [("all", "ece_common", a["ece"], a["ece"] - a["ece_sd"],
                  a["ece"] + a["ece_sd"], a["n_used"]),
                 ("all", "overconf_common", a["overconf"], a["overconf"] - a["overconf_sd"],
                  a["overconf"] + a["overconf_sd"], a["n_used"])]

    # H3: raw per-bin numbers, plus the equal-n comparison that removes the size artefact
    for b in BIN_ORDER:
        m = bins == b
        if m.sum() < ev["min_bin_proteins"]:
            continue
        r = M.per_term_calibration(P[m], Y[m], mask[m], ev["min_bin_positives"], ev["n_bins"])
        rows += [(b, "ece", r["ece"], np.nan, np.nan, int(m.sum())),
                 (b, "overconf", r["overconf"], np.nan, np.nan, int(m.sum())),
                 (b, "brier_pooled", M.brier_pooled(P[m], Y[m], mask[m]), np.nan, np.nan, int(m.sum())),
                 (b, "fmax", M.fmax(P[m], Y[m], mask[m])[0], np.nan, np.nan, int(m.sum())),
                 (b, "n_terms_eval", r["n_terms"], np.nan, np.nan, int(m.sum()))]
    eq = M.calibration_equal_n(P, Y, mask, bins, BIN_ORDER,
                               min_pos=ev["min_bin_positives"], n_bins=ev["n_bins"])
    for b, v in eq.items():
        rows += [(b, "ece_eqn", v["ece"], v["ece"] - v["ece_sd"], v["ece"] + v["ece_sd"], v["n_used"]),
                 (b, "overconf_eqn", v["overconf"], np.nan, np.nan, v["n_used"])]
    # the controlled version: same size *and* the same terms in every bin
    eq = M.calibration_equal_n(P, Y, mask, bins, BIN_ORDER, min_pos=ev["min_bin_positives"],
                               n_bins=ev["n_bins"], common_terms=True)
    for b, v in eq.items():
        rows += [(b, "ece_eqn_common", v["ece"], v["ece"] - v["ece_sd"], v["ece"] + v["ece_sd"],
                  v["n_used"]),
                 (b, "n_terms_common", v["n_terms"], np.nan, np.nan, v["n_used"])]
    return rows


def conformal(P_cal, Y_cal, m_cal, P_test, Y_test, m_test, bins_cal, bins_test, ev, boot=False):
    """Conformal risk control on the FNR: one global threshold, plus one per identity bin.

    With boot, every realised FNR carries a bootstrap interval over test proteins, so an
    apparent breach of the target can be told apart from the scatter of a small bin.
    """
    rows = []
    alpha = ev["conformal_alpha"]
    nb = ev["n_bootstrap"] if boot else 0
    lam = M.crc_threshold(P_cal, Y_cal, m_cal, alpha)

    def row(mode, b, sel, lm):
        r = M.conformal_report(P_test[sel], Y_test[sel], m_test[sel], lm, n_boot=nb)
        # lambda = 0: no positive threshold meets alpha on cal, so the set is every term and
        # the FNR is trivially 0. That says nothing about coverage; tables must skip it.
        return (mode, b, r["lambda"], r["fnr"], r["fnr_lo"], r["fnr_hi"],
                r["mean_set_size"], r["n_proteins"], bool(lm == 0))

    for b in ["all"] + BIN_ORDER:
        sel = np.ones(len(P_test), bool) if b == "all" else bins_test == b
        if sel.sum() < ev["min_bin_proteins"]:
            continue
        rows.append(row("global", b, sel, lam))
        if b != "all":
            c = bins_cal == b
            if c.sum() >= ev["min_bin_proteins"]:   # Mondrian: calibrate inside the bin
                lb = M.crc_threshold(P_cal[c], Y_cal[c], m_cal[c], alpha)
                rows.append(row("per_bin", b, sel, lb))
    return rows


def risk_coverage_rows(P, Y, mask, thr, identity, U):
    """Protein-level selective prediction: abstain on the least confident proteins.

    Correctness is the protein's F1 at the Fmax threshold; the signals compared are the
    model's own confidence, the identity to the closest training protein, and (for ens5)
    the disagreement between ensemble members.
    """
    Mb = mask.astype(bool)
    pred = (P >= thr) & Mb
    tp = (pred & (Y > 0)).sum(1)
    n_pred, n_true = pred.sum(1), (Mb & (Y > 0)).sum(1)
    keep = n_true > 0
    if keep.sum() < 20:
        return []
    f1 = np.where((n_pred + n_true) > 0, 2 * tp / np.maximum(n_pred + n_true, 1), 0.0)[keep]
    signals = {"prob": np.where(pred[keep].any(1), (P[keep] * pred[keep]).max(1), 0.0),
               "identity": np.nan_to_num(identity[keep], nan=-1.0)}
    if U is not None:
        signals["ensemble"] = -U[keep].mean(1)        # less disagreement = more confident
    rows = []
    for name, conf in signals.items():
        cov, risk = M.risk_coverage(conf, f1)
        idx = np.clip((COVERAGE_GRID * len(cov)).astype(int) - 1, 0, len(cov) - 1)
        rows += [(name, float(c), float(risk[i])) for c, i in zip(COVERAGE_GRID, idx)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F", choices=["F", "P"])
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--models", nargs="*", default=ALL_MODELS)
    ap.add_argument("--measure", default=None, choices=["bin", "bin_cov"],
                    help="identity measure for H3 (default: eval.identity_measure in config.yaml)")
    ap.add_argument("--boot", action="store_true", help="bootstrap confidence intervals (slow)")
    ap.add_argument("--suffix", default="", help="appended to the output file names")
    args = ap.parse_args()

    cfg = load_config()
    ev = cfg["eval"]
    measure = args.measure or ev["identity_measure"]
    res = cfg["paths"]["results"]
    splits = args.splits or [s.format(aspect=args.aspect) for s in ALL_SPLITS]
    met, conf, rel, rc = [], [], [], []

    # common n for ece_atn: half the smallest test set. At the full smallest size that split
    # would get a single draw and a spread of exactly zero; at half, the spread over draws is
    # the half-sample estimate of the estimator's own sampling error, for every split alike.
    # ...and the terms every split can evaluate, so H2 also compares like with like.
    # Always over all seven splits, even when --splits runs only some of them (one cluster job
    # per split): otherwise each job would pick its own n and its own terms.
    all_splits = [s.format(aspect=args.aspect) for s in ALL_SPLITS]
    sizes, common = [], None
    for f in (res / "predictions" / f"{s}__{args.aspect}__{m}.npz"
              for s in all_splits for m in args.models):
        if not f.exists():
            continue
        z = np.load(f)
        sizes.append(int(z["Y_test"].shape[0]))
        pos = ((z["Y_test"] > 0) & z["mask_test"].astype(bool)).sum(0)
        t = set(np.flatnonzero(pos >= ev["min_test_positives"]))
        common = t if common is None else common & t
    n_eq = min(sizes) // 2 if sizes else None
    common = np.array(sorted(common)) if common else None
    print(f"cross-split ECE compared at n = {n_eq}, "
          f"on {0 if common is None else len(common)} terms common to all splits")

    for split in splits:
        for model in args.models:
            f = res / "predictions" / f"{split}__{args.aspect}__{model}.npz"
            if not f.exists():
                print(f"  (missing: {f.name})")
                continue
            z = np.load(f)
            bins = {p: z[f"{measure}_{p}"] for p in ("cal", "test")}
            U = z["U_test"] if "U_test" in z.files else None
            for name, P_cal, P_test in calibrated(z, model, measure):
                key = f"{split:12s} {args.aspect} {model:8s} {name}"
                rows = evaluate(P_test, z["Y_test"], z["mask_test"], bins["test"], ev,
                                args.boot, n_eq, common)
                met += [(split, args.aspect, model, name, *r) for r in rows]
                conf += [(split, args.aspect, model, name, *r) for r in
                         conformal(P_cal, z["Y_cal"], z["mask_cal"],
                                   P_test, z["Y_test"], z["mask_test"],
                                   bins["cal"], bins["test"], ev, args.boot)]
                rel += [(split, args.aspect, model, name, *r) for r in
                        M.reliability_pooled(P_test, z["Y_test"], z["mask_test"],
                                             ev["min_pred_pooled"], ev["n_bins"])]
                thr = dict((m, v) for _, m, v, *_ in rows)["fmax_threshold"]
                rc += [(split, args.aspect, model, name, *r) for r in
                       risk_coverage_rows(P_test, z["Y_test"], z["mask_test"], thr,
                                          z[f"identity_{'cov_' if measure == 'bin_cov' else ''}test"], U)]
                ece = dict(((b, m), v) for b, m, v, *_ in rows).get(("all", "ece"))
                print(f"{key:40s} ECE {ece:.4f}")

    if not met:      # never overwrite earlier tables with empty ones
        sys.exit("nothing evaluated: no prediction file matched the splits and models given")
    ids = ["split", "aspect", "model", "calibrator"]
    sfx = args.suffix
    for name, rows, cols in [
            ("metrics", met, ["bin", "metric", "value", "ci_low", "ci_high", "n_proteins"]),
            ("conformal", conf, ["mode", "bin", "lambda", "fnr", "fnr_lo", "fnr_hi",
                                 "mean_set_size", "n_proteins", "degenerate"]),
            ("reliability", rel, ["mean_pred", "frac_pos", "n"]),
            ("riskcoverage", rc, ["signal", "coverage", "risk"])]:
        out = res / f"{name}_{args.aspect}{sfx}.csv"
        pd.DataFrame(rows, columns=ids + cols).to_csv(out, index=False)
        print(f"wrote {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
