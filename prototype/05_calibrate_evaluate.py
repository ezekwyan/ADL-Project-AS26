"""Step 5: recalibrate on the cal set, evaluate on the test set, overall and per identity bin.

Writes to results/:
  metrics.csv      split, model, calibrator, bin, metric, value (+ CI columns if --boot)
  conformal.csv    split, model, calibrator, mode (global|per_bin), bin, lambda, fnr, set size
  reliability.csv  pooled reliability curves (split, model, calibrator, mean_pred, frac_pos, n)
Calibrators: raw, temperature, platt, isotonic, id_platt (identity-aware, logreg only);
identity split also gets *_iid variants fitted on the random-like cal_iid set (H4 transfer).
Usage: python scripts/05_calibrate_evaluate.py [--boot]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics as M  # noqa: E402
from src.calibration import Identity, IdentityAwarePlatt, Isotonic, Platt, Temperature  # noqa: E402
from src.common import load_config  # noqa: E402

SPLITS = ["random", "identity", "time"]
MODELS = ["freq", "diamond", "logreg"]
BIN_ORDER = [">50%", "30-50%", "<30%", "no_hit"]
MIN_POS_BIN = 10  # per-bin ECE uses a lower positive threshold than overall (bins are small)


def calibrated_predictions(z, model, ident):
    """Yield (calibrator name, P_cal, P_test) for every calibrator that applies."""
    is_logit = model != "diamond"
    S_cal, S_test, Y_cal = z["S_cal"], z["S_test"], z["Y_cal"]
    cals = {"raw": Identity(is_logit), "platt": Platt(), "isotonic": Isotonic()}
    if is_logit and model != "freq":
        cals["temperature"] = Temperature()
    for name, c in cals.items():
        c.fit(S_cal, Y_cal)
        yield name, c.predict(S_cal), c.predict(S_test)
        if "S_cal_iid" in z and name != "raw":
            # H4: same model, calibrator fitted on random-like cal_iid, applied to cluster-disjoint test
            c2 = type(c)().fit(z["S_cal_iid"], z["Y_cal_iid"])
            yield f"{name}_iid", c2.predict(S_cal), c2.predict(S_test)
    if model == "logreg":
        c = IdentityAwarePlatt().fit(S_cal, Y_cal, ident["cal"])
        yield "id_platt", c.predict(S_cal, ident["cal"]), c.predict(S_test, ident["test"])


def evaluate(P, Y, bins, cfg, boot):
    ev = cfg["eval"]
    rows = []
    f, _ = M.fmax(P, Y)
    rows += [("all", "fmax", f, np.nan, np.nan), ("all", "aupr", M.macro_aupr(P, Y, min_pos=10), np.nan, np.nan)]
    cal_fn = lambda P, Y, k: M.per_term_calibration(P, Y, ev["min_test_positives"], ev["n_bins"])[k]  # noqa: E731
    for k in ("ece", "brier"):
        if boot:
            est, lo, hi = M.bootstrap(lambda P, Y: cal_fn(P, Y, k), P, Y, n=ev["n_bootstrap"])
        else:
            est, lo, hi = cal_fn(P, Y, k), np.nan, np.nan
        rows.append(("all", k, est, lo, hi))
    rows.append(("all", "n_terms_eval", cal_fn(P, Y, "n_terms"), np.nan, np.nan))
    rows.append(("all", "n_proteins", len(P), np.nan, np.nan))
    for b in BIN_ORDER:
        m = bins == b
        if m.sum() < 20:
            continue
        r = M.per_term_calibration(P[m], Y[m], MIN_POS_BIN, ev["n_bins"])
        rows += [(b, "ece", r["ece"], np.nan, np.nan), (b, "n_terms_eval", r["n_terms"], np.nan, np.nan),
                 (b, "brier_pooled", float(np.mean((P[m] - Y[m]) ** 2)), np.nan, np.nan),
                 (b, "fmax", M.fmax(P[m], Y[m])[0], np.nan, np.nan), (b, "n_proteins", int(m.sum()), np.nan, np.nan)]
    return rows


def conformal(P_cal, Y_cal, P_test, Y_test, bins_cal, bins_test, alpha):
    rows = []
    lam = M.crc_threshold(P_cal, Y_cal, alpha)
    for b in ["all"] + BIN_ORDER:
        m = np.ones(len(P_test), bool) if b == "all" else bins_test == b
        if m.sum() < 20:
            continue
        r = M.conformal_report(P_test[m], Y_test[m], lam)
        rows.append(("global", b, r["lambda"], r["fnr"], r["mean_set_size"], int(m.sum())))
        if b != "all":
            mc = bins_cal == b
            if mc.sum() >= 20:  # bin-conditional calibration (Mondrian-style)
                lam_b = M.crc_threshold(P_cal[mc], Y_cal[mc], alpha)
                r = M.conformal_report(P_test[m], Y_test[m], lam_b)
                rows.append(("per_bin", b, r["lambda"], r["fnr"], r["mean_set_size"], int(m.sum())))
    return rows


def main():
    boot = "--boot" in sys.argv
    cfg = load_config()
    res = cfg["paths"]["results"]
    nearest = pd.read_csv(cfg["paths"]["processed"] / "nearest.tsv", sep="\t")
    met, conf, rel = [], [], []
    for split in SPLITS:
        nb = nearest[nearest.split == split].set_index("accession")
        for model in MODELS:
            f = res / "predictions" / f"{split}__{model}.npz"
            if not f.exists():
                continue
            z = dict(np.load(f, allow_pickle=True))
            ident = {p: nb.identity.reindex(z[f"acc_{p}"]).to_numpy() for p in ("cal", "test")}
            bins = {p: nb["bin"].reindex(z[f"acc_{p}"]).to_numpy() for p in ("cal", "test")}
            for cname, P_cal, P_test in calibrated_predictions(z, model, ident):
                print(f"{split:8s} {model:8s} {cname}")
                for b, metric, v, lo, hi in evaluate(P_test, z["Y_test"], bins["test"], cfg, boot):
                    met.append((split, model, cname, b, metric, v, lo, hi))
                for row in conformal(P_cal, z["Y_cal"], P_test, z["Y_test"], bins["cal"], bins["test"],
                                     cfg["eval"]["conformal_alpha"]):
                    conf.append((split, model, cname, *row))
                for mp, fp, n in M.reliability_pooled(P_test, z["Y_test"], cfg["eval"]["min_pred_pooled"]):
                    rel.append((split, model, cname, mp, fp, n))
    pd.DataFrame(met, columns=["split", "model", "calibrator", "bin", "metric", "value", "ci_low", "ci_high"]
                 ).to_csv(res / "metrics.csv", index=False)
    pd.DataFrame(conf, columns=["split", "model", "calibrator", "mode", "bin", "lambda", "fnr", "mean_set_size",
                                "n_proteins"]).to_csv(res / "conformal.csv", index=False)
    pd.DataFrame(rel, columns=["split", "model", "calibrator", "mean_pred", "frac_pos", "n"]
                 ).to_csv(res / "reliability.csv", index=False)
    print(f"wrote {res / 'metrics.csv'}")


if __name__ == "__main__":
    main()
