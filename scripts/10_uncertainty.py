"""Step 10 (Person 3): does the ensemble know what it does not know?

Splits the predictive variance of `ens5` into an aleatoric part (each member is unsure) and an
epistemic part (the five members disagree), see `src.metrics.uncertainty_decomposition`, and
asks whether the epistemic part reacts to the two things that should raise it: a harder split
and a larger distance to the closest training protein.

Writes
  results/uncertainty_<aspect>.csv           split x identity measure x bin: the three parts
  results/uncertainty_protein_<aspect>.csv   per split: can the disagreement tell an unfamiliar
                                             protein (no_hit) from a familiar one (>50%)?
  results/figures/F8_epistemic.pdf

Usage
  python scripts/10_uncertainty.py      # needs results/predictions/*__F__ens5.npz and
                                        # results/metrics_F.csv (step 8)
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plotstyle as S  # noqa: E402
from src.common import load_config  # noqa: E402
from src.metrics import uncertainty_decomposition  # noqa: E402

MODEL = "ens5"           # the only kind of model with members, so the only one with an epistemic part
MEASURES = ["bin", "bin_cov"]


def parts(P, U, M, rows):
    """mean total / aleatoric / epistemic variance over the counted pairs of some proteins"""
    tot, ale, epi = uncertainty_decomposition(P[rows], U[rows], M[rows])
    return dict(n_proteins=int(rows.sum()), total=tot.mean(), aleatoric=ale.mean(),
                epistemic=epi.mean(), epistemic_share=epi.sum() / tot.sum())


def per_protein(P, U, M):
    """per protein: mean epistemic variance, and the largest probability it gives any term"""
    m = M.astype(bool)
    epi = np.where(m, U ** 2, np.nan)
    return np.nanmean(epi, 1), np.nanmax(np.where(m, P, np.nan), 1)


def analyse(pred_dir, aspect, model=MODEL):
    table, proteins = [], []
    for f in sorted(pred_dir.glob(f"*__{aspect}__{model}.npz")):
        split = f.name.split("__")[0]
        z = np.load(f)
        P, U, M = z["P_test"], z["U_test"], z["mask_test"]
        everyone = np.ones(len(P), bool)
        for meas in MEASURES:
            b = z[f"{meas}_test"]
            table.append(dict(split=split, measure=meas, bin="all", **parts(P, U, M, everyone)))
            for name in S.BIN_ORDER:
                table.append(dict(split=split, measure=meas, bin=name, **parts(P, U, M, b == name)))
        # can the disagreement single out the unfamiliar proteins?
        epi, maxp = per_protein(P, U, M)
        b = z["bin_test"]
        keep = (b == "no_hit") | (b == ">50%")
        unfamiliar = (b == "no_hit")[keep]
        ident = np.nan_to_num(z["identity_test"], nan=0.0)          # no hit = identity 0
        proteins.append(dict(
            split=split,
            spearman_epistemic_identity=spearmanr(epi, ident).correlation,
            auc_epistemic=roc_auc_score(unfamiliar, epi[keep]),      # 0.5 = cannot tell
            auc_low_maxprob=roc_auc_score(unfamiliar, -maxp[keep]),  # same, for 1 - max prob
            n_no_hit=int(unfamiliar.sum()), n_close=int((~unfamiliar).sum())))
    return pd.DataFrame(table), pd.DataFrame(proteins)


def f8(tab, met, out, model=MODEL, tag=""):
    tab = tab[tab.measure == "bin"].assign(family=lambda d: d.split.map(S.family))
    allp = tab[tab.bin == "all"]
    ece = met[(met.model == model) & (met.calibrator == "raw") & (met.bin == "all")
              & (met.metric == "ece_common")].assign(family=lambda d: d.split.map(S.family))
    x = np.arange(3)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4))
    # left: how much each quantity grows over the random split
    S.panel(a, "über die Testaufteilungen", ylabel="relativ zum Zufallssplit")
    ends = []
    for name, d, col, color in (("Kalibrierungsfehler", ece, "value", S.ACCENT),
                                ("Uneinigkeit der 5 Netze", allp, "epistemic", S.INK)):
        g = d.groupby("family")[col]
        base = g.mean()["random"]
        v = (g.mean()[S.FAMILIES] / base).values
        a.plot(x, v, color=color, lw=1.4, marker="o", mfc="white", mew=1.0, zorder=3)
        for i, fam in enumerate(S.FAMILIES):                       # the seeds, faint
            a.scatter(np.full(len(g.get_group(fam)), i), g.get_group(fam) / base,
                      s=6, color=color, alpha=.35, lw=0, zorder=2)
        ends.append((v[-1], name, color))
    a.axhline(1, color=S.SOFT, lw=0.6, ls=(0, (3, 3)), zorder=1)
    a.set_xticks(x)
    a.set_xticklabels([S.FAMILY_LABEL[f] for f in S.FAMILIES])
    a.set_xlim(-0.3, 2.3)
    lo = min(0.6, min(v for v, *_ in ends) - 0.15)
    a.set_ylim(lo, max(2.6, max(v for v, *_ in ends) + 0.25))
    S.labels_right(a, x[-1], ends, dx=0.12, gap=0.07)

    # right: the disagreement by distance to the closest training protein
    S.panel(b, "nach Identität zum Training", ylabel="Uneinigkeit (Varianz × 10⁴)")
    xb = np.arange(4)
    ends = []
    for fam in S.FAMILIES:
        v = (tab[(tab.family == fam) & (tab.bin != "all")]
             .groupby("bin")["epistemic"].mean().reindex(S.BIN_ORDER).values * 1e4)
        color = S.ACCENT if fam == "time" else S.INK
        b.plot(xb, v, color=color, lw=1.1, marker="o", mfc="white", mew=0.9)
        ends.append((v[-1], S.FAMILY_LABEL[fam], color))
    b.set_xticks(xb)
    b.set_xticklabels([S.BIN_LABEL[k] for k in S.BIN_ORDER], rotation=30, ha="right")
    b.set_xlim(-0.3, 3.3)
    lo, hi = b.get_ylim()
    b.set_ylim(0, hi * 1.15)
    S.labels_right(b, xb[-1], ends, dx=0.14, gap=0.07)

    fig.suptitle("F8 · Das Ensemble merkt die Verschiebung nicht",
                 x=0.013, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(w_pad=4)
    S.save(fig, out / f"F8_epistemic{tag}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F")
    ap.add_argument("--model", default=MODEL, help="an ensemble with a U_test key, e.g. ens5-esm2")
    args = ap.parse_args()
    tag = ("" if args.aspect == "F" else f"_{args.aspect}") + ("" if args.model == MODEL else "_" + args.model)
    name = f"{args.aspect}" + ("" if args.model == MODEL else "_" + args.model)
    cfg = load_config()
    res = cfg["paths"]["results"]
    tab, prot = analyse(res / "predictions", args.aspect, args.model)
    if tab.empty:
        sys.exit(f"no {args.model} predictions in {res / 'predictions'}")
    tab.to_csv(res / f"uncertainty_{name}.csv", index=False)
    prot.to_csv(res / f"uncertainty_protein_{name}.csv", index=False)
    print(f"  wrote {res / f'uncertainty_{name}.csv'}")
    print(prot.round(3).to_string(index=False))

    met_file = res / f"metrics_{args.aspect}.csv"
    if not met_file.exists():
        sys.exit(f"missing {met_file} - run scripts/08_calibrate_evaluate.py first")
    S.use()
    (res / "figures").mkdir(parents=True, exist_ok=True)
    f8(tab, pd.read_csv(met_file), res / "figures", args.model, tag)


if __name__ == "__main__":
    main()
