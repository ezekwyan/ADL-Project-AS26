"""Step 9 (Person 3): the report figures, from the tables written by step 8.

  F1  accuracy over the three splits                      H1
  F2  calibration error over the three splits             H2
  F3  the direction of the error, and where it flips      H2
  F4  calibration error by sequence identity, same terms   H3
  F5  conformal coverage, one threshold vs one per bin    H4
  F6  what the per-bin threshold costs in set size        H4
  F7  selective prediction: which signal to abstain on    (extra)

Usage
  python scripts/09_figures.py                  # reads results/*_F.csv
  python scripts/09_figures.py --suffix _cov    # reads results/*_F_cov.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plotstyle as S  # noqa: E402
from src.common import load_config  # noqa: E402

MODELS = ["freq", "diamond", "logreg", "mlp", "ens5"]
CAL = "platt"          # the calibrator the figures report
CONF_MODEL = "logreg"  # F5/F6 show one model: set sizes differ by a factor of four between
                       # models, so a line averaged over them would describe nothing
XF = np.arange(3)      # the three split families on the x axis
TAG = ""               # file-name tag of the run: "" for MF, "_P" for BP, "_cov" ... (set in main)


def families(df):
    out = df.copy()
    out["family"] = out["split"].map(S.family)
    return out[out.family.isin(S.FAMILIES)]


def by_family(df, value="value"):
    """mean over the seeds of a family, plus the seed values themselves."""
    g = df.groupby(["model", "family"])[value]
    return g.mean().unstack()[S.FAMILIES], df


def family_axis(ax, label):
    ax.set_xticks(XF)
    ax.set_xticklabels([S.FAMILY_LABEL[f] for f in S.FAMILIES])
    ax.set_xlim(-0.3, 2.95)
    ax.set_xlabel("test split")
    ax.set_ylabel(label)
    S.axis_titles_bold(ax)
    # the time split is a different regime; the accent says so
    ax.get_xticklabels()[2].set_color(S.ACCENT)
    ax.get_xticklabels()[2].set_fontweight("600")


def lines_over_families(ax, mean, raw, value="value", lo=None, hi=None):
    """One coloured line per model (mean over seeds), the seeds as small dots behind it."""
    shown = []
    for model in MODELS:
        if model not in mean.index:
            continue
        st = S.model_style(model)
        seeds = raw[raw.model == model]
        ax.plot([XF[S.FAMILIES.index(f)] for f in seeds.family], seeds[value],
                ls="none", marker="o", ms=2.2, color=st["color"], alpha=.45, zorder=2)
        if lo is not None:
            e = seeds.groupby("family")[[lo, hi]].mean().reindex(S.FAMILIES)
            ax.vlines(XF, e[lo], e[hi], color=st["color"], lw=0.8, alpha=.5, zorder=1)
        ax.plot(XF, mean.loc[model].values, lw=1.4, zorder=3, **st)
        shown.append(model)
    return shown


# ---------------------------------------------------------------- F1, F2, F3
def f1_accuracy(met, out):
    d = families(met[(met.bin == "all") & (met.metric == "fmax") & (met.calibrator == "raw")])
    mean, raw = by_family(d)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.square(ax)
    shown = lines_over_families(ax, mean, raw)
    family_axis(ax, "Fmax")
    ax.set_ylim(0, 0.72)
    S.model_legend(ax, shown, loc="upper right")
    S.save(fig, out / f"F1_fmax{TAG}.pdf")


def pick(met, *names):
    """The first metric the table has, most controlled first."""
    for n in names:
        if (met.metric == n).any():
            return n
    return names[-1]


def f2_calibration(met, out):
    # same n and the same GO terms in every split; ece_atn only fixes n, ece fixes neither
    name = pick(met, "ece_common", "ece_atn", "ece")
    d = families(met[(met.bin == "all") & (met.metric == name) & (met.calibrator == "raw")])
    mean, raw = by_family(d)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.square(ax)
    shown = lines_over_families(ax, mean, raw, lo="ci_low", hi="ci_high")
    family_axis(ax, "ECE (same n, same terms)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.55)   # head room for the legend above the lines
    S.model_legend(ax, shown, loc="upper left", ncol=2, columnspacing=1.0)
    if name != "ece_common":
        ax.text(0, ax.get_ylim()[1] * .98, f"not controlled ({name})", fontsize=7,
                color=S.ACCENT)
    S.save(fig, out / f"F2_ece{TAG}.pdf")


def f3_direction(met, out):
    name = pick(met, "overconf_common", "overconf_atn", "overconf")
    d = families(met[(met.bin == "all") & (met.metric == name) & (met.calibrator == "raw")])
    mean, raw = by_family(d)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.square(ax)
    ax.axhline(0, color=S.ACCENT, lw=1.2, zorder=1)
    shown = lines_over_families(ax, mean, raw)
    family_axis(ax, "confidence minus hit rate")
    y = max(abs(np.array(ax.get_ylim()))) * 1.15
    ax.set_ylim(-y, y)
    ax.text(-0.22, y * .93, "overconfident", fontsize=7.5, color=S.ACCENT, va="top")
    ax.text(-0.22, -y * .97, "underconfident", fontsize=7.5, color=S.ACCENT, va="bottom")
    S.model_legend(ax, shown, loc="upper right")
    S.save(fig, out / f"F3_overconfidence{TAG}.pdf")


# ---------------------------------------------------------------- F4
def f4_identity(met, out):
    name = pick(met, "ece_eqn_common", "ece_eqn")      # same terms in every bin, if available
    d = families(met[(met.metric == name) & (met.calibrator == "raw")])
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), sharey=True)
    shown = []
    for ax, fam in zip(axes, S.FAMILIES):
        S.square(ax)
        # the bin the hypothesis is about
        ax.axvspan(2.6, 3.45, color=S.ACCENT, alpha=.07, lw=0, zorder=0)
        sub = d[d.family == fam]
        for model in MODELS:
            v = sub[sub.model == model].groupby("bin")["value"].mean().reindex(S.BIN_ORDER)
            if v.isna().all():
                continue
            st = S.model_style(model)
            ax.plot(x, v.values, lw=1.3, zorder=3, **st)
            ax.plot(x[-1], v.values[-1], ls="none", marker=st["marker"], ms=st["ms"] + .6,
                    color=st["color"], zorder=4)
            if model not in shown:
                shown.append(model)
        ax.set_xticks(x)
        ax.set_xticklabels([S.BIN_LABEL[b] for b in S.BIN_ORDER], rotation=30, ha="right")
        ax.get_xticklabels()[-1].set_color(S.ACCENT)
        ax.set_title(S.FAMILY_LABEL[fam], loc="left", fontweight="bold")
        ax.set_xlim(-0.35, 3.45)
    axes[0].set_ylabel("ECE (same n, same terms)" if name == "ece_eqn_common"
                       else "ECE (same n)")
    axes[1].set_xlabel("identity to the closest training protein")
    S.axis_titles_bold(*axes)
    S.model_legend(fig, shown, loc="center left", bbox_to_anchor=(0.905, 0.55))
    S.save(fig, out / f"F4_identity_bins{TAG}.pdf")


# ---------------------------------------------------------------- F5, F6
def _conf_panels(conf, value, title, ylabel, out, name, target=None, ylim=None, pct=False):
    keep = ~conf["degenerate"] if "degenerate" in conf else True   # lambda = 0 says nothing
    d = families(conf[(conf.calibrator == CAL) & (conf.bin != "all")
                      & (conf.model == CONF_MODEL) & keep])
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), sharey=True)
    for ax, fam in zip(axes, S.FAMILIES):
        S.square(ax)
        sub = d[d.family == fam]
        for mode, color, lw in [("global", S.SOFT, 1.0), ("per_bin", S.ACCENT, 1.4)]:
            s = sub[sub["mode"] == mode]
            m = s.groupby("bin")[value].mean().reindex(S.BIN_ORDER)
            ax.plot(x, m.values, color=color, lw=lw, marker="o", mfc="white", mew=1.0, zorder=3)
            for b, i in zip(S.BIN_ORDER, x):          # the seeds, one ring each
                v = s[s.bin == b][value]
                ax.plot([i] * len(v), v, ls="none", marker="o", ms=2.4, mfc="none",
                        mec=color, mew=0.8, zorder=2)
        if target is not None:
            ax.hlines(target, -0.3, 3, color=S.INK, lw=0.8, ls=(0, (4, 3)), zorder=1)  # stops before the labels
        ax.set_xticks(x)
        ax.set_xticklabels([S.BIN_LABEL[b] for b in S.BIN_ORDER], rotation=30, ha="right")
        ax.set_title(S.FAMILY_LABEL[fam], loc="left", fontweight="bold")
        ax.set_xlim(-0.3, 3.3)
        if ylim:
            top = ylim[1] if ylim[1] is not None else d[value].max() * 1.08
            ax.set_ylim(ylim[0], top)
        if pct:   # a formatter, not fixed labels: sharey re-places the ticks afterwards
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    a, sub, ends = axes[-1], d[d.family == S.FAMILIES[-1]], []
    for mode, color, txt in [("global", S.SOFT, "one threshold for all"),
                             ("per_bin", S.ACCENT, "one threshold per bin")]:
        v = sub[(sub["mode"] == mode) & (sub.bin == "no_hit")][value].mean()
        ends.append((v, txt, color))
    if target is not None:
        ends.append((target, "target", S.INK))
    S.labels_right(a, 3, ends, dx=0.18, gap=0.085)
    axes[0].set_ylabel(ylabel)
    axes[1].set_xlabel("identity to the closest training protein")
    fig.suptitle(title, x=0.013, ha="left", fontweight="bold", fontsize=9)
    fig.text(0.013, -0.02, f"{S.MODEL_LABEL[CONF_MODEL]}, one ring per seed of the split",
             fontsize=7.5, color=S.SOFT, ha="left")
    S.save(fig, out / name.replace(".pdf", f"{TAG}.pdf"))


def f5_coverage(conf, out, alpha):
    _conf_panels(conf, "fnr",
                 "F5 · The guarantee holds on average and breaks for proteins without relatives",
                 "share of missed functions", out, "F5_conformal_coverage.pdf",
                 target=alpha, ylim=(0, 0.21), pct=True)


def f6_set_size(conf, out):
    _conf_panels(conf, "mean_set_size",
                 "F6 · What the fix costs: it redistributes, it does not inflate",
                 "terms per prediction set", out, "F6_set_size.pdf", ylim=(0, None))


# ---------------------------------------------------------------- F7
def f7_risk_coverage(rc, out):
    d = families(rc[(rc.calibrator == CAL) & (rc.model == "ens5")])
    if d.empty:
        print("  (F7 skipped: no ens5 rows)")
        return
    sig = {"prob": ("own confidence", S.ACCENT, 1.4),
           "identity": ("identity to training", S.INK, 1.0),
           "ensemble": ("ensemble disagreement", S.SOFT, 1.0)}
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), sharey=True)
    ends = []
    for ax, fam in zip(axes, S.FAMILIES):
        S.square(ax)
        sub = d[d.family == fam]
        for s, (lab, color, lw) in sig.items():
            g = sub[sub.signal == s].groupby("coverage")["risk"].mean()
            if g.empty:
                continue
            ax.plot(g.index, g.values, color=color, lw=lw)
            if fam == S.FAMILIES[-1]:
                ends.append((g.values[-1], lab, color))
        ax.set_title(S.FAMILY_LABEL[fam], loc="left", fontweight="bold")
        ax.set_xlim(0, 1.3)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    S.labels_right(axes[-1], 1.0, ends, dx=0.04, gap=0.08)
    axes[0].set_ylabel("mean error (1 − F1) of the kept proteins")
    axes[1].set_xlabel("share of proteins kept")
    fig.suptitle("F7 · When abstaining, the model's own confidence goes furthest"
                 if TAG == "" else "F7 · Error of the kept proteins, by abstention signal",
                 x=0.013, ha="left", fontweight="bold", fontsize=9)
    S.save(fig, out / f"F7_risk_coverage{TAG}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F")
    ap.add_argument("--suffix", default="", help="read results/<name>_<aspect><suffix>.csv")
    args = ap.parse_args()
    global TAG
    TAG = ("" if args.aspect == "F" else f"_{args.aspect}") + args.suffix
    cfg = load_config()
    res = cfg["paths"]["results"]
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    S.use()

    def read(name):
        f = res / f"{name}_{args.aspect}{args.suffix}.csv"
        if not f.exists():
            sys.exit(f"missing {f} - run scripts/08_calibrate_evaluate.py first")
        return pd.read_csv(f)

    met, conf, rc = read("metrics"), read("conformal"), read("riskcoverage")
    print(f"figures -> {out}")
    f1_accuracy(met, out)
    f2_calibration(met, out)
    f3_direction(met, out)
    f4_identity(met, out)
    f5_coverage(conf, out, cfg["eval"]["conformal_alpha"])
    f6_set_size(conf, out)
    f7_risk_coverage(rc, out)


if __name__ == "__main__":
    main()
