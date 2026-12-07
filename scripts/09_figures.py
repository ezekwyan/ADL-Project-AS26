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
    ax.set_xlabel("Testaufteilung")
    ax.set_ylabel(label)
    # the time split is a different regime; the accent says so without a legend
    ax.get_xticklabels()[2].set_color(S.ACCENT)
    ax.get_xticklabels()[2].set_fontweight("600")


def lines_over_families(ax, mean, raw, value="value", lo=None, hi=None):
    ends = []
    for model in MODELS:
        if model not in mean.index:
            continue
        y = mean.loc[model].values
        ax.plot(XF, y, color=S.INK, lw=1.1, marker="o", mfc="white", mew=0.9, zorder=3)
        seeds = raw[raw.model == model]
        ax.plot([XF[S.FAMILIES.index(f)] for f in seeds.family], seeds[value],
                ls="none", marker="o", ms=2.2, color=S.SOFT, alpha=.9, zorder=2)
        if lo is not None:
            e = raw[raw.model == model].groupby("family")[[lo, hi]].mean().reindex(S.FAMILIES)
            ax.vlines(XF, e[lo], e[hi], color=S.INK, lw=0.8, alpha=.5, zorder=1)
        ends.append((y[-1], S.MODEL_LABEL[model]))
    return ends


# ---------------------------------------------------------------- F1, F2, F3
def f1_accuracy(met, out):
    d = families(met[(met.bin == "all") & (met.metric == "fmax") & (met.calibrator == "raw")])
    mean, raw = by_family(d)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.panel(ax, "F1 · Die Trefferquote fällt, wenn der Test härter wird")
    ends = lines_over_families(ax, mean, raw)
    family_axis(ax, "Fmax")
    ax.set_ylim(0, 0.72)
    S.labels_right(ax, XF[-1], ends, dx=0.12)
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
    S.panel(ax, "F2 · Und die Konfidenz wird unehrlicher")
    ends = lines_over_families(ax, mean, raw, lo="ci_low", hi="ci_high")
    family_axis(ax, "ECE (gleiches n, gleiche Terme)")
    ax.set_ylim(0, None)
    S.labels_right(ax, XF[-1], ends, dx=0.12)
    if name != "ece_common":
        ax.text(0, ax.get_ylim()[1] * .98, f"nicht kontrolliert ({name})", fontsize=7,
                color=S.ACCENT)
    S.save(fig, out / f"F2_ece{TAG}.pdf")


def f3_direction(met, out):
    name = pick(met, "overconf_common", "overconf_atn", "overconf")
    d = families(met[(met.bin == "all") & (met.metric == name) & (met.calibrator == "raw")])
    mean, raw = by_family(d)
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.panel(ax, "F3 · Das Vorzeichen kippt bei Zeitverschiebung")
    ax.axhline(0, color=S.ACCENT, lw=1.2, zorder=1)
    ends = lines_over_families(ax, mean, raw)
    family_axis(ax, "Konfidenz minus Trefferrate")
    y = max(abs(np.array(ax.get_ylim()))) * 1.05
    ax.set_ylim(-y, y)
    S.labels_right(ax, XF[-1], ends, dx=0.12)
    ax.text(-0.25, y * .92, "überkonfident", fontsize=7.5, color=S.ACCENT, va="top")
    ax.text(-0.25, -y * .995, "unterkonfident", fontsize=7.5, color=S.ACCENT, va="bottom")
    S.save(fig, out / f"F3_overconfidence{TAG}.pdf")


# ---------------------------------------------------------------- F4
def f4_identity(met, out):
    name = pick(met, "ece_eqn_common", "ece_eqn")      # same terms in every bin, if available
    d = families(met[(met.metric == name) & (met.calibrator == "raw")])
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), sharey=True)
    ends = []
    for ax, fam in zip(axes, S.FAMILIES):
        S.square(ax)
        sub = d[d.family == fam]
        for model in MODELS:
            v = sub[sub.model == model].groupby("bin")["value"].mean().reindex(S.BIN_ORDER)
            if v.isna().all():
                continue
            ax.plot(x, v.values, color=S.INK, lw=1.0, marker="o", mfc="white", mew=0.8)
            ax.plot(x[-1], v.values[-1], marker="o", ms=4.2, color=S.ACCENT, zorder=4)
            if fam == S.FAMILIES[-1]:
                ends.append((v.values[-1], S.MODEL_LABEL[model]))
        ax.set_xticks(x)
        ax.set_xticklabels([S.BIN_LABEL[b] for b in S.BIN_ORDER], rotation=30, ha="right")
        ax.set_title(S.FAMILY_LABEL[fam], loc="left", fontweight="bold")
        ax.set_xlim(-0.3, 3.2)
    S.labels_right(axes[-1], x[-1], ends, dx=0.16)
    axes[0].set_ylabel("ECE (gleiches n, gleiche Terme)" if name == "ece_eqn_common"
                       else "ECE (gleiches n)")
    axes[1].set_xlabel("Identität zum nächsten Trainingsprotein")
    # the claim in the title is the MF main run's; other runs (BP, bin_cov) get a plain title
    fig.suptitle("F4 · Der Abstand zum Training zählt im Zufallssplit, kaum unter echter Verschiebung"
                 if TAG == "" else "F4 · Kalibrierungsfehler nach Identität zum Training",
                 x=0.013, ha="left", fontweight="bold", fontsize=9)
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
            ax.axhline(target, color=S.INK, lw=0.8, ls=(0, (4, 3)), zorder=1)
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
    for mode, color, txt in [("global", S.SOFT, "eine Schwelle für alle"),
                             ("per_bin", S.ACCENT, "eine Schwelle pro Gruppe")]:
        v = sub[(sub["mode"] == mode) & (sub.bin == "no_hit")][value].mean()
        ends.append((v, txt, color))
    if target is not None:
        ends.append((target, "Ziel", S.INK))
    S.labels_right(a, 3, ends, dx=0.18, gap=0.065)
    axes[0].set_ylabel(ylabel)
    axes[1].set_xlabel("Identität zum nächsten Trainingsprotein")
    fig.suptitle(title, x=0.013, ha="left", fontweight="bold", fontsize=9)
    fig.text(0.013, -0.02, f"{S.MODEL_LABEL[CONF_MODEL]}, ein Ring je Wiederholung des Tests",
             fontsize=7.5, color=S.SOFT, ha="left")
    S.save(fig, out / name.replace(".pdf", f"{TAG}.pdf"))


def f5_coverage(conf, out, alpha):
    _conf_panels(conf, "fnr",
                 "F5 · Die Garantie gilt im Mittel und bricht bei den Proteinen ohne Verwandte",
                 "Anteil übersehener Funktionen", out, "F5_conformal_coverage.pdf",
                 target=alpha, ylim=(0, 0.21), pct=True)


def f6_set_size(conf, out):
    _conf_panels(conf, "mean_set_size",
                 "F6 · Was die Reparatur kostet: sie verteilt um, sie verteuert nicht",
                 "Terme pro Vorhersagemenge", out, "F6_set_size.pdf", ylim=(0, None))


# ---------------------------------------------------------------- F7
def f7_risk_coverage(rc, out):
    d = families(rc[(rc.calibrator == CAL) & (rc.model == "ens5")])
    if d.empty:
        print("  (F7 übersprungen: keine ens5-Zeilen)")
        return
    sig = {"prob": ("eigene Konfidenz", S.ACCENT, 1.4),
           "identity": ("Ähnlichkeit zum Training", S.INK, 1.0),
           "ensemble": ("Uneinigkeit im Ensemble", S.SOFT, 1.0)}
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
    S.labels_right(axes[-1], 1.0, ends, dx=0.04)
    axes[0].set_ylabel("mittlerer Fehler (1 − F1) der behaltenen Proteine")
    axes[1].set_xlabel("Anteil behaltener Proteine")
    fig.suptitle("F7 · Beim Verzicht trägt die eigene Konfidenz am weitesten"
                 if TAG == "" else "F7 · Fehler der behaltenen Proteine, je Signal zum Verzichten",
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
