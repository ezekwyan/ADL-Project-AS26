"""Step 11 (Person 2): data figures D1-D4 for the report and the slides.

  D1  how unbalanced the labels are: test positives per GO term, against the 30-positive
      threshold that decides whether a term is scored at all (EVALUATION.md, "Decisions")
  D2  how many GO terms a protein has
  D3  how close the test proteins are to the training set, per split family
      (the identity bins used for H3)
  D4  what is new in the time split: proteins with no label before, and how many of the
      positive test pairs were already known in the old release (masked out in evaluation)

Reads only data/processed/ (no model output), so it can run any time after step 3.
Labels, colours and fonts come from src/plotstyle.py, as in F1-F8.
Writes PDF (report) and PNG (slides) to results/figures/, tagged "_P" for Biological Process,
and the numbers behind the figures to results/data_summary_<aspect>.csv.

Usage
  python scripts/11_data_figures.py               # Molecular Function (F)
  python scripts/11_data_figures.py --aspect P    # Biological Process
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plotstyle as S  # noqa: E402
from src.common import load_config  # noqa: E402
from src.load import load_split  # noqa: E402

ASPECT_LABEL = {"F": "Molecular Function", "P": "Biological Process"}
# shades of the ink for the identity bins: dark = close relative, light = no relative
BIN_SHADE = {">50%": "#1A1C20", "30-50%": "#55585E", "<30%": "#9A9A9A", "no_hit": S.ACCENT}


def pct(w):
    return f"{w:.0%}"


def save_both(fig, out, name, tag):
    """PDF for the report, PNG for the slides."""
    fig.savefig(out / f"{name}{tag}.png")
    S.save(fig, out / f"{name}{tag}.pdf")


def d1_term_balance(counts, min_pos, aspect, out, tag, rows):
    """Test positives per GO term, sorted, one line per split family (seed 1)."""
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.panel(ax, "Test positives per GO term", "GO terms, sorted", "proteins (log)")
    for (split, fam, color), yt in zip([("random_s1", "random", S.INK),
                                        ("identity_s1", "identity", S.SOFT),
                                        (f"time_{aspect}", "time", S.ACCENT)], [0.97, 0.90, 0.83]):
        n = np.sort(counts[f"{split}:test"].to_numpy())[::-1]
        k = int((n >= min_pos).sum())
        ax.plot(np.arange(1, len(n) + 1)[n > 0], n[n > 0], color=color)
        ax.plot([k], [min_pos], "o", color=color, ms=4, zorder=3)
        rows.append({"figure": "D1", "split": split, "what": f"terms with >= {min_pos} test positives",
                     "value": k, "of": len(n)})
        ax.text(0.98, yt, f"{S.FAMILY_LABEL[fam]}: {k} terms ≥ {min_pos}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.6, color=color)
    ax.axhline(min_pos, color=S.SOFT, lw=0.6, ls=(0, (3, 2)))
    ax.text(len(counts), min_pos * 1.12, f"minimum {min_pos} for the ECE", ha="right", va="bottom",
            fontsize=7.2, color=S.SOFT)
    ax.set_yscale("log")
    ax.set_xlim(0, len(counts) * 1.015)
    save_both(fig, out, "D1_term_balance", tag)


def d2_labels_per_protein(prot, n_terms, aspect, out, tag, rows):
    """Histogram of GO terms per protein (current release, proteins with >= 1 label)."""
    n = prot[f"n_{aspect}_current"].to_numpy()
    n = n[n > 0]
    med = int(np.median(n))
    cap = 40 if aspect == "F" else 100
    rows += [{"figure": "D2", "split": "all", "what": "proteins with >= 1 label", "value": len(n)},
             {"figure": "D2", "split": "all", "what": "median labels per protein", "value": med},
             {"figure": "D2", "split": "all", "what": "90th percentile labels per protein",
              "value": int(np.percentile(n, 90))}]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    S.panel(ax, "GO terms per protein", "number of GO terms (after propagation)", "proteins")
    width = 1 if aspect == "F" else 2
    ax.hist(n, bins=np.arange(0.5, cap + 1.5, width), color=S.INK, rwidth=0.8)
    ax.set_xlim(0, cap + 1)
    ax.axvline(med, color=S.ACCENT, lw=1.1)
    ax.text(med + cap * 0.02, ax.get_ylim()[1] * 0.95, f"median {med}", color=S.ACCENT,
            fontsize=7.8, va="top")
    dens = n.sum() / (len(n) * n_terms)
    above = int((n > cap).sum())
    ax.text(0.98, 0.70, f"{len(n):,} proteins\n{n_terms:,} GO terms\ndensity {100 * dens:.1f}%\n"
            f"{above} proteins > {cap} not shown",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.4, color=S.SOFT)
    save_both(fig, out, "D2_labels_per_protein", tag)


def d3_identity_bins(nearest, aspect, out, tag, rows):
    """Share of test proteins per identity bin, mean over seeds, one bar per split family."""
    other = "P" if aspect == "F" else "F"
    test = nearest[nearest.part == "test"].copy()
    test["family"] = test.split.map(S.family)
    test = test[test.family.isin(S.FAMILIES) & ~test.split.str.startswith(f"time_{other}")]
    share = (test.groupby(["split", "family"]).bin.value_counts(normalize=True)
             .unstack().fillna(0).groupby(level="family").mean()
             .reindex(index=S.FAMILIES, columns=S.BIN_ORDER))
    for fam, r in share.iterrows():
        for b, v in r.items():
            rows.append({"figure": "D3", "split": fam, "what": f"share of test proteins in bin {b}",
                         "value": round(float(v), 4)})
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.set_title("Sequence identity to the closest training protein", loc="left",
                 fontweight="bold", pad=20)
    y = np.arange(len(S.FAMILIES))[::-1]
    left = np.zeros(len(S.FAMILIES))
    for b in S.BIN_ORDER:
        v = share[b].to_numpy()
        ax.barh(y, v, left=left, height=0.62, color=BIN_SHADE[b], edgecolor="white", linewidth=1.5)
        for yi, l, w in zip(y, left, v):
            if w >= 0.07:
                ax.text(l + w / 2, yi, pct(w), ha="center", va="center", fontsize=7.4, color="white")
        left += v
    # bin names above the top bar, centred on its segments
    top = share.iloc[0].to_numpy()
    starts = np.concatenate([[0], np.cumsum(top)[:-1]])
    for b, s0, w in zip(S.BIN_ORDER, starts, top):
        ax.text(s0 + w / 2, y[0] + 0.40, S.BIN_LABEL[b], ha="center", va="bottom", fontsize=7.4,
                color=S.ACCENT if b == "no_hit" else S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([S.FAMILY_LABEL[f] for f in S.FAMILIES])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_xlabel("share of test proteins (mean over seeds)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save_both(fig, out, "D3_identity_bins", tag)


def d4_time_split(aspect, out, tag, rows):
    """Time split test set: proteins new to annotation, and positive pairs already known."""
    d = load_split(f"time_{aspect}", aspect=aspect)["test"]
    Y, M = d["Y"], d["mask"]
    known = int(((Y == 1) & (M == 0)).sum())
    new = int(((Y == 1) & (M == 1)).sum())
    no_prev = int(((Y * M).sum(1) == Y.sum(1)).sum())   # every positive is new: no label before
    n_prot = len(Y)
    rows += [{"figure": "D4", "split": f"time_{aspect}", "what": "test positive pairs already known (masked)",
              "value": known},
             {"figure": "D4", "split": f"time_{aspect}", "what": "test positive pairs new (scored)",
              "value": new},
             {"figure": "D4", "split": f"time_{aspect}", "what": "test proteins with no label in old release",
              "value": no_prev, "of": n_prot}]
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    ax.set_title("Time split: what is really new? (test set)", loc="left", fontweight="bold")
    bars = [[(no_prev, "no label\nbefore", S.ACCENT), (n_prot - no_prev, "already\nannotated", S.SOFT)],
            [(new, "new\n(scored)", S.ACCENT), (known, "already known\n(masked)", S.SOFT)]]
    for yi, parts in zip([1, 0], bars):
        total = sum(p[0] for p in parts)
        left = 0.0
        for n, text, color in parts:
            w = n / total
            ax.barh(yi, w, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5)
            ax.text(left + w / 2, yi, f"{pct(w)}\n{text}", ha="center", va="center", fontsize=7.0,
                    color="white")
            left += w
    ax.set_yticks([1, 0])
    ax.set_yticklabels([f"proteins\n(n = {n_prot:,})", f"positive pairs\n(n = {known + new:,})"])
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save_both(fig, out, "D4_time_split", tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F", choices=["F", "P"])
    aspect = ap.parse_args().aspect
    tag = "" if aspect == "F" else f"_{aspect}"
    cfg = load_config()
    S.use()
    proc = cfg["paths"]["processed"]
    out = Path(cfg["paths"]["results"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    counts = pd.read_csv(proc / f"term_counts_{aspect}.tsv", sep="\t")
    prot = pd.read_csv(proc / "proteins.tsv", sep="\t")
    nearest = pd.read_csv(proc / "nearest.tsv", sep="\t")
    rows = []
    d1_term_balance(counts, cfg["eval"]["min_test_positives"], aspect, out, tag, rows)
    d2_labels_per_protein(prot, len(counts), aspect, out, tag, rows)
    d3_identity_bins(nearest, aspect, out, tag, rows)
    d4_time_split(aspect, out, tag, rows)
    f = Path(cfg["paths"]["results"]) / f"data_summary_{aspect}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"  {ASPECT_LABEL[aspect]}: wrote D1-D4{tag} and {f}")


if __name__ == "__main__":
    main()
