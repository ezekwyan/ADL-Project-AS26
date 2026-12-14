"""Shared figure style for the evaluation figures (Person 3).

One place sets the look, so the figures in the report and the slides cannot drift apart.
The rules behind it: square panels, so no axis is visually privileged; ink only where it
carries data, which means no grid, no boxes, no legend frames; one accent colour, used
only for the thing a figure is actually about. The per-model line figures (F1 to F4) give each
model a colour, a marker and a legend; the other figures name their few series beside the line.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

ACCENT = "#FF0053"
INK = "#1A1C20"
SOFT = "#9A9A9A"

# the split families, in the order the hypotheses read them: easy to hard
FAMILIES = ["random", "identity", "time"]
FAMILY_LABEL = {"random": "random", "identity": "identity", "time": "time"}
BIN_ORDER = [">50%", "30-50%", "<30%", "no_hit"]
BIN_LABEL = {">50%": ">50%", "30-50%": "30–50%", "<30%": "<30%", "no_hit": "no hit"}
MODEL_LABEL = {"freq": "frequency", "diamond": "DIAMOND", "logreg": "log. regression",
               "mlp": "MLP", "ens5": "ensemble"}

# Model encoding for the per-model line figures (F1 to F4). Colour is ggplot2's default hue
# palette for five series, so these figures match scripts/12_figures_colour.R exactly; the two
# baselines are dashed, the learned models solid, and every model has its own marker, so the
# figures still read in greyscale.
MODEL_COLOUR = {"freq": "#F8766D", "diamond": "#A3A500", "logreg": "#00BF7D",
                "mlp": "#00B0F6", "ens5": "#E76BF3"}
MODEL_DASH = {"freq": (0, (2, 2)), "diamond": (0, (2, 2)), "logreg": "-", "mlp": "-",
              "ens5": "-"}
MODEL_MARKER = {"freq": "o", "diamond": "s", "logreg": "^", "mlp": "D", "ens5": "o"}
MARKER_SIZE = {"o": 4.6, "s": 4.2, "^": 5.0, "D": 3.8}


def use():
    """Set the style once, for every figure in this project."""
    mpl.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.2,
        "text.color": INK,
        "legend.frameon": False,
    })


def square(ax):
    """Every panel is a square: the reader compares shapes, not aspect ratios."""
    ax.set_box_aspect(1)
    return ax


def panel(ax, title=None, xlabel=None, ylabel=None):
    square(ax)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return ax


def label_right(ax, x, y, text, color=INK, dx=0.12, y_text=None, **kw):
    """Name a series beside its own last point, instead of in a legend.

    y_text moves the text off the point; a hairline then connects the two, so the label
    can be pushed clear of its neighbours without losing which series it belongs to.
    """
    yt = y if y_text is None else y_text
    if y_text is not None and abs(yt - y) > 1e-12:
        ax.plot([x + dx * 0.15, x + dx * 0.85], [y, yt], color=color, lw=0.5,
                alpha=.55, clip_on=False, zorder=1)
    return ax.annotate(text, (x + dx, yt), xytext=(x + dx, yt), textcoords="data",
                       va="center", ha="left", fontsize=7.8, color=color,
                       annotation_clip=False, **kw)


def labels_right(ax, x, items, dx=0.12, gap=0.052):
    """Place several series labels at x without letting them overlap.

    Series converge, so their names would be printed on top of each other. The labels are
    pushed apart by at least `gap` (as a share of the y range) and keep a hairline back to
    the point they name: the figure stays legible without falling back on a legend.
    """
    items = sorted(items, key=lambda t: t[0])
    y0, y1 = ax.get_ylim()
    g = gap * (y1 - y0)
    placed = []
    for y, *rest in items:
        yt = y if not placed else max(y, placed[-1] + g)
        placed.append(yt)
    # keep the stack inside the panel: if it overflows the top, slide the whole run down
    over = placed[-1] - y1
    if over > 0:
        placed = [p - over for p in placed]
    for (y, text, *c), yt in zip(items, placed):
        label_right(ax, x, y, text, color=c[0] if c else INK, dx=dx, y_text=yt)


def model_style(model):
    """Line and marker keywords for one model (open marker; fill it for an emphasised point)."""
    m = MODEL_MARKER[model]
    return dict(color=MODEL_COLOUR[model], ls=MODEL_DASH[model], marker=m, ms=MARKER_SIZE[m],
                mfc="white", mew=1.0)


def model_legend(ax_or_fig, models, **kw):
    """One legend entry per model, in the fixed model order, with line, dash and marker."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], lw=1.4, label=MODEL_LABEL[m], **model_style(m)) for m in models]
    opts = dict(fontsize=7.6, handlelength=2.8, labelspacing=0.45, borderaxespad=0.3)
    opts.update(kw)
    return ax_or_fig.legend(handles=handles, **opts)


def axis_titles_bold(*axes):
    for ax in axes:
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_fontweight("bold")


def family(split):
    """random_s2 -> random, time_F -> time."""
    return split.split("_")[0]


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")
