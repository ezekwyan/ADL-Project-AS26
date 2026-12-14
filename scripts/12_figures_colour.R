# Result figures F1, F3 and F4 in R/ggplot2, one colour per model plus a legend.
#
# Same data, panels and axes as scripts/09_figures.py (Molecular Function, ProtT5, raw scores,
# mean over seeds). Encoding:
#   colour     ggplot2's default hue palette, one colour per model
#   line type  dashed for the two baselines (frequency, DIAMOND), solid for the learned models
#   marker     one shape per model, so the figures also read in greyscale
# The pink accent marks the time split, the zero line (F3) and the "no hit" bin (F4).
#
# Usage: Rscript scripts/12_figures_colour.R <tables dir> plots
#   <tables dir> = the tables/ folder of outputs/ADL_evaluation_outputs_EN_2026-12-08.zip
#   Needs R >= 4.1 with ggplot2, dplyr, readr, patchwork, ragg, scales.

suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(readr); library(patchwork)
})

args   <- commandArgs(trailingOnly = TRUE)
tables <- args[1]
out    <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

ACCENT <- "#FF0053"; INK <- "#1A1C20"; FONT <- "TeX Gyre Heros"

models   <- c("freq", "diamond", "logreg", "mlp", "ens5")
labels   <- c(freq = "frequency", diamond = "DIAMOND", logreg = "log. regression",
              mlp = "MLP", ens5 = "ensemble")
# ggplot2's default hue palette for five series (scales::hue_pal()(5))
colours  <- setNames(scales::hue_pal()(5), c("freq", "diamond", "logreg", "mlp", "ens5"))
shapes   <- c(freq = 21, diamond = 22, logreg = 24, mlp = 23, ens5 = 21)
ltypes   <- c(freq = "22", diamond = "22", logreg = "solid", mlp = "solid", ens5 = "solid")
families <- c("random", "identity", "time")
bins     <- c(">50%", "30-50%", "<30%", "no_hit")
bin_lab  <- c(">50%", "30\u201350%", "<30%", "no hit")

met <- read_csv(file.path(tables, "metrics_F.csv"), show_col_types = FALSE) |>
  mutate(family = sub("_.*", "", split)) |>
  filter(family %in% families, calibrator == "raw", model %in% models) |>
  mutate(model = factor(model, levels = models),
         family = factor(family, levels = families))

scale_models <- list(
  scale_colour_manual(values = colours, labels = labels, name = NULL),
  scale_fill_manual(values = colours, labels = labels, name = NULL),
  scale_shape_manual(values = shapes, labels = labels, name = NULL),
  scale_linetype_manual(values = ltypes, labels = labels, name = NULL)
)

theme_slide <- function(base = 9) {
  theme_classic(base_size = base, base_family = FONT) +
    theme(
      text             = element_text(colour = INK),
      axis.line        = element_line(colour = INK, linewidth = .35),
      axis.ticks       = element_line(colour = INK, linewidth = .35),
      axis.ticks.length = unit(2.5, "pt"),
      axis.text        = element_text(colour = INK, size = base - .5),
      axis.title       = element_text(size = base, face = "bold"),
      legend.background = element_blank(),
      legend.key       = element_blank(),
      legend.key.width = unit(26, "pt"),
      legend.key.height = unit(12, "pt"),
      legend.text      = element_text(size = base - .8),
      legend.spacing.y = unit(0, "pt"),
      plot.margin      = margin(6, 6, 4, 4),
      aspect.ratio     = 1
    )
}

# the time tick in the accent, as on the original slides
time_axis <- scale_x_discrete(labels = function(x) x, expand = expansion(add = c(.35, .65)))
accent_tick <- theme(axis.text.x = element_text(
  colour = c(INK, INK, ACCENT), face = c("plain", "plain", "bold")))

over_families <- function(metric_name) {
  d <- met |> filter(bin == "all", metric == metric_name)
  list(seeds = d,
       mean  = d |> group_by(model, family) |> summarise(value = mean(value), .groups = "drop"))
}

lines_layer <- function(dd) {
  list(
    geom_point(data = dd$seeds, aes(family, value, colour = model), size = .9, alpha = .45,
               show.legend = FALSE),
    geom_line(data = dd$mean, aes(family, value, colour = model, linetype = model,
                                  group = model), linewidth = .75),
    geom_point(data = dd$mean, aes(family, value, colour = model, shape = model),
               fill = "white", size = 2.1, stroke = .75)
  )
}

save_both <- function(p, name, w, h) {
  ggsave(file.path(out, paste0(name, ".png")), p, width = w, height = h, dpi = 300,
         device = ragg::agg_png, bg = "white")
  ggsave(file.path(out, paste0(name, ".pdf")), p, width = w, height = h,
         device = cairo_pdf, bg = "white")
  message("wrote ", name)
}

legend_inside <- theme(legend.position = c(.99, .99), legend.justification = c(1, 1))

# ---- F1: accuracy over the three splits ---------------------------------------------
f1 <- ggplot() + lines_layer(over_families("fmax")) + scale_models + time_axis +
  scale_y_continuous(limits = c(0, .72), breaks = seq(0, .7, .1), expand = c(0, 0)) +
  labs(x = "test split", y = "Fmax") +
  theme_slide() + accent_tick + legend_inside
save_both(f1, "F1_fmax", 3.4, 3.4)

# ---- F3: direction of the error ----------------------------------------------------
d3 <- over_families("overconf_common")
lim <- max(abs(range(d3$seeds$value))) * 1.15
f3 <- ggplot() +
  geom_hline(yintercept = 0, colour = ACCENT, linewidth = .6) +
  lines_layer(d3) + scale_models + time_axis +
  scale_y_continuous(limits = c(-lim, lim), breaks = seq(-.08, .08, .02),
                     labels = function(v) sub("^-", "\u2212", sprintf("%.2f", v)),
                     expand = c(0, 0)) +
  annotate("text", x = .74, y = lim * .93, label = "overconfident", hjust = 0, vjust = 1,
           colour = ACCENT, family = FONT, size = 2.75) +
  annotate("text", x = .74, y = -lim * .97, label = "underconfident", hjust = 0, vjust = 0,
           colour = ACCENT, family = FONT, size = 2.75) +
  labs(x = "test split", y = "confidence minus hit rate") +
  theme_slide() + accent_tick + legend_inside
save_both(f3, "F3_overconfidence", 3.4, 3.4)

# ---- F4: calibration error per identity bin (same n, same terms) ---------------------
d4 <- met |> filter(metric == "ece_eqn_common", bin %in% bins) |>
  group_by(model, family, bin) |> summarise(value = mean(value), .groups = "drop") |>
  mutate(bin = factor(bin, levels = bins, labels = bin_lab))
ends <- d4 |> filter(bin == "no hit")

f4 <- ggplot(d4, aes(bin, value, colour = model, group = model)) +
  annotate("rect", xmin = 3.6, xmax = 4.45, ymin = -Inf, ymax = Inf, fill = ACCENT,
           alpha = .07) +
  geom_line(aes(linetype = model), linewidth = .7) +
  geom_point(aes(shape = model), fill = "white", size = 2, stroke = .7) +
  geom_point(data = ends, aes(shape = model, fill = model), size = 2.4, stroke = .7,
             show.legend = FALSE) +
  facet_wrap(~family, nrow = 1) +
  scale_models +
  scale_x_discrete(expand = expansion(add = c(.35, .45))) +
  labs(x = "identity to the closest training protein", y = "ECE (same n, same terms)") +
  theme_slide() +
  theme(
    strip.background = element_blank(),
    strip.text       = element_text(face = "bold", hjust = 0, size = 10, colour = INK),
    axis.text.x      = element_text(angle = 30, hjust = 1,
                                    colour = c(INK, INK, INK, ACCENT)),
    panel.spacing    = unit(18, "pt"),
    legend.position  = "right"
  )
save_both(f4, "F4_identity_bins", 8.6, 3.0)
