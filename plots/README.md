# Plots

Final result figures used in the presentation, as PNG (300 dpi) and PDF.

| File | Shows |
|---|---|
| `F1_fmax` | Accuracy (Fmax) per test split and model: it falls as the test gets harder (H1). |
| `F3_overconfidence` | Confidence minus hit rate per test split and model: the learned models turn overconfident in the time split (H2). |
| `F4_identity_bins` | Calibration error (ECE, same n, same terms) per identity bin: a clear rise only in the random split (H3). |

Molecular Function, ProtT5, raw scores, mean over the seeds. One colour and marker per model;
dashed lines are the two baselines (frequency, DIAMOND), solid lines the learned models.

## Rebuild

The R script reads the metrics table written by step 8 (`results/`), or the `tables/` folder of
`outputs/ADL_evaluation_outputs_EN_2026-12-08.zip`:

```bash
Rscript scripts/12_figures_colour.R results plots            # Molecular Function (these files)
Rscript scripts/12_figures_colour.R results plots P          # Biological Process: F1_fmax_P, ...
Rscript scripts/12_figures_colour.R results plots F _cov     # bin_cov run: F1_fmax_cov, ...
```

Needs R with ggplot2, dplyr, readr, ragg, scales and systemfonts.

`scripts/09_figures.py` draws the same F1 to F4 in Python (PDF, into `results/figures/`) with the
same colours, dashes and markers, taken from `src/plotstyle.py`. Change both together.
