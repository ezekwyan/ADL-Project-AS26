# Plots

Final result figures used in the presentation, as PNG (300 dpi) and PDF.

| File | Shows |
|---|---|
| `F1_fmax` | Accuracy (Fmax) per test split and model: it falls as the test gets harder (H1). |
| `F3_overconfidence` | Confidence minus hit rate per test split and model: the learned models turn overconfident in the time split (H2). |
| `F4_identity_bins` | Calibration error (ECE, same n, same terms) per identity bin: a clear rise only in the random split (H3). |

Molecular Function, ProtT5, raw scores, mean over the seeds. Dashed lines are the two baselines
(frequency, DIAMOND), solid lines the learned models.

Rebuild with R (ggplot2, dplyr, readr, patchwork, ragg, scales) from the `tables/` folder of
`outputs/ADL_evaluation_outputs_EN_2026-12-08.zip`:

```bash
Rscript scripts/12_figures_colour.R <tables dir> plots
```
