# Evaluation (Person 3): calibration, conformal prediction, metrics and figures

Takes the model scores from [MODELS.md](MODELS.md) and answers H1 to H4. The data and the splits
are described in [DATA.md](DATA.md). Numbers below are aspect F (Molecular Function), from
`results/metrics_F.csv` and `results/conformal_F.csv`; "random" and "identity" are means over the
three seeds of that split family.

## Run

```bash
python scripts/08_calibrate_evaluate.py --boot                                # all 7 MF splits (about 60 min)
python scripts/08_calibrate_evaluate.py --boot --measure bin_cov --suffix _cov   # robustness check
python scripts/09_figures.py                                                  # F1 to F7 into results/figures/
```

`--splits identity_s1 --models logreg` narrows it down while developing. Tests: `pytest tests/`.

## What is measured

| Metric | Definition | Use |
|---|---|---|
| `fmax` | protein-centric F1 at the best single threshold, CAFA style | H1 |
| `aupr` | mean area under precision-recall over terms with >= 10 test positives | H1 |
| `ece` | equal-mass ECE per term (10 bins), mean over terms with >= 30 test positives | within one split only |
| `ece_common` | the same, at a fixed n and on the GO terms that every split can evaluate | **H2** |
| `ece_atn` | the same, at a fixed n, on whichever terms pass in that split | H2, uncontrolled |
| `ece_eqn_common` | per identity bin, every bin drawn to the same n and scored on the same terms | **H3** |
| `ece_eqn` | per identity bin, same n, terms not held fixed | H3, uncontrolled |
| `overconf_*` | mean predicted probability minus observed rate; positive = overconfident | H2, H3 |
| `brier`, `brier_pooled` | squared error, per term and pooled over all counted pairs | |
| `fnr` | share of a protein's counted true terms below the conformal threshold | H4 |
| `mean_set_size` | terms per prediction set at that threshold | H4 |
| `risk` | mean error (1 - F1) of the proteins kept at a given coverage | F7 |

Every metric takes `mask`. In the time split `mask` hides the pairs that were already known in GOA
release 226, which is **63 % of the positive test pairs**. Ignoring it would credit the models for
pairs they were trained on: `logreg` Fmax is 0.346 with the mask and 0.538 without.

## Decisions

**Comparisons are made like with like, in size and in terms.** The equal-mass ECE is biased upwards,
and the bias grows as n shrinks: on perfectly calibrated synthetic data it reads 0.086 at n=167 and
0.024 at n=2,000. The test sets differ in size between splits, and the identity bins by a factor of
three. The ECE is also averaged over the terms with enough positives *in that sample* - 125 terms in
`random_s1`, 45 in `time_F` - so a raw comparison mixes the shift with a different term population.
Proteins without a close relative carry different functions, which does the same between identity
bins. Hence:

- across splits: draws of n = 653 (half the smallest test set), scored on the 33 terms with >= 30
  test positives in all seven splits (`ece_common`). Half, so that every split gets several draws;
  at the full smallest size `time_F` would get one draw and a spread of exactly zero.
- across identity bins: every bin drawn to the smallest bin's size, scored on the terms with >= 10
  positives in every bin (`ece_eqn_common`; 35-39 terms in random, 21-27 in identity, 14 in time).

The +-values are the SD over 30 draws. The smallest identity bin of a split has no within-split
spread (it is drawn whole), so the seed-to-seed spread is the check there.

**The ECE gets no bootstrap interval.** A resample with replacement holds only about 63 % distinct
proteins, so the bias is larger inside every replicate than in the original sample, and the estimate
ends up *below* its own percentile interval. Fixed-size draws without replacement are used instead.
`brier` and `overconf` are unbiased and keep the ordinary bootstrap over proteins.

**Conformal thresholds are chosen on out-of-fold scores.** Conformal risk control assumes the
calibration scores are exchangeable with the test scores. A calibrator applied to its own fitting
data is in-sample there and out-of-sample on test, which breaks that. Each calibration protein's
score therefore comes from a calibrator fitted on the other four of five folds (`cross_fit` in
`src/calibration.py`); test scores come from the calibrator fitted on all of cal. The `*_iid`
calibrators are fitted on `cal_iid`, so cal is out of sample for them already. See "Corrections".

**Excluded from the conformal tables:** cells where no positive threshold meets alpha on cal
(`lambda = 0`, flagged `degenerate`; the set is every term and the FNR trivially 0 - 66 cells,
63 of them `diamond` with `raw` scores), and the `freq` baseline, which gives every protein the same
scores and therefore the same set, so its FNR moves in coarse steps and says nothing about coverage.

**`bin` is the main identity measure, `bin_cov` the robustness check.** `bin_cov` requires the hit to
cover at least half the query, which leaves 88 proteins in `>50%` and pushes 1,133 of 1,824 into
`no_hit`. The proposal defines the bins without a coverage condition.

Thresholds live in `config.yaml` under `eval:`: 30 test positives per term, 10 inside a bin, 20
proteins minimum per bin, 10 bins, 200 bootstrap draws, 30 fixed-size draws, alpha = 0.1.

## Calibrators

Uniform contract in `src/calibration.py`: `c = Cls().fit(S_cal, Y_cal, mask_cal); P = c.predict(S_test)`.

| Name | What it does | Test ECE, mean over splits (`logreg` / `ens5` / `diamond`) |
|---|---|---|
| `raw` | sigmoid of the score; the score itself for `diamond` | 0.0156 / 0.0145 / 0.0406 |
| `temperature` | one shared temperature on the logits | 0.0156 / 0.0143 / - |
| `platt` | per-term logistic fit, pooled fallback below 5 positives | 0.0113 / 0.0107 / 0.0155 |
| `isotonic` | per-term isotonic regression, pooled fallback | 0.0114 / 0.0111 / 0.0148 |
| `id_platt` | Platt plus the identity as a feature: `[z, id, id*z, no_hit, no_hit*z]` | 0.0112 / 0.0106 / 0.0171 |

Per-term recalibration removes about 30 % of the ECE of the learned models and 60 % of `diamond`'s.
**Temperature scaling does almost nothing** (T between 0.99 and 1.07): the likelihood is dominated by
correct near-zero negatives, so a single shared temperature has nothing to correct in a problem this
sparse. **The identity feature adds nothing** - not overall, and not inside any bin; at `no_hit` it
makes the slight underconfidence deeper (random, `logreg`: -0.003 with Platt, -0.013 with `id_platt`).

## Results

**H1 - accuracy falls as the split gets harder. Confirmed.**

| Fmax | random | identity | time |
|---|---|---|---|
| `ens5` | 0.616 | 0.587 | 0.346 |
| `logreg` | 0.607 | 0.574 | 0.346 |
| `mlp` | 0.608 | 0.573 | 0.339 |
| `diamond` | 0.565 | 0.482 | 0.325 |
| `freq` | 0.264 | 0.268 | 0.110 |

The frequency baseline falls with the rest, so the splits are genuinely harder, not merely different.
Macro-AUPR orders them the same way (`ens5` 0.519 / 0.474 / 0.431).

**H2 - calibration degrades under time shift, and turns overconfident. Identity shift: no clear effect.**

`ece_common`, raw scores, n = 653, 33 terms; within-split SD 0.0011 to 0.0019, seed-to-seed SD 0.0004
to 0.0015:

| | random | identity | time | overconf, time |
|---|---|---|---|---|
| `ens5` | 0.0179 | 0.0189 | 0.0417 | +0.0179 |
| `logreg` | 0.0195 | 0.0207 | 0.0404 | +0.0169 |
| `mlp` | 0.0207 | 0.0216 | 0.0415 | +0.0156 |
| `diamond` | 0.0657 | 0.0735 | 0.0480 | -0.0372 |
| `freq` | 0.0262 | 0.0281 | 0.0514 | +0.0279 |

The time split doubles the ECE of every learned model, about 15 times the spread, and turns them
overconfident. Under random and identity splits they are slightly *under*confident to the same degree
(-0.004 to +0.000, within about two SD of zero in every split): the sign flips with time shift only.
The identity split is slightly worse than random in all five models, by 4 to 12 %, which is about
the seed-to-seed spread - consistent in direction, but not established. So the
direction of miscalibration depends on the kind of shift: new biology makes the models claim more than
they know, while a new region of sequence space barely moves them. `diamond` is the exception that
fits its mechanism: strongly underconfident everywhere and *least* so under time shift.

Without holding the terms fixed (`ece_atn`) the time effect looks larger (`logreg` 0.0211 / 0.0235 /
0.0545, a factor of 2.6 instead of 2.1): part of that gap is which terms are scored, not the shift.

**H3 - calibration worsens with distance to the training set. Confirmed in the random split only.**

`ece_eqn_common`, raw scores, over `>50%` / `30-50%` / `<30%` / `no_hit`:

| | random | identity | time |
|---|---|---|---|
| `logreg` | 0.034 / 0.035 / 0.041 / 0.043 | 0.048 / 0.047 / 0.045 / 0.052 | 0.070 / 0.084 / 0.096 / 0.085 |
| `ens5` | 0.032 / 0.032 / 0.038 / 0.038 | 0.041 / 0.043 / 0.041 / 0.047 | 0.073 / 0.087 / 0.099 / 0.085 |
| `diamond` | 0.058 / 0.072 / 0.089 / 0.098 | 0.091 / 0.101 / 0.095 / 0.121 | 0.068 / 0.073 / 0.088 / 0.089 |
| `freq` | 0.051 / 0.050 / 0.057 / 0.050 | | |

In the random split the ECE rises with distance for every model that looks at the protein, and not
for `freq`, which does not - a built-in negative control. Under real shift the gradient largely goes:
the identity split shows only a step at `no_hit` (`logreg` +0.008 over `<30%`, against a within-split
SD of about 0.004), clear for `diamond` only; in the time split, with 14 common terms, the learned
models peak at `<30%` and only `diamond` rises steadily. With `bin_cov` the random-split gradient
survives for `diamond` only, up to `<30%`.

The earlier "cliff at `no_hit`" in the identity split was partly the term mix: without holding terms
fixed (`ece_eqn`) the `logreg` step from `<30%` to `no_hit` is +0.011, with them fixed +0.008.

**H4 - recalibration transfers; the conformal guarantee breaks at `no_hit`; one threshold per bin
repairs it on average, at no net cost.**

*Transfer.* Fitting on the train-like `cal_iid` instead of `cal` changes the test ECE by less than
7 % for the learned models, often in the better direction (`logreg` Platt 0.0123 vs 0.0114). `diamond`
with Platt is the exception (+13 %). This was expected to fail and did not.

*The guarantee.* Conformal risk control on the FNR at alpha = 0.1, Platt scores, 7 splits x 4 models
(`freq` and degenerate cells excluded). Mean FNR, and the share of cells whose FNR is significantly
above 0.1 (bootstrap lower bound > 0.1):

| | one global threshold | one threshold per bin |
|---|---|---|
| `>50%` | 0.064 (0 %) | 0.097 (7 %) |
| `30-50%` | 0.078 (0 %) | 0.094 (4 %) |
| `<30%` | 0.101 (11 %) | 0.106 (14 %) |
| `no_hit` | **0.152 (96 %)** | **0.097 (11 %)** |

Over all test proteins the global threshold is fine: median FNR 0.096, range 0.086 to 0.119. Inside
the bins it is not - it over-covers the easy proteins and under-covers the ones without a relative,
exactly where the guarantee would matter. Per-bin (Mondrian) calibration brings every bin to the
target **on average**; that is what the guarantee promises, since it holds in expectation over
calibration draws, not in every single cell. The remaining 4-14 % of cells above target are the
expected spread of thresholds estimated from bins of 165 to 500 proteins, and they are not larger
where the global threshold failed. `<30%` sits about half a point above target with either method
(1.5 SE), which is where the global threshold happens to be right already. Isotonic scores give the
same table to within 0.004. With `bin_cov` the global break at `no_hit` is weaker (0.127) and the
per-bin repair the same (0.098).

*The cost* is redistribution, not inflation. Mean set size, `logreg`, global to per-bin:

| | `>50%` | `30-50%` | `<30%` | `no_hit` | all proteins |
|---|---|---|---|---|---|
| random | -37 % | -12 % | +12 % | +65 % | +0.6 % |
| identity | -27 % | -20 % | -24 % | +52 % | +1.1 % |
| time | -7 % | -10 % | -1 % | +28 % | +0.7 % |

## Corrections (5 December 2026)

A review of the first version found five faults. The table numbers above are after the fixes;
`tests/` holds a regression test for each.

1. **Calibration data used twice.** Calibrators were fitted on cal and conformal then chose its
   threshold on the same cal scores. That was the whole cause of what had been reported as an
   isotonic defect (test FNR 0.128 to 0.158 at a 0.10 target): isotonic maps every score region
   without a calibration positive to exactly 0, which in-sample catches no positive and on test 2-3 %.
   Out-of-fold, isotonic is as good as Platt (0.090 to 0.110), and every model's coverage moved closer
   to the target (`logreg`: mean deviation 0.0105 to 0.0059). Isotonic is no longer excluded.
2. **H2 compared different terms.** The cross-split ECE averaged over 125 terms in random and 45 in
   time. On common terms the time effect stands but is smaller (factor 2.1 instead of 2.6); the
   random-identity difference is no longer established, and the "underconfidence under identity
   shift" turned out to be the same slight underconfidence the random split has.
3. **H3 compared different terms.** Same fault between identity bins; the identity-split cliff at
   `no_hit` shrinks by a third once the terms are held fixed, and the gradient under real shift
   is weaker than first reported.
4. **Zero spread for the time split.** The common n was the time split's own size, so it got one
   draw. Now half that size.
5. **Conformal cells counted without care.** `raw` and `temperature` give identical FNR in 96 % of
   cells and were counted twice; degenerate `lambda = 0` cells counted as "guarantee holds"; and
   single-cell exceedances were read as violations, when the guarantee is about the mean.

## Figures

`scripts/09_figures.py` writes PDFs to `results/figures/`; `src/plotstyle.py` holds the style, so the
report and the slides cannot drift apart. Square panels, no grid, no legend (series are named beside
their own line), one accent colour for the thing a figure is about. The figures pick the controlled
metric when the table has it and print a warning on the panel when they had to fall back.

| | Shows | Hypothesis |
|---|---|---|
| F1 | Fmax over the three split families | H1 |
| F2 | `ece_common` over the three split families | H2 |
| F3 | signed gap, and where the sign flips | H2 |
| F4 | `ece_eqn_common` by identity bin, one panel per split family | H3 |
| F5 | conformal FNR per bin, global vs per-bin | H4 |
| F6 | set size per bin, global vs per-bin | H4 |
| F7 | risk-coverage: which signal to abstain on | extra |

F5 and F6 show `logreg` only: set sizes differ by a factor of four between models, so a line averaged
over them would describe nothing. F7: abstaining on the model's own confidence lowers the error of the
kept proteins most; the identity to the training set and the ensemble disagreement do much less.

## Known limits

- Aspect F only. Aspect P is "if time allows" in the proposal and has not been run.
- The conformal intervals cover the test draw, not the variance of the threshold over calibration
  draws; in bins of 165 proteins that is the larger term, and violations below roughly 12.5 % cannot
  be detected there. Cross-fitting makes the calibration scores exchangeable with test only
  approximately - each fold's calibrator is fitted on 80 % of cal.
- The time split has 14 terms common to all identity bins, so H3 there rests on few terms.
- The time split counts a missing annotation as "function absent", when it may only be unexamined.
