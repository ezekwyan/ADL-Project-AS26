# Evaluation (Person 3): calibration, conformal prediction, metrics and figures

Takes the model scores from [MODELS.md](MODELS.md) and answers H1 to H4. The data and the splits
are described in [DATA.md](DATA.md). The scores are Person 2's prediction files
(`predictions_MF_2026-12-03.zip`, `predictions_BP_2026-12-03.zip`, unpacked into
`results/predictions/`). Numbers in the main sections are aspect F (Molecular Function) with the
ProtT5 models, from `results/metrics_F.csv` and `results/conformal_F.csv`; ESM-2 and aspect P
(Biological Process) have their own sections below. "random" and "identity" are means over the
three seeds of that split family.

## Run

```bash
M="freq diamond logreg mlp ens5 logreg-esm2 mlp-esm2 ens5-esm2"
python scripts/08_calibrate_evaluate.py --boot --models $M                    # MF, all 8 models
python scripts/08_calibrate_evaluate.py --boot --models $M --measure bin_cov --suffix _cov   # robustness
python scripts/08_calibrate_evaluate.py --boot --models $M --aspect P         # BP
python scripts/09_figures.py [--aspect P] [--suffix _cov]                     # F1 to F7 into results/figures/
python scripts/10_uncertainty.py [--aspect P] [--model ens5-esm2]             # aleatoric vs epistemic, F8
```

(In zsh write `${=M}` instead of `$M`.) On a laptop MF takes about 1.5 h per run and BP five to six.
On the ZHAW HPC every split x model is one array task, and all four runs finish in under an hour:

```bash
sbatch --array=0-55 --export=ALL,ASPECT=P hpc/evaluate.slurm          # then: python scripts/08_merge.py --aspect P
sbatch --array=0-55 --export=ALL,ASPECT=P,MEASURE=bin_cov,SUFFIX=_cov hpc/evaluate.slurm   # 08_merge.py --aspect P --suffix _cov
```

The common n and the common terms are computed over all seven splits in every task, so the pieces
are the same as one full run. `--splits identity_s1 --models logreg` narrows it down while
developing. Tests: `pytest tests/`. The figures are tagged by run: `F1_fmax.pdf` (MF),
`F1_fmax_P.pdf` (BP), `F1_fmax_cov.pdf`, `F1_fmax_P_cov.pdf`.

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
(`lambda = 0`, flagged `degenerate`; the set is every term and the FNR trivially 0 - 66 cells
for the ProtT5 models, 63 of them `diamond` with `raw` scores; none with Platt), and the `freq` baseline, which gives every protein the same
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
| `ens5` | 0.618 | 0.587 | 0.347 |
| `logreg` | 0.607 | 0.574 | 0.346 |
| `mlp` | 0.608 | 0.573 | 0.340 |
| `diamond` | 0.565 | 0.482 | 0.325 |
| `freq` | 0.264 | 0.268 | 0.110 |

The frequency baseline falls with the rest, so the splits are genuinely harder, not merely different.
Macro-AUPR orders them the same way (`ens5` 0.520 / 0.474 / 0.431).

**H2 - calibration degrades under time shift, and turns overconfident. Identity shift: no clear effect.**

`ece_common`, raw scores, n = 653, 33 terms; within-split SD 0.0011 to 0.0019, seed-to-seed SD 0.0002
to 0.0014:

| | random | identity | time | overconf, time |
|---|---|---|---|---|
| `ens5` | 0.0183 | 0.0190 | 0.0417 | +0.0179 |
| `logreg` | 0.0195 | 0.0207 | 0.0404 | +0.0169 |
| `mlp` | 0.0208 | 0.0217 | 0.0415 | +0.0157 |
| `diamond` | 0.0657 | 0.0736 | 0.0481 | -0.0372 |
| `freq` | 0.0263 | 0.0278 | 0.0514 | +0.0279 |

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
| `logreg` | 0.034 / 0.035 / 0.041 / 0.043 | 0.048 / 0.047 / 0.045 / 0.052 | 0.070 / 0.084 / 0.096 / 0.084 |
| `ens5` | 0.031 / 0.032 / 0.038 / 0.038 | 0.042 / 0.043 / 0.041 / 0.047 | 0.073 / 0.087 / 0.100 / 0.085 |
| `diamond` | 0.058 / 0.072 / 0.089 / 0.098 | 0.091 / 0.101 / 0.095 / 0.121 | 0.068 / 0.073 / 0.088 / 0.089 |
| `freq` | 0.052 / 0.050 / 0.059 / 0.050 | | |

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
with Platt is the exception (+11 %). This was expected to fail and did not.

*The guarantee.* Conformal risk control on the FNR at alpha = 0.1, Platt scores, 7 splits x 4 models
(`freq` and degenerate cells excluded). Mean FNR, and the share of cells whose FNR is significantly
above 0.1 (bootstrap lower bound > 0.1):

| | one global threshold | one threshold per bin |
|---|---|---|
| `>50%` | 0.064 (0 %) | 0.097 (7 %) |
| `30-50%` | 0.078 (0 %) | 0.094 (0 %) |
| `<30%` | 0.101 (11 %) | 0.106 (18 %) |
| `no_hit` | **0.152 (96 %)** | **0.097 (11 %)** |

Over all test proteins the global threshold is fine: median FNR 0.099, range 0.089 to 0.113. Inside
the bins it is not - it over-covers the easy proteins and under-covers the ones without a relative,
exactly where the guarantee would matter. Per-bin (Mondrian) calibration brings every bin to the
target **on average**; that is what the guarantee promises, since it holds in expectation over
calibration draws, not in every single cell. The remaining 0-18 % of cells above target are the
expected spread of thresholds estimated from bins of 165 to 500 proteins, and they are not larger
where the global threshold failed. `<30%` sits about half a point above target with either method
(1.5 SE), which is where the global threshold happens to be right already. Isotonic scores give the
same table to within 0.004. With `bin_cov` the global break at `no_hit` is weaker (0.127) and the
per-bin repair the same (0.098).

*The cost* is redistribution, not inflation. Mean set size, `logreg`, global to per-bin:

| | `>50%` | `30-50%` | `<30%` | `no_hit` | all proteins |
|---|---|---|---|---|---|
| random | -37 % | -12 % | +12 % | +65 % | +0.6 % |
| identity | -27 % | -20 % | -24 % | +52 % | +1.0 % |
| time | -7 % | -10 % | -1 % | +28 % | +0.7 % |

## Aleatoric and epistemic uncertainty (extra)

Does the ensemble know what it does not know? `ens5` is a deep ensemble, the standard way to
estimate epistemic uncertainty. For a 0/1 label the law of total variance splits its predictive
variance exactly, per (protein, term) pair:

    p(1 - p)  =  mean_i p_i(1 - p_i)  +  var_i p_i
    total        aleatoric               epistemic (the five members disagree)

`P` is the members' mean and `U` their standard deviation (ddof = 0), so no member probabilities are
needed (`src/metrics.py: uncertainty_decomposition`, `scripts/10_uncertainty.py`,
`results/uncertainty_F.csv`). Test proteins, counted pairs, raw scores.

**The epistemic part is small and does not react to shift.** It is 3.3 % of the predictive variance
in the random split, 3.4 % in the identity split and 3.5 % in the time split. Its mean is the same in
all three (relative to random: 1.00, 1.03, 0.99), while the calibration error of the same model on
the same 33 terms rises by a factor of 2.3 in the time split (`ece_common`, `ens5`, raw).

**It does not rise with distance to training either, it falls.** By identity bin (`>50%` to
`no_hit`, x 10^-4): random 5.1 / 4.3 / 3.9 / 3.9, identity 5.3 / 4.8 / 4.3 / 4.2, time
4.8 / 4.3 / 4.1 / 4.2. `bin_cov` shows no rise either. Per protein, the disagreement correlates
*positively* with identity (Spearman +0.11 to +0.18 in random and identity, +0.02 in time), and it
separates `no_hit` from `>50%` proteins worse than chance (AUC 0.36 to 0.49): unfamiliar proteins
get *less* disagreement. One minus the largest predicted probability does better (AUC 0.53 to 0.65).

**Likely reason.** The five members share the frozen ProtT5 embedding and the architecture; they
differ only in their random start and early-stopping slice. Their spread measures how the small head
could have been fitted, not how far the embedding of a new protein is from anything seen. Far from
training, all five extrapolate the same way. And the variance is bounded by p(1 - p): close proteins
get more functions with mid-range probabilities, so there is more room to disagree. The disagreement
tracks how many functions are in play, not how unfamiliar the protein is.

**How it connects to H2 to H4.** The overconfidence in the time split (H2) is epistemic uncertainty
the model does not report. It is why ensemble disagreement is a weak signal to abstain on (F7), and
why the conformal repair in H4 needs the distance to the training set from outside: the model's own
uncertainty does not carry it. The aleatoric part (97 % of the predicted variance) is the model's
estimate of label noise; the real label noise here includes the missing annotations (Known limits),
which no decomposition of the model's output can see.

The same holds with ESM-2 and is stronger in BP, where the disagreement *falls* in the time split
(to 0.57 of random) while the calibration error nearly triples - see the next two sections.

Limits: `ens5` and `ens5-esm2` only, the models with members. The variance split is the same idea as the entropy /
mutual-information split from the course; the latter needs the member probabilities, which are not
stored.

## ESM-2 embeddings (robustness)

Person 2 trained `logreg`, `mlp` and `ens5` a second time on ESM-2 (650M) embeddings. Same splits,
same evaluation, MF:

| | Fmax random / identity / time | `ece_common` random / identity / time | overconf, time |
|---|---|---|---|
| `ens5` | 0.618 / 0.587 / 0.347 | 0.0183 / 0.0190 / 0.0417 | +0.0179 |
| `ens5-esm2` | 0.609 / 0.579 / 0.360 | 0.0178 / 0.0200 / 0.0383 | +0.0151 |
| `logreg` | 0.607 / 0.574 / 0.346 | 0.0195 / 0.0207 / 0.0404 | +0.0169 |
| `logreg-esm2` | 0.610 / 0.576 / 0.345 | 0.0192 / 0.0208 / 0.0393 | +0.0162 |
| `mlp` | 0.608 / 0.573 / 0.340 | 0.0208 / 0.0217 / 0.0415 | +0.0157 |
| `mlp-esm2` | 0.594 / 0.564 / 0.344 | 0.0227 / 0.0234 / 0.0408 | +0.0131 |

**Every conclusion holds with the other embedding.** Accuracy is within 0.015, the time split doubles
the ECE and turns the models overconfident, H3 shows the same random-split gradient
(`logreg-esm2` 0.033 / 0.035 / 0.042 / 0.043) that goes under real shift, Platt removes the same
share of the ECE, and the calibrators transfer (Platt within 4 %). The conformal table is nearly the same:
global `no_hit` 0.147 (95 % of cells significant), per-bin 0.096 (0 %); per-bin set size +0.7 to
+2.4 % overall. The ensemble's disagreement does not see the shift either (relative to random
1.00 / 0.99 / 0.98; 3.7 to 4.2 % of the predictive variance), and falls with distance to training.
So the F8 finding is not a property of ProtT5: an ensemble of heads on any frozen embedding shares
its blind spot.

## Biological Process (aspect P)

Same pipeline on BP: 1,282 terms instead of 327, cross-split comparison at n = 826 on the 97 terms
with >= 30 test positives in all seven splits, identity bins on 160 (random), 118 (identity) and 30
(time) common terms. ProtT5 models; ESM-2 gives the same picture throughout.

| | Fmax random / identity / time | `ece_common` random / identity / time | overconf, time |
|---|---|---|---|
| `ens5` | 0.487 / 0.463 / 0.160 | 0.0275 / 0.0305 / 0.0796 | +0.070 |
| `logreg` | 0.483 / 0.452 / 0.161 | 0.0323 / 0.0396 / 0.0845 | +0.074 |
| `mlp` | 0.478 / 0.456 / 0.153 | 0.0327 / 0.0355 / 0.0862 | +0.077 |
| `diamond` | 0.409 / 0.323 / 0.118 | 0.1183 / 0.1281 / 0.0564 | -0.014 |
| `freq` | 0.324 / 0.321 / 0.092 | 0.0299 / 0.0305 / 0.1085 | +0.100 |

- **H1 holds, more steeply:** the time split costs two thirds of the accuracy.
- **H2 holds, more strongly:** the time split multiplies the ECE by 2.6 to 2.9 and the overconfidence
  is four times that of MF. Unlike MF, the identity split is also measurably worse than random
  (+8 to +23 %, two to five seed SDs): in BP the identity shift does move calibration.
- **H3 does not hold in BP.** In the random split the learned models are flat across the bins
  (`ens5` 0.041 / 0.041 / 0.042 / 0.040); only `diamond` rises (0.083 to 0.108). In the identity
  split the closest bin is the worst, and in the time split the ECE *falls* with distance
  (`ens5` 0.160 / 0.149 / 0.127 / 0.119). A plausible reason: a biological process depends more on context than a
  molecular function does, so sequence distance says less about how wrong the model is.
- **H4 holds, with a smaller break.** Global threshold at `no_hit`: FNR 0.121, significant in 86 % of
  cells; per-bin 0.102 (11 %). But the per-bin thresholds sit slightly above target in the other
  bins too (0.101 to 0.106, up to 29 % of cells significant), so the repair is less clean than in MF.
  The set-size cost is +1.2 to +2.6 % overall. With `bin_cov` the global break is 0.113 (79 %).
- **Calibrators:** Platt again best (`ens5` 0.0226 raw, 0.0129 Platt). Temperature helps a little
  here (0.0194), the identity feature again adds nothing, and the calibrators transfer (within 2 %
  for Platt).
- **The ensemble's blind spot is sharper:** its disagreement in the time split is 0.57 of the random
  split's (`ens5-esm2` 0.67) while the ECE is 2.9 times larger - it becomes *more* certain where it
  is most wrong. And abstaining on the model's own confidence, the best signal everywhere in MF, is
  the worst of the three in the BP time split (F7_P): overconfidence ranks the wrong proteins first.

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
report and the slides cannot drift apart. Square panels, no grid, one accent colour for the thing a
figure is about. F1 to F4 give each model a colour (ggplot2's default hue palette), a marker and a
legend; the two baselines (frequency, DIAMOND) are dashed. `scripts/12_figures_colour.R` draws the
same F1, F3 and F4 in R, for `plots/`. The figures pick the controlled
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
| F8 | ensemble disagreement over splits and identity bins, next to the calibration error | extra |

F5 and F6 show `logreg` only: set sizes differ by a factor of four between models, so a line averaged
over them would describe nothing. F7: abstaining on the model's own confidence lowers the error of the
kept proteins most; the identity to the training set and the ensemble disagreement do much less.

The same figures exist for BP (`_P`) and for the `bin_cov` runs (`_cov`, `_P_cov`), and F8 for
`ens5-esm2`. F1 to F4 carry no title (the slides give it); the title of F7 states the MF result, in
the other runs it is descriptive, because the BP result differs (see above). F1 to F7 show the
ProtT5 models.

## Known limits

- BP and ESM-2 are reported in their own sections; the main text and the figures F1 to F7 are MF with
  ProtT5. The H3 conclusion differs between the aspects.
- The conformal intervals cover the test draw, not the variance of the threshold over calibration
  draws; in bins of 165 proteins that is the larger term, and violations below roughly 12.5 % cannot
  be detected there. Cross-fitting makes the calibration scores exchangeable with test only
  approximately - each fold's calibrator is fitted on 80 % of cal.
- The time split has 14 terms common to all identity bins, so H3 there rests on few terms.
- The time split counts a missing annotation as "function absent", when it may only be unexamined.
