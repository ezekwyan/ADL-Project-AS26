# Problems and further work

For the "problems" and "further work" parts of the presentation. The first section is the short
version for the slides; the details follow.

## For the slides

**Problems**
- ESM-2 embeddings did not exist for our proteins: we computed them on the ZHAW GPU cluster.
- The evaluation was slow (hours per run on a laptop): we moved it to the cluster as parallel jobs.
- The labels are incomplete: a missing GO term can be an untested function, not a wrong one.
- Few GO terms have enough test examples, so calibration had to be compared on a common set of
  terms at a fixed sample size.

**Further work**
- An uncertainty method that notices unfamiliar proteins (distance-aware), since the ensemble does not.
- Recalibrate for new biology, and conformal methods that hold under shift.
- Fine-tune the language model and check whether calibration gets better or worse.
- Treat missing labels explicitly, keep predictions consistent with the GO tree, and scale up.

## Problems we ran into

| Problem | What we did | What remains |
|---|---|---|
| **ESM-2 embeddings were not available.** UniProt distributes ProtT5 embeddings, not ESM-2. ESM-2 reads at most 1,022 residues, and 1,705 of our proteins (13 %) are longer. | Computed them ourselves on one A100 GPU of the ZHAW cluster (3.8 minutes; an estimated 10-15 hours on a laptop). Long proteins were cut into overlapping windows and averaged. | ESM-2 is slightly weaker on long proteins in one identity split (about 200 proteins, one seed): a hint, not tested further. |
| **Large output files.** 112 prediction files (2 aspects x 7 splits x 8 models): 433 MB for MF, 1.9 GB for BP. | Kept out of git; shared as zips. Final figures and tables go into `outputs/`. | Rerunning from scratch needs the models to be retrained or the zips. |
| **Slow evaluation.** Every calibrator is fitted per GO term and per cross-validation fold, and the error bars need 200 bootstrap draws, all on one CPU core: about 1.5 hours for MF and 5-6 for BP on a laptop. | `hpc/evaluate.slurm` runs one cluster job per split and model; all runs finish in under an hour. | |
| **Missing labels count as "no".** A 0 in the label matrix means "not shown", not "absent". | Reported as a limit. In the time split, pairs already known before are masked out, so only new knowledge is scored. | It makes every model look somewhat worse and could bias calibration, most of all in the time split and for BP. |
| **Few terms with enough examples.** Only 125 of 327 MF terms have at least 30 test positives in the random split, and 45 in the time split. Calibration error is also biased upwards at small sample sizes. | Splits are compared at the same sample size and on the 33 terms all splits can evaluate; identity bins likewise. | The time split rests on few terms (14 common to all identity bins). |
| **Two ways to define "close relative".** With or without requiring the hit to cover half of the protein (`bin` vs `bin_cov`). | `bin` is the main measure, `bin_cov` the robustness check; the conclusions hold with both. | |
| **Predictions can contradict the GO tree.** In about half of the proteins at least one child term gets a clearly higher score than its parent. | Kept as the model produces them, since that is what we evaluate; reported as a limit. | See further work. |
| **Time split: one seed, larger training set.** There is only one "past" release, and it trains on more proteins than the other splits. | Bootstrap intervals instead of seed spread. | |

## Further work

New directions only; ESM-2, Biological Process and the aleatoric/epistemic split are done
(EVALUATION.md).

1. **Uncertainty that notices unfamiliar proteins.** Our ensemble's disagreement does not rise for
   new biology or distant proteins, because all members share the frozen embedding. Candidates: a
   distance to the training set in embedding space (nearest neighbours, a density estimate), or
   distance-aware models such as SNGP or DUQ. Test whether they can replace the external sequence
   identity in the per-bin conformal threshold.
2. **More diverse ensembles.** Members on different embeddings (ProtT5 and ESM-2 mixed), on
   bootstrap samples, or with fine-tuned language models, so that they can actually disagree. Store
   the member probabilities to compute the entropy / mutual-information split as well.
3. **Recalibrate for new biology.** The time split makes the models overconfident, and calibration
   fitted on older data does not see it coming. Recalibrate on recent annotations, or with weighted
   conformal prediction that corrects for the shift (Tibshirani et al. 2019).
4. **Fine-tune the language model** (e.g. with LoRA) instead of freezing it, and check whether higher
   accuracy comes with worse calibration, as often reported for neural networks.
5. **Respect the GO tree.** Make predictions consistent (a parent at least as likely as its
   children), and build conformal sets that are closed under the hierarchy. Measure what this does
   to calibration.
6. **Handle missing labels.** Positive-unlabelled learning, or re-evaluating against a later
   release to see how many "false positives" became true.
7. **Group-conditional guarantees beyond identity.** The guarantee could also fail for other groups,
   e.g. proteins with no annotation at all before versus proteins that gain an extra one, or rare
   versus common GO terms.
8. **Scale up and compare.** Cellular Component (the third GO aspect), more organisms, several past
   releases for the time split, the CAFA benchmark, and strong published predictors (DeepGOPlus,
   DeepGO-SE, NetGO) instead of our simple heads.
