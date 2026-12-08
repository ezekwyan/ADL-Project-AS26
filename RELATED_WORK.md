# Related work

Where our project sits, which ideas we took from whom, and what we add. Grouped by the part of the
project they belong to; the first sentence of each section is the short version for the slides.

## Protein function prediction and how it is benchmarked

GO-term prediction from sequence is an established task with a shared benchmark (CAFA); we use its
evidence codes, its Fmax metric and its idea of testing on annotations that appear later.

- **Radivojac et al. 2013**, *A large-scale evaluation of computational protein function prediction*,
  Nature Methods 10: 221-227 (CAFA1); **Jiang et al. 2016**, Genome Biology 17: 184 (CAFA2);
  **Zhou et al. 2019**, Genome Biology 20: 244 (CAFA3). Predict now, evaluate on annotations added
  months later. Our time split is the same design, our accuracy metric is the CAFA Fmax. CAFA also
  separates "no-knowledge" proteins (no annotation before) from "limited-knowledge" ones; our time
  split contains both (figure D4).
- **Kulmanov & Hoehndorf 2020**, *DeepGOPlus: improved protein function prediction from sequence*,
  Bioinformatics 36: 422-429. A CNN combined with a DIAMOND similarity score; showed that plain
  sequence similarity is a hard baseline. Our `diamond` baseline follows the same idea.
  **Kulmanov & Hoehndorf 2024**, *Protein function prediction as approximate semantic entailment*
  (DeepGO-SE), Nature Machine Intelligence 6: 220-228, puts a language model under the GO structure.
- **You et al. 2019**, *NetGO*, Nucleic Acids Research 47: W379-W387, and its later versions (NetGO 3.0
  adds language-model embeddings). Among the strongest CAFA methods; it combines many sources, where
  we deliberately use one embedding and simple heads.
- **Littmann et al. 2021**, *Embeddings from deep learning transfer GO annotations beyond homology*,
  Scientific Reports 11: 1160. GO annotation by nearest neighbour in embedding space; embeddings carry
  function where sequence similarity is low. That is why our models work on embeddings and why we
  test them by identity bin.
These papers report **accuracy**. They do not ask whether the scores are calibrated, or whether a
confidence threshold keeps its promise for proteins without a close relative.

## Protein language models (our input features)

We do not train a language model; we use two published ones as fixed feature extractors.

- **Elnaggar et al. 2022**, *ProtTrans*, IEEE TPAMI 44: 7112-7127. ProtT5-XL-U50, 1,024 numbers per
  protein, as distributed by UniProt.
- **Lin et al. 2023**, *Evolutionary-scale prediction of atomic-level protein structure with a
  language model*, Science 379: 1123-1130. ESM-2 650M, 1,280 numbers per protein, computed on the
  ZHAW HPC.

## Calibration and uncertainty of neural networks

Neural networks are often miscalibrated, calibration measured on in-distribution data says little
about calibration under shift, and ensembles are the standard way to estimate what a model does not
know.

- **Guo et al. 2017**, *On calibration of modern neural networks*, ICML. Temperature scaling, which
  fixes most of the miscalibration of image classifiers. In our sparse multi-label problem it does
  almost nothing (fitted temperature 0.99-1.07).
- **Platt 1999** (Platt scaling) and **Zadrozny & Elkan 2002**, KDD (isotonic regression); we fit both
  per GO term.
- **Naeini et al. 2015**, AAAI (expected calibration error); **Nixon et al. 2019**, *Measuring
  calibration in deep learning*, CVPR Workshops (equal-mass bins); **Roelofs et al. 2022**,
  *Mitigating bias in calibration error estimation*, AISTATS. The ECE is biased upwards at small n,
  which is why we compare it only at a fixed n and on the same GO terms.
- **Ovadia et al. 2019**, *Can you trust your model's uncertainty? Evaluating predictive uncertainty
  under dataset shift*, NeurIPS. Calibration degrades with shift; deep ensembles hold up best. The
  closest study in design, but on images and text.
- **Lakshminarayanan et al. 2017**, *Simple and scalable predictive uncertainty estimation using deep
  ensembles*, NeurIPS. Our `ens5`.
- **Kendall & Gal 2017**, *What uncertainties do we need in Bayesian deep learning for computer
  vision?*, NeurIPS, and **Depeweg et al. 2018**, *Decomposition of uncertainty in Bayesian deep
  learning*, ICML. Aleatoric vs epistemic uncertainty and how to split an ensemble's uncertainty
  into the two. Our variance split (EVALUATION.md, F8) is the same idea.
- **Greenman et al. 2025**, *Benchmarking uncertainty quantification for protein engineering*, PLOS
  Computational Biology. Uncertainty methods on protein fitness data under shift, including
  language-model embeddings: most become worse calibrated out of domain. Same question as ours, but
  for fitness regression, not function annotation.

## Conformal prediction and abstaining

Conformal methods give a guarantee on average over all test proteins; the open question is whether it
also holds for the proteins that matter.

- **Vovk et al. 2005**, *Algorithmic Learning in a Random World*, Springer, and **Vovk 2012**,
  *Conditional validity of inductive conformal predictors*, ACML. "Mondrian" conformal prediction: one
  threshold per group, so the guarantee holds inside each group. Our per-bin threshold is exactly
  this, with the identity bins as groups.
- **Angelopoulos et al. 2024**, *Conformal risk control*, ICLR. Conformal guarantees for any bounded
  loss; we control the false negative rate of the predicted GO-term set.
- **Ding, Luo & Luo 2024**, *Leveraging conformal prediction to annotate enzyme function space with
  limited false positives* (CPEC), PLOS Computational Biology. Conformal control of false discoveries
  for enzyme (EC number) annotation, a multi-label task like ours.
- **Boger et al. 2025**, *Functional protein mining with conformal guarantees*, Nature Communications.
  Conformal guarantees for protein *search*: a returned set of hits shares the query's function with
  a guaranteed error rate.
- **Geifman & El-Yaniv 2017**, *Selective classification for deep neural networks*, NeurIPS.
  Risk-coverage curves; our F7.

## Data tools

- **Steinegger & Söding 2017**, *MMseqs2*, Nature Biotechnology 35: 1026-1028. Clustering for the
  identity split.
- **Buchfink et al. 2021**, *Sensitive protein alignments at tree-of-life scale using DIAMOND*,
  Nature Methods 18: 366-368. Closest training protein (identity bins) and the `diamond` baseline.

## Train-test leakage

- **Graber et al. 2025**, *Resolving data bias improves generalization in binding affinity
  prediction*, Nature Machine Intelligence 7: 1713-1725. In protein-ligand binding data (PDBbind),
  close to 600 training complexes are nearly identical to complexes in the standard test set;
  removing the leakage (PDBbind CleanSplit) made state-of-the-art models clearly worse. Not about
  protein function, but the idea behind our identity split and leakage filter: keep close
  relatives out of the test set, or the model looks better than it is.

## What we add

None of our methods is new; each is taken from the papers above. What we add is the question and the
combination, on protein function:

1. **Calibration of GO-term predictors under two kinds of shift.** Function-prediction papers report
   accuracy; calibration-under-shift papers use images, text or protein fitness. We measure both
   kinds of shift (unfamiliar sequence, new biology) with the comparison controlled for sample size
   and GO terms, and find they behave differently: new biology makes the models overconfident,
   unfamiliar sequence barely moves them (MF).
2. **A conformal guarantee for GO-term sets, checked per identity bin.** CPEC and Boger et al. give
   conformal guarantees for enzyme classes and protein search on average. We show that the average
   guarantee hides a failure exactly for proteins without a close relative (FNR 0.15 instead of 0.10),
   and that Mondrian thresholds per identity bin repair it at about 1 % larger sets.
3. **The ensemble does not see its own epistemic uncertainty.** On a frozen embedding, ProtT5 or
   ESM-2, the five members barely disagree and disagree *less* on unfamiliar proteins and new
   biology; the repair in point 2 works only because it uses the distance to training from outside.

Limits: one organism (human), simple heads on frozen embeddings, a course-sized study. These are
findings to test on CAFA-scale data, not a new method.
