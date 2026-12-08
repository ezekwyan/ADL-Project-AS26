# Models (Person 2): what is trained and what the output looks like

For Person 3 (calibration, conformal, metrics). The data is described in [DATA.md](DATA.md).

## Run

```bash
python scripts/05_train_models.py --tune     # once: choose C on the training set (about 7 min)
python scripts/05_train_models.py            # all 7 MF splits: logreg, freq, diamond (about 15 min)
python scripts/07_train_mlp.py --tune         # once: choose the network settings (about 3 min, needs torch)
python scripts/07_train_mlp.py               # all 7 MF splits: mlp and ens5 (about 15 min on CPU)
```

Add `--aspect P` for Biological Process, `--emb esm2` for the ESM-2 embeddings (each needs its own `--tune`).
Embeddings are loaded with `src/features.py`: `load_embeddings(accessions, "prott5" | "esm2")`.
ESM-2 embeddings are computed on the ZHAW cluster with `scripts/06_esm2_embeddings.py` and `hpc/esm2.slurm`.

## Models

| Name | What it is | Score `S` | Probability `P` |
|---|---|---|---|
| `logreg` | One logistic regression per GO term on standardized ProtT5 embeddings, L2 penalty | logit | sigmoid(logit) |
| `freq` | Share of training proteins with the term; the same for every protein | logit of the share | the share |
| `diamond` | Labels of the closest training protein (best DIAMOND bitscore among training proteins with labels in this aspect) | identity of that hit if it has the term, else 0 | same as `S`: **not a probability, calibrate it** |
| `mlp` | One network for all terms: embedding → 1,024 hidden (ReLU, dropout 0.2) → one sigmoid output per term; binary cross-entropy; early stopping on 10% of train | logit | sigmoid(logit) |
| `ens5` | Deep ensemble: the same network trained 5 times (different random start and early-stopping slice); `mlp` is member 1 | logit of the mean probability | mean of the 5 probabilities |
| `logreg-esm2`, `mlp-esm2`, `ens5-esm2` | The same models on ESM-2 embeddings | as above | as above |

- **C (regularization) = 0.01**, chosen by 3-fold cross-validation on the `random_s1` training set
  (mean AUPR over terms with >= 10 positives per fold: C=0.001: 0.414, **0.01: 0.477**, 0.1: 0.475, 1: 0.453).
  The same C is used for every split. Cal and test were not used.
- Terms with fewer than 5 training positives are not fitted; they get the `freq` score. This only happens
  in the time split, where training uses the old labels (9 MF terms). The MLP trains all outputs anyway.
- **MLP settings**, chosen on an 80/20 split of the `random_s1` training set (mean AUPR on the 20%):
  hidden 512 or 1,024 × dropout 0.2 or 0.5 × weight decay 0 or 1e-4. All 8 lie between 0.533 and 0.548;
  the best is **hidden 1,024, dropout 0.2, weight decay 0**. Adam, learning rate 0.001, batch 128.
- **ESM-2** (1,280 numbers per protein; mean over residues, overlapping windows for the 1,705 proteins
  longer than 1,022 residues): tuned the same way, and the same settings won: C = 0.01
  (CV AUPR 0.475), MLP hidden 1,024, dropout 0.2, weight decay 0 (AUPR 0.530).

## Output

One file per split, aspect and model: `results/predictions/<split>__<aspect>__<model>.npz`,
e.g. `identity_s1__F__logreg.npz`. Load with `z = np.load(path)`.

For each evaluation part `p` (`cal`, `test`, and `cal_iid` in the identity splits):

| Key | Shape | Content |
|---|---|---|
| `S_p` | proteins x terms | raw score, the input for temperature / Platt / isotonic |
| `P_p` | proteins x terms | probability before recalibration |
| `Y_p` | proteins x terms | 0/1 labels |
| `mask_p` | proteins x terms | 1 = count this pair. **Time split: ignore pairs with 0** |
| `acc_p` | proteins | UniProt accessions |
| `identity_p`, `bin_p` | proteins | closest training protein, any coverage |
| `identity_cov_p`, `bin_cov_p` | proteins | closest training protein covering >= 50% of the query |
| `U_p` | proteins x terms | **`ens5` only:** standard deviation of the 5 member probabilities (how much they disagree). Use it as a second confidence signal, e.g. in risk-coverage curves next to the probability and the identity. |

Once per file: `terms` (GO ids, same columns in every split) and `n_train_pos` (positives per term in training).

`results/quick_check_F.tsv` has a sanity check: mean AUPR on test over terms with >= 30 test positives.
It is not the evaluation.
