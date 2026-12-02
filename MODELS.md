# Models (Person 2): what is trained and what the output looks like

For Person 3 (calibration, conformal, metrics). The data is described in [DATA.md](DATA.md).

## Run

```bash
python scripts/05_train_models.py --tune     # once: choose C on the training set (about 7 min)
python scripts/05_train_models.py            # all 7 MF splits, all 3 models (about 15 min)
python scripts/05_train_models.py --aspect P # the same for Biological Process
```

Embeddings are loaded with `src/features.py`: `load_embeddings(accessions)` returns a proteins x 1024 matrix.

## Models

| Name | What it is | Score `S` | Probability `P` |
|---|---|---|---|
| `logreg` | One logistic regression per GO term on standardized ProtT5 embeddings, L2 penalty | logit | sigmoid(logit) |
| `freq` | Share of training proteins with the term; the same for every protein | logit of the share | the share |
| `diamond` | Labels of the closest training protein (best DIAMOND bitscore among training proteins with labels in this aspect) | identity of that hit if it has the term, else 0 | same as `S`: **not a probability, calibrate it** |

- **C (regularization) = 0.01**, chosen by 3-fold cross-validation on the `random_s1` training set
  (mean AUPR over terms with >= 10 positives per fold: C=0.001: 0.414, **0.01: 0.477**, 0.1: 0.475, 1: 0.453).
  The same C is used for every split. Cal and test were not used.
- Terms with fewer than 5 training positives are not fitted; they get the `freq` score. This only happens
  in the time split, where training uses the old labels.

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

Once per file: `terms` (GO ids, same columns in every split) and `n_train_pos` (positives per term in training).

`results/quick_check_F.tsv` has a sanity check: mean AUPR on test over terms with >= 30 test positives.
It is not the evaluation.
