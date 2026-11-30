# Prototype: models and evaluation (not maintained)

A first quick version of the work of persons 2 and 3. It was used once to check that the
data pipeline works end to end. Use it as a starting point if it helps, or ignore it.

**It still expects the old data format** (`Y_current.npz`, split column `split_random`, MF only).
To use it, replace `data.py` with `src/load.py` from the data pipeline.

| File | Content |
|---|---|
| `04_train_models.py` | logistic regression per GO term, GO term frequency, DIAMOND best hit |
| `05_calibrate_evaluate.py` | temperature / Platt / isotonic scaling, metrics per identity bin, conformal risk control |
| `metrics.py` | Fmax, AUPR, per-term ECE (equal-mass bins), Brier, conformal risk control on the false negative rate |
| `calibration.py` | the calibrators, incl. an identity-aware Platt scaling for H4 |
