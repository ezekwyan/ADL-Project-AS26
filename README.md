# ADL-Project-AS26
Protein function models give confidence scores, but can we trust them? We train our own simple classifiers on protein embeddings and check if "80% sure" really means right 80% of the time, especially for proteins unlike the training data. If confidence breaks down, we test whether known fixes help.

We predict GO terms (Molecular Function and Biological Process) for human proteins from protein
language model embeddings (ProtT5, and ESM-2 as a check). The harder test sets are new proteins
(time split) and proteins that are far from the training set (sequence-identity split).

## Results in short

| Hypothesis | Result |
|---|---|
| **H1** Accuracy falls as the test set gets harder | **Confirmed.** Ensemble Fmax (MF) 0.62 random, 0.59 identity, 0.35 time; BP 0.49 / 0.46 / 0.16. |
| **H2** Calibration degrades under shift | **Confirmed for the time split:** the calibration error doubles (BP: almost triples) and the models turn overconfident. Proteins without close relatives barely change it in MF; in BP they make it somewhat worse. |
| **H3** Calibration worsens with distance to the training set | **Only in the random split** (MF). Under real shift the gradient largely disappears; in BP it does not hold. |
| **H4** Recalibration and conformal prediction repair it | Per-term recalibration (Platt) removes about 30 % of the calibration error; temperature scaling does almost nothing. Conformal prediction keeps "miss at most 10 % of true functions" on average but misses 15 % for proteins without relatives; one threshold per identity bin restores 10 % at about 1 % larger sets. |
| **Extra** Does the ensemble know what it does not know? | **No.** The five networks' disagreement (epistemic uncertainty) is about 3 % of the total and does not rise under shift or for unfamiliar proteins. |

ESM-2 embeddings give the same conclusions. Details and all numbers: [EVALUATION.md](EVALUATION.md);
what is new compared to the literature: [RELATED_WORK.md](RELATED_WORK.md).

## Key figures

Molecular Function, ProtT5 models. F1, F3 and F4 are the final colour versions from [`plots/`](plots/).
All figures, also for Biological Process, are in the zips in `outputs/`.

**The test sets.** The identity split has far fewer close relatives in training (10 % vs 28 % above
50 % identity) and more proteins without any (37 % vs 27 %). The time split looks like the random
split here: it is hard because the biology is new, not because the sequences are.

<img src="outputs/figures/D3_identity_bins.png" width="560">

**H1 and H2.** Accuracy falls as the test gets harder (left). On familiar proteins the models are
almost exactly calibrated; on new biology they turn overconfident (right; DIAMOND is a baseline
whose score is not a probability).

<img src="plots/F1_fmax.png" width="360"> <img src="plots/F3_overconfidence.png" width="360">

**H3.** Calibration error per identity bin, with the same number of proteins and the same terms in
every bin. In the random split the learned models get slowly worse as the closest training protein
gets less similar. In the identity split the error stays flat and rises only a little for proteins
without relatives. In the time split it is higher everywhere and does not follow the identity bins:
it rises up to the <30 % bin and falls again for proteins without relatives.

<img src="plots/F4_identity_bins.png" width="760">

**H4.** With one conformal threshold for all proteins (grey), the share of missed functions grows
to about 15 % for proteins without relatives; one threshold per identity bin (red) keeps every bin
at the 10 % target.

<img src="outputs/figures/F5_conformal_coverage.png" width="760">

**The ensemble does not notice the shift.** In the time split the calibration error more than
doubles, while the disagreement of the five networks stays flat (left), and it is lowest for the
most unfamiliar proteins (right).

<img src="outputs/figures/F8_epistemic.png" width="760">

## Documents

| File | Content |
|---|---|
| [DATA.md](DATA.md), [Explanation.md](Explanation.md) | Labels, splits, file formats; the data decisions and why |
| [MODELS.md](MODELS.md) | The models, chosen settings, the prediction file format |
| [EVALUATION.md](EVALUATION.md) | Metrics, calibrators, conformal prediction, all results, known limits |
| [RELATED_WORK.md](RELATED_WORK.md) | Related work and what this project adds |
| [PROBLEMS_AND_FURTHER_WORK.md](PROBLEMS_AND_FURTHER_WORK.md) | Problems we ran into, and what to do next |
| `outputs/ADL_evaluation_outputs_EN_2026-12-08.zip` | Result figures F1-F8 (PDF and PNG) and result tables, with a README |
| `outputs/ADL_data_figures_2026-12-08.zip` | Data figures D1-D4 (PDF and PNG) and the numbers behind them, with a README |
| `outputs/figures/` | PNG copies of D3, F5 and F8 shown in this README, and of F1 and F3 (same as in `plots/`) |
| [`plots/`](plots/) | Final colour versions of F1, F3 and F4 (PNG and PDF), built with `scripts/12_figures_colour.R` |

## Setup

1. Make a Python environment. Keep it outside OneDrive, otherwise OneDrive syncs thousands of files.
   ```bash
   python -m venv C:/Users/<you>/.venvs/adl-go
   C:/Users/<you>/.venvs/adl-go/Scripts/python -m pip install -r requirements.txt
   ```
2. Only needed if you want to rebuild the splits yourself (step 3):
   - MMseqs2: https://mmseqs.com/latest/mmseqs-win64.zip (Windows) or `conda install -c bioconda mmseqs2`
   - DIAMOND: https://github.com/bbuchfink/diamond/releases

   Put both on your PATH, or set the environment variables `ADL_MMSEQS` and `ADL_DIAMOND`
   to the full path of the program.

## Get the data

You do **not** need to rebuild the data. Do this once:

1. **Labels and splits:** go to the
   [Releases page](https://github.com/ezekwyan/ADL-Project-AS26/releases) and download
   `processed_<date>.zip` from the newest `data-...` release.
2. **Unzip it into the project folder itself** (the folder with `config.yaml`).
   The zip already contains the path `data/processed/`.
   Careful on Windows: "Extract All" suggests a new folder named after the zip. Remove that part
   of the path, otherwise the files end up in `processed_<date>/data/processed/`.
3. **Embeddings and raw files:** run `python scripts/01_download.py`.
   It downloads about 150 MB into `data/raw/` (a few minutes). The embeddings are
   `data/raw/prott5_per_protein.h5`.
4. **Check** that it works:
   ```bash
   python -c "from src.load import load_split; d = load_split('random_s1'); print(len(d['train']['acc']), 'training proteins')"
   ```
   This should print about 6,000 training proteins.

When the data changes, there will be a new release with a new date. Use the newest one.

**Full rebuild** (only Person 1, or if you change `config.yaml`): run the steps below.
It takes about 10 minutes on a laptop and needs MMseqs2 and DIAMOND.

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_download.py` | Downloads proteins, embeddings, GO annotations (now and 2024-12) and the GO graph. Writes `data/raw/manifest.json` with versions and checksums. |
| 2 | `scripts/02_build_labels.py` | Keeps reliable annotations, propagates them up the GO graph, builds the label matrices. |
| 3 | `scripts/03_make_splits.py` | Clusters the sequences, makes the random, identity and time splits, finds the closest training protein for every test protein. |
| 4 | `scripts/04_package_data.py` | Packs `data/processed/` into one zip file for the team. |

All settings are in `config.yaml`. The file format is described in [DATA.md](DATA.md).

## Models, evaluation and figures (steps 5 to 12)

| Step | Script | What it does | Details |
|---|---|---|---|
| 5 | `scripts/05_train_models.py` | Logistic regression per GO term, and the baselines `freq` (term frequency) and `diamond` (labels of the closest training protein) | [MODELS.md](MODELS.md) |
| 6 | `scripts/06_esm2_embeddings.py` | ESM-2 650M embeddings (GPU; run on the ZHAW cluster with `hpc/esm2.slurm`) | [MODELS.md](MODELS.md) |
| 7 | `scripts/07_train_mlp.py` | Multi-label MLP and a deep ensemble of 5 MLPs (`ens5`) | [MODELS.md](MODELS.md) |
| 8 | `scripts/08_calibrate_evaluate.py` | Calibrators, metrics, conformal prediction, risk-coverage curves | [EVALUATION.md](EVALUATION.md) |
| 9 | `scripts/09_figures.py` | Result figures F1-F7 | [EVALUATION.md](EVALUATION.md) |
| 10 | `scripts/10_uncertainty.py` | Aleatoric vs epistemic uncertainty of the ensemble, figure F8 | [EVALUATION.md](EVALUATION.md) |
| 11 | `scripts/11_data_figures.py` | Data figures D1-D4 (label balance, labels per protein, identity bins, what is new in the time split) | below |
| 12 | `scripts/12_figures_colour.R` | Final colour versions of F1, F3 and F4 for the presentation (R, writes to `plots/`) | [plots/README.md](plots/README.md) |

Run for Molecular Function (add `--aspect P` for Biological Process):

```bash
# models: once with --tune to choose the settings, then without (add --emb esm2 for ESM-2)
python scripts/05_train_models.py --tune && python scripts/05_train_models.py
python scripts/07_train_mlp.py --tune && python scripts/07_train_mlp.py

# evaluation and figures
M="freq diamond logreg mlp ens5 logreg-esm2 mlp-esm2 ens5-esm2"
python scripts/08_calibrate_evaluate.py --boot --models $M
python scripts/09_figures.py
python scripts/10_uncertainty.py
python scripts/11_data_figures.py

# colour figures (R >= 4.1 with ggplot2, dplyr, readr, patchwork, ragg, scales),
# from the result tables in the evaluation zip
unzip outputs/ADL_evaluation_outputs_EN_2026-12-08.zip -d outputs/
Rscript scripts/12_figures_colour.R outputs/ADL_evaluation_outputs_EN_2026-12-08/tables plots
```

Steps 5 and 7 take about 15 minutes each on a laptop; step 8 about 1.5 hours for MF and 5-6 for BP.
On the cluster, `hpc/evaluate.slurm` runs step 8 as one job per split and model, and
`scripts/08_merge.py` joins the pieces (see [EVALUATION.md](EVALUATION.md)).
Step 11 needs only the data, not the models, and takes seconds.

Everything is written to `results/`, which is not in git: `results/predictions/` (model scores),
`results/*.csv` (metrics) and `results/figures/` (PDF, and PNG for the data figures).
The final figures and tables of our run are in the zips in `outputs/`.

Tests: `pytest tests/`.

## Using the data in your code

```python
from src.load import load_split

d = load_split("identity_s1", aspect="F")   # aspect F = Molecular Function, P = Biological Process
X_train_ids = d["train"]["acc"]              # UniProt accessions -> look up the embeddings
Y_train     = d["train"]["Y"]                # 0/1 matrix, proteins x GO terms
Y_test      = d["test"]["Y"]
mask_test   = d["test"]["mask"]              # 1 = count this pair in the evaluation
bins_test   = d["test"]["bin"]               # identity of the closest training protein
```

Embeddings are stored by UniProt accession:

```python
import h5py
import numpy as np

with h5py.File("data/raw/prott5_per_protein.h5", "r") as h5:
    X_train = np.stack([h5[a][:] for a in d["train"]["acc"]])   # shape: proteins x 1024
```

## Team

- Person 1: data download, GO propagation, the three splits (steps 1-4, DATA.md, Explanation.md)
- Person 2: models and baselines, ESM-2 embeddings on the cluster, data figures, related work
  (steps 5-7 and 11, MODELS.md, RELATED_WORK.md)
- Person 3: calibration, conformal prediction, metrics, uncertainty analysis and result figures,
  including the colour figures in `plots/` (steps 8-10 and 12, EVALUATION.md)
