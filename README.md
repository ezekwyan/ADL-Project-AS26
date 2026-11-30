# ADL-Project-AS26
Protein function models give confidence scores, but can we trust them? We train our own simple classifiers on protein embeddings and check if "80% sure" really means right 80% of the time, especially for proteins unlike the training data. If confidence breaks down, we test whether known fixes help.

We predict GO terms for human proteins from protein language model embeddings (ProtT5).
The harder test sets are new proteins (time split) and proteins that are far from the
training set (sequence-identity split).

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

**Easy way:** unzip the shared file `processed_<date>.zip` in the project folder.
The files land in `data/processed/`. To get the embeddings, run `python scripts/01_download.py`.

**Full rebuild:** run the steps below. It takes about 10 minutes on a laptop.

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_download.py` | Downloads proteins, embeddings, GO annotations (now and 2024-12) and the GO graph. Writes `data/raw/manifest.json` with versions and checksums. |
| 2 | `scripts/02_build_labels.py` | Keeps reliable annotations, propagates them up the GO graph, builds the label matrices. |
| 3 | `scripts/03_make_splits.py` | Clusters the sequences, makes the random, identity and time splits, finds the closest training protein for every test protein. |
| 4 | `scripts/04_package_data.py` | Packs `data/processed/` into one zip file for the team. |

All settings are in `config.yaml`. The file format is described in [DATA.md](DATA.md).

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

## Team

- Person 1: data download, GO propagation, the three splits (this pipeline)
- Person 2: embeddings, logistic regression, baselines, optional extras
- Person 3: calibration fixes, conformal prediction, metrics and figures
