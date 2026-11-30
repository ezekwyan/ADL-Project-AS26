# Data pipeline: what I did, where to find it, what we still need to agree on

For Person 2 (models) and Person 3 (calibration, metrics). Details are in [DATA.md](DATA.md).

## 1. What I did and why

| What | Why |
|---|---|
| Labels from GOA with evidence codes EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC (no IEA, no NOT) | As in our README. This is the CAFA set: only reliable annotations. |
| Removed "protein binding" (GO:0005515) | Almost every protein has it, and it says little about function. |
| Propagated labels up the GO graph | A protein with a specific term also has all the more general terms. |
| Kept GO terms with >= 50 positive proteins: **327 MF, 1,282 BP** | Rare terms cannot be learned or evaluated. |
| **Random split** and **identity split**, 3 seeds each | Three seeds let us show how much the results vary. |
| Identity split: whole MMseqs2 clusters (30% identity) go to one side | Close relatives are never in train and test at the same time. |
| **Leakage filter:** about 200 cal/test proteins per seed removed | Clustering misses some close pairs. Same idea as Graber et al. |
| Random and identity splits have the **same training size** (~7,330) | Otherwise a drop in accuracy could just come from less training data. |
| **`cal_iid`** in the identity split | For H4: calibrate the same model on a train-like set (`cal_iid`) and on a test-like set (`cal`), then compare. |
| **Time split** per aspect: train on labels from 2024-12, test on proteins that got new labels since | A realistic test: predict functions that were found later. |
| Time split counts **only new (protein, term) pairs** | Pairs already known in 2024 would make the test too easy. |
| For each cal/test protein: **closest training protein** and its identity bin | For H3: is calibration worse for proteins far from the training set? |

## 2. Where to find what

**Getting the data (once):**
1. Download `processed_<date>.zip` from the newest `data-...` release on the
   [Releases page](https://github.com/ezekwyan/ADL-Project-AS26/releases).
2. Unzip it into the project folder itself (the folder with `config.yaml`). The files then land in
   `data/processed/`. On Windows, "Extract All" adds an extra folder: remove it from the path.
3. Run `python scripts/01_download.py` to get the embeddings (about 150 MB into `data/raw/`).

The full steps and a quick check are in the [README](README.md#get-the-data).

| You need | Where |
|---|---|
| Labels, splits, masks, identity bins in one call | `src/load.py` → `load_split(split, aspect)` |
| Embeddings | `data/raw/prott5_per_protein.h5` (key = UniProt accession, 1024 numbers per protein). Code example in the README. |
| All processed data | `data/processed/` (from the release zip) |
| Positives per GO term in each split part | `data/processed/term_counts_F.tsv`, `term_counts_P.tsv` |
| Closest training protein (also for the DIAMOND baseline) | `data/processed/nearest.tsv` (column `nearest_train`); all hits in `hits.tsv` |
| Versions and checksums of the downloads | `data/processed/manifest.json` |
| Counts for the report | `label_stats.txt`, `split_stats.txt` |
| Settings | `config.yaml` |
| A first quick version of models + evaluation (optional) | branch `prototype-eval` (still uses the old data format) |

Split names: `random_s1..s3`, `identity_s1..s3`, `time_F`, `time_P`. Aspects: `F` (Molecular Function), `P` (Biological Process).

```python
from src.load import load_split
d = load_split("identity_s1", aspect="F")
d["train"]["acc"], d["train"]["Y"]    # accessions, 0/1 labels (proteins x terms)
d["test"]["mask"]                      # 1 = count this pair, 0 = ignore
d["test"]["bin"]                       # >50%, 30-50%, <30%, no_hit
```

## 3. Please keep in mind

- **Always use `load_split`** (or copy its rules). It already:
  - leaves out proteins without labels in that aspect (missing label = unknown, not "no"),
  - uses the old labels for training in the time split,
  - gives the `mask` for the time split. **Metrics must ignore pairs with mask = 0.**
- **Do not use `excluded` or `unused` proteins.** They were removed on purpose.
- **Cal is only for calibration.** Please do not tune model settings on cal or test; use train
  (e.g. cross-validation).
- **Pick GO terms for metrics with `term_counts_*.tsv`** (e.g. >= 30 test positives). The time split has
  fewer such terms (MF: 45, BP: 100).
- **The time split has a bigger training set** (MF: 8,429). Mention this when comparing splits.
- **1,705 proteins are longer than 1,022 residues** (the ESM-2 limit).
- Some negatives are real functions nobody has tested yet. This is a known limit, worst in the time split.

## 4. What we still need to agree on

| Topic | Who | Question |
|---|---|---|
| Embedding source | Person 2 + me | Our README says STRING ProtT5, the pipeline uses the UniProt ProtT5 file. If we use STRING or ESM-2, I add the file to `embedding_files` in `config.yaml` and rebuild, so all models use the same proteins. |
| Identity measure for H3 | Person 3 + me | `bin` (best hit, any length) or `bin_cov` (best hit covering >= 50% of the protein)? Many hits above 50% only share one domain. |
| Seeds in the report | all | Mean ± standard deviation over the 3 seeds? |
| MF and BP | all | Both are ready. Start with MF, add BP if time allows? |

If something is unclear or you need another file, tell me (Person 1).
