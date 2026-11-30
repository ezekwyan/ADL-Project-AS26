# Data: files, splits and decisions

This file describes what is in `data/processed/` and why it was built this way.
The numbers are from the run on 2026-11-30 (see `label_stats.txt` and `split_stats.txt`).

## Sources

| What | Source | Version |
|---|---|---|
| Proteins | UniProt human reference proteome (UP000005640), reviewed (Swiss-Prot) | release in `manifest.json` |
| Embeddings | UniProt ProtT5 per-protein embeddings (1024 numbers per protein) | release in `manifest.json` |
| GO annotations, now | EBI GOA `goa_human.gaf.gz` | 2026-11-04 |
| GO annotations, old | EBI GOA release 226 | 2024-12-21 |
| GO graph, now | `go-basic.obo` | 2026-07-26 |
| GO graph, old | `go-basic.obo` | 2024-10-27 |

The GO graph versions named in the GAF files (2024-12-15 and 2026-10-23) are not archived.
We use the closest available versions. Only 5 to 9 annotations per file point to an unknown GO term.

## Labels

- **Evidence codes:** EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC (the CAFA set). No IEA.
- Annotations with a **NOT** qualifier are removed.
- **"protein binding" (GO:0005515) is removed.** It comes mostly from IPI and says little about function.
- **Propagation:** a protein annotated with a term also gets all its parent terms (is_a and part_of edges).
  Old annotations are propagated with the old GO graph, current ones with the current graph.
- The root terms are removed, because every protein has them.
- **Kept GO terms:** at least 50 positive proteins in the current release.
  This gives 327 Molecular Function (MF) terms and 1,282 Biological Process (BP) terms.
- **Missing label = unknown, not "no".** Proteins without any label in an aspect are left out for that
  aspect. Some negatives are real functions that nobody has tested yet.

## Files

| File | Content |
|---|---|
| `proteins.tsv` | One row per protein (13,351). Row `i` here = row `i` in every matrix. Columns: accession, length, number of labels per aspect and release. |
| `terms_F.tsv`, `terms_P.tsv` | GO terms per aspect. Row `j` here = column `j` in the matrices. |
| `Y_F_current.npz`, `Y_P_current.npz` | Labels from the current release (sparse 0/1 matrix, `scipy.sparse.load_npz`). |
| `Y_F_old.npz`, `Y_P_old.npz` | Labels from the old release (used to train in the time split). |
| `splits.tsv` | One column per split; values explained below. |
| `nearest.tsv` | For every cal/test protein in every split: the closest training protein and its identity. |
| `term_counts_F.tsv`, `term_counts_P.tsv` | Positive proteins per GO term in every split part. Use it to pick terms with enough test positives. |
| `sequences.fasta` | Sequences of all 13,351 proteins. |
| `clusters.tsv` | MMseqs2 clusters (representative, member). |
| `hits.tsv` | DIAMOND all-vs-all hits (for the DIAMOND baseline). |
| `manifest.json` | Download URLs, dates, checksums and versions. |

**Easiest way to load everything:** `src/load.py` (see README). It applies the rules below for you.

## Splits

Every split has a **train**, **cal** (calibration) and **test** part.

| Column | How it is made |
|---|---|
| `random_s1`, `_s2`, `_s3` | Proteins are shuffled and split 70 / 15 / 15. Three seeds. |
| `identity_s1`, `_s2`, `_s3` | Sequences are clustered with MMseqs2 (30% identity, 80% coverage). Whole clusters go to train, cal or test, so close relatives are never on both sides. Same seeds. |
| `time_F`, `time_P` | Train = proteins with labels in the old release (2024-12). Cal/test = proteins that got new labels since then, split 50/50 at random. One column per aspect, because "new" depends on the aspect. |

Values in `splits.tsv`:

| Value | Meaning |
|---|---|
| `train`, `cal`, `test` | the part the protein belongs to |
| `cal_iid` | identity split only: a second calibration set taken **at random from the training clusters**. Used for H4: we calibrate the same model once on `cal_iid` (similar to train) and once on `cal` (as different from train as the test set) and compare. |
| `excluded` | identity split only: cal/test protein removed by the leakage filter (see below) |
| `unused` | random split only: left out so that the training set has the same size as in the identity split |
| `none` | the protein has no labels for this split |

### Decisions on the splits

- **Same training size.** Random and identity splits with the same seed have the same number of training
  proteins (about 7,330). Otherwise a drop in accuracy could just come from having less training data.
  The time split has more (8,429 for MF), because it uses all old labels.
- **Leakage filter.** Clustering does not catch every close pair. We remove cal/test proteins from the
  identity split if they still have a training protein with at least 30% identity over at least 80% of
  both sequences (about 200 to 240 proteins per seed). This is the same idea as the filtering in Graber et al.
- **Time split evaluates only new pairs.** Cal/test contains two kinds of proteins:
  - *no-knowledge*: no label in the old release (MF: 823, BP: 503)
  - *limited-knowledge*: some labels in the old release and new ones since (MF: 1,789, BP: 3,650).
    These proteins are **not** used for training.

  For both kinds, a (protein, term) pair that was already known in the old release is **not counted**.
  `load_split` gives this as `mask` (1 = count, 0 = ignore). For the random and identity splits the mask
  is all ones.

## Closest training protein (for H3)

For every cal/test protein we search all training proteins of that split with DIAMOND
(ultra-sensitive, e-value < 0.001) and take the best hit (highest bitscore).

| Column in `nearest.tsv` | Meaning |
|---|---|
| `identity`, `bin` | identity of the best hit, any length. Bins: `>50%`, `30-50%`, `<30%`, `no_hit` |
| `qcov`, `tcov` | how much of the query / the training protein the alignment covers |
| `identity_cov`, `bin_cov` | the same, but only hits that cover at least 50% of the query. A short shared domain then does not count as a close relative. |

Many hits above 50% identity cover only a part of the protein (one domain). That is why we give both
measures. Please decide together with Person 3 which one is the main measure in the report.

Test proteins per bin (seed 1, `bin`):

| Split | >50% | 30-50% | <30% | no hit |
|---|---|---|---|---|
| random_s1 | 574 | 651 | 249 | 527 |
| identity_s1 | 188 | 622 | 368 | 646 |
| time_F | 351 | 469 | 187 | 299 |

## Known limits

- Missing annotations are treated as negatives in the evaluation, but some are untested real functions.
  This is worst for the time split.
- The embedding file decides which proteins are in the data (90 reviewed proteins have no ProtT5
  embedding). If we add another embedding source (STRING, ESM-2), add the file to
  `labels.embedding_files` in `config.yaml` and rebuild, so that all models use the same proteins.
- 1,705 proteins are longer than 1,022 residues (the ESM-2 limit).
