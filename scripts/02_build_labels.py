"""Step 2: build GO label matrices (propagated up the GO graph) for each aspect.

For each aspect A (F = Molecular Function, P = Biological Process) this writes to data/processed/:
  terms_A.tsv           the GO terms we keep (column j of the matrices below)
  Y_A_current.npz       protein x term matrix, current GOA release   (1 = annotated)
  Y_A_old.npz           protein x term matrix, old GOA release (used for the time split)
Shared files:
  proteins.tsv          one row per protein (row i of every matrix)
  sequences.fasta       sequences of these proteins (input for MMseqs2 and DIAMOND)
  label_stats.txt       counts for the report
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config  # noqa: E402
from src.go import ROOTS, Ontology, read_gaf  # noqa: E402

ASPECT_NAMES = {"F": "Molecular Function", "P": "Biological Process", "C": "Cellular Component"}


def read_fasta(path):
    seqs, acc, buf = {}, None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if acc:
                    seqs[acc] = "".join(buf)
                acc, buf = line[1:].split("|")[1], []
            else:
                buf.append(line.strip())
    if acc:
        seqs[acc] = "".join(buf)
    return seqs


def annotations(gaf, onto, onto_current, lab, aspect, universe, log):
    """Filtered, propagated annotations {accession: set of GO ids} for one aspect.

    Propagation uses the ontology that belongs to the GAF release (`onto`).
    Afterwards ids are mapped to the current ontology, so old and new labels share columns.
    """
    drop = set(lab["drop_terms"])
    direct = defaultdict(set)
    n_rows = n_unknown = 0
    for acc, go in read_gaf(gaf, lab["evidence_codes"], [aspect]):
        n_rows += 1
        if acc not in universe:
            continue
        go = onto.primary(go)
        if go is None:
            n_unknown += 1
            continue
        if go not in drop:
            direct[acc].add(go)
    log.append(f"  {gaf.name} [{aspect}]: {n_rows} annotation rows, "
               f"{n_unknown} with obsolete/unknown GO id, {len(direct)} proteins")
    result = {}
    for acc, terms in direct.items():
        terms = onto.propagate(terms) - drop
        if lab["drop_roots"]:
            terms -= ROOTS
        terms = {onto_current.primary(t) for t in terms} - {None}
        if terms:
            result[acc] = terms
    return result


def to_matrix(ann, proteins, term_index):
    rows, cols = [], []
    for i, acc in enumerate(proteins):
        for t in ann.get(acc, ()):
            if t in term_index:
                rows.append(i)
                cols.append(term_index[t])
    return sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                         shape=(len(proteins), len(term_index)))


def main():
    cfg = load_config()
    raw, out = cfg["paths"]["raw"], cfg["paths"]["processed"]
    lab = cfg["labels"]
    log = [f"evidence codes: {lab['evidence_codes']}",
           f"aspects: {lab['aspects']}, removed terms: {lab['drop_terms']}, min positives: {lab['min_positives']}"]

    seqs = read_fasta(raw / "human_reviewed.fasta")
    universe = set(seqs)
    for f in lab["embedding_files"]:
        with h5py.File(raw / f, "r") as h5:
            keys = set(h5.keys())
        log.append(f"{f}: {len(universe - keys)} reviewed proteins have no embedding (removed)")
        universe &= keys
    log.append(f"reviewed proteins: {len(seqs)}, with all embeddings: {len(universe)}")

    onto_cur = Ontology(raw / "go-basic_current.obo")
    onto_old = Ontology(raw / "go-basic_old.obo")
    log.append(f"GO ontology: current {onto_cur.version}, old {onto_old.version}")

    per_aspect = {}
    for a in lab["aspects"]:
        cur = annotations(raw / "goa_human_current.gaf.gz", onto_cur, onto_cur, lab, a, universe, log)
        old = annotations(raw / "goa_human_old.gaf.gz", onto_old, onto_cur, lab, a, universe, log)
        counts = Counter(t for ts in cur.values() for t in ts)
        terms = sorted(t for t, c in counts.items() if c >= lab["min_positives"])
        per_aspect[a] = (cur, old, terms)

    # Rows: every protein with at least one kept term in any aspect and in either release.
    keep = set()
    for cur, old, terms in per_aspect.values():
        ts = set(terms)
        keep |= {p for ann in (cur, old) for p, t in ann.items() if t & ts}
    proteins = sorted(keep)
    prot = pd.DataFrame({"accession": proteins, "length": [len(seqs[p]) for p in proteins]})

    for a, (cur, old, terms) in per_aspect.items():
        idx = {t: j for j, t in enumerate(terms)}
        Y_cur, Y_old = to_matrix(cur, proteins, idx), to_matrix(old, proteins, idx)
        sp.save_npz(out / f"Y_{a}_current.npz", Y_cur)
        sp.save_npz(out / f"Y_{a}_old.npz", Y_old)
        pd.DataFrame({"go_id": terms, "name": [onto_cur.name[t] for t in terms], "aspect": a,
                      "n_pos_current": np.asarray(Y_cur.sum(0)).ravel(),
                      "n_pos_old": np.asarray(Y_old.sum(0)).ravel()}
                     ).to_csv(out / f"terms_{a}.tsv", sep="\t", index=False)
        n_cur, n_old = np.asarray(Y_cur.sum(1)).ravel(), np.asarray(Y_old.sum(1)).ravel()
        prot[f"n_{a}_current"], prot[f"n_{a}_old"] = n_cur, n_old
        new = Y_cur - Y_cur.multiply(Y_old)                     # pairs added since the old release
        gained = np.asarray(new.sum(1)).ravel() > 0
        log += [f"\n[{a}] {ASPECT_NAMES[a]}",
                f"  GO terms kept: {len(terms)}",
                f"  proteins with labels: current {int((n_cur > 0).sum())}, old {int((n_old > 0).sum())}",
                f"  label density (current): {Y_cur.nnz / max(1, (n_cur > 0).sum() * len(terms)):.4f}",
                f"  new (protein, term) pairs since old release: {new.nnz}",
                f"  time split: no-knowledge proteins (no label then, labels now): {int(((n_old == 0) & (n_cur > 0)).sum())}",
                f"  time split: limited-knowledge proteins (labels then, new labels now): {int(((n_old > 0) & gained).sum())}"]

    prot.to_csv(out / "proteins.tsv", sep="\t", index=False)
    with open(out / "sequences.fasta", "w", encoding="utf-8") as fh:
        for p in proteins:
            fh.write(f">{p}\n{seqs[p]}\n")
    log.insert(3, f"proteins in the dataset (any aspect, either release): {len(proteins)}")
    log.append(f"\nproteins longer than 1022 residues (ESM-2 limit): {int((prot.length > 1022).sum())}")
    (out / "label_stats.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
