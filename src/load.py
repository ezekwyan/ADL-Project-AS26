"""Load labels and splits for model training and evaluation (the interface for persons 2 and 3).

Example:
    from src.load import load_split
    d = load_split("identity_s1", aspect="F")
    d["train"]["acc"], d["train"]["Y"]          # accessions and 0/1 label matrix
    d["test"]["mask"]                           # 1 = count this (protein, term) pair
    d["test"]["bin"]                            # identity bin of the closest training protein
    d["terms"]                                  # GO terms (columns of Y)

Embeddings are not loaded here; look them up by accession (d[part]["acc"]).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.common import load_config

PARTS = ("train", "cal", "cal_iid", "test")


def load_split(split, aspect="F", cfg=None):
    """Return {"terms": DataFrame, part: {"acc", "Y", "mask", "identity", "bin", ...}} for one split.

    Rules built in:
      * Only proteins with at least one label in this aspect are returned
        (a protein without labels is "unknown", not "negative").
      * Time split: training labels come from the old release; cal/test labels from the
        current release, and pairs that were already known in the old release are masked out.
    """
    cfg = cfg or load_config()
    proc = cfg["paths"]["processed"]
    prot = pd.read_csv(proc / "proteins.tsv", sep="\t")
    splits = pd.read_csv(proc / "splits.tsv", sep="\t")
    assert (splits.accession.to_numpy() == prot.accession.to_numpy()).all()
    if split.startswith("time_") and split != f"time_{aspect}":
        raise ValueError(f"use split 'time_{aspect}' for aspect {aspect}")
    terms = pd.read_csv(proc / f"terms_{aspect}.tsv", sep="\t")
    Y_cur = sp.load_npz(proc / f"Y_{aspect}_current.npz").tocsr()
    Y_old = sp.load_npz(proc / f"Y_{aspect}_old.npz").tocsr()
    nearest = pd.read_csv(proc / "nearest.tsv", sep="\t")
    nearest = nearest[nearest.split == split].set_index("accession")
    is_time = split.startswith("time_")

    out = {"terms": terms}
    col = splits[split].to_numpy()
    for part in PARTS:
        Y = Y_old if (is_time and part == "train") else Y_cur
        idx = np.where((col == part) & (np.asarray(Y.sum(1)).ravel() > 0))[0]
        if len(idx) == 0:
            continue
        acc = prot.accession.to_numpy()[idx]
        d = {"acc": acc, "Y": Y[idx].toarray().astype(np.int8)}
        if is_time and part != "train":
            d["mask"] = 1 - Y_old[idx].toarray().astype(np.int8)
        else:
            d["mask"] = np.ones_like(d["Y"])
        if part != "train":
            near = nearest.reindex(acc)
            for c in ("nearest_train", "identity", "qcov", "bin", "identity_cov", "bin_cov"):
                d[c] = near[c].to_numpy()
        out[part] = d
    return out
