"""Load features, labels and splits for one split name."""
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


def load_split(cfg, split):
    """Return dict with X/Y/accessions for train, cal, test of one split.

    Time split: training labels come from the old snapshot, cal/test labels from the current one.
    Terms are restricted to those with >= 1 training positive (others cannot be learned).
    """
    proc, raw = cfg["paths"]["processed"], cfg["paths"]["raw"]
    prot = pd.read_csv(proc / "proteins.tsv", sep="\t")
    splits = pd.read_csv(proc / "splits.tsv", sep="\t").set_index("accession").loc[prot.accession]
    terms = pd.read_csv(proc / "terms.tsv", sep="\t")
    Y_cur = sp.load_npz(proc / "Y_current.npz").tocsr()
    Y_old = sp.load_npz(proc / "Y_old.npz").tocsr()

    with h5py.File(raw / "prott5_per_protein.h5", "r") as h5:
        X_all = np.stack([np.asarray(h5[a]) for a in prot.accession]).astype(np.float32)

    out = {"terms": terms}
    col = splits[f"split_{split}"].to_numpy()
    parts = [p for p in ("train", "cal", "cal_iid", "test") if (col == p).any()]
    for part in parts:
        idx = np.where(col == part)[0]
        Y = Y_old if (split == "time" and part == "train") else Y_cur
        out[part] = {"acc": prot.accession.to_numpy()[idx], "X": X_all[idx],
                     "Y": Y[idx].toarray().astype(np.int8)}
    keep = out["train"]["Y"].sum(0) > 0
    for part in parts:
        out[part]["Y"] = out[part]["Y"][:, keep]
    out["terms"] = terms[keep].reset_index(drop=True)
    out["eval_parts"] = [p for p in parts if p != "train"]
    return out
