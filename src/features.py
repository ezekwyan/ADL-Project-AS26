"""Protein embeddings, looked up by UniProt accession.

Example:
    from src.features import load_embeddings
    X = load_embeddings(d["train"]["acc"])      # proteins x 1024, float32
"""
from functools import lru_cache

import h5py
import numpy as np

from src.common import load_config

EMBEDDING_FILES = {"prott5": "prott5_per_protein.h5",   # 1024 numbers, from UniProt
                   "esm2": "esm2_per_protein.h5"}       # 1280 numbers, scripts/06_esm2_embeddings.py


@lru_cache(maxsize=None)
def _all_embeddings(name):
    """Read the whole file once (about 80 MB for ProtT5) and keep it in memory."""
    path = load_config()["paths"]["raw"] / EMBEDDING_FILES[name]
    with h5py.File(path, "r") as h5:
        keys = list(h5.keys())
        X = np.stack([h5[k][:] for k in keys]).astype(np.float32)
    return {k: i for i, k in enumerate(keys)}, X


def load_embeddings(accessions, name="prott5"):
    index, X = _all_embeddings(name)
    missing = [a for a in accessions if a not in index]
    if missing:
        raise KeyError(f"{len(missing)} proteins have no {name} embedding, e.g. {missing[:3]}")
    return X[[index[a] for a in accessions]]
