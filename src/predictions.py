"""Shared by the model scripts: saving scores in the format Person 3 reads (see MODELS.md)."""
import numpy as np
from sklearn.metrics import average_precision_score

from src.common import ROOT

PRED_DIR = ROOT / "results" / "predictions"
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def eval_parts(d):
    return [p for p in ("cal", "cal_iid", "test") if p in d]


def model_name(model, emb):
    """File name of a model: 'logreg' for ProtT5 (main), 'logreg-esm2' for ESM-2."""
    return model if emb == "prott5" else f"{model}-{emb}"


def save(split, aspect, model, d, scores):
    """scores: {"S_<part>": ..., "P_<part>": ..., optional "U_<part>": ...} for every evaluation part."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    # plain str arrays, so np.load works without allow_pickle
    extra = {"terms": d["terms"].go_id.to_numpy().astype(str), "n_train_pos": d["train"]["Y"].sum(0)}
    for p in eval_parts(d):
        for k in ("Y", "mask", "acc", "identity", "bin", "identity_cov", "bin_cov"):
            v = d[p][k]
            extra[f"{k}_{p}"] = v.astype(str) if v.dtype == object else v
    np.savez_compressed(PRED_DIR / f"{split}__{aspect}__{model}.npz",
                        **{k: v.astype(np.float32) for k, v in scores.items()}, **extra)


def quick_check(d, S, min_pos=30):
    """Mean AUPR on test over terms with >= min_pos test positives, masked pairs left out.
    Only a sanity check; the real evaluation is Person 3's."""
    Y, M = d["test"]["Y"], d["test"]["mask"].astype(bool)
    vals = [average_precision_score(Y[M[:, j], j], S[M[:, j], j])
            for j in range(Y.shape[1]) if Y[M[:, j], j].sum() >= min_pos]
    return float(np.mean(vals)), len(vals)
