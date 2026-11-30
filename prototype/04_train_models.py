"""Step 4: train per-term logistic regression + baselines on every split; save cal/test scores.

Each model writes results/predictions/<split>__<model>.npz with
  S_<part>         score used as input for recalibration (logit for LR/freq, raw score for DIAMOND)
  P_<part>         uncalibrated "probability" the model reports
  Y_<part>, acc_<part>, terms     (part = cal, test, and cal_iid for the identity split)
Usage: python scripts/04_train_models.py [split ...]   (default: all three)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config  # noqa: E402
from src.data import load_split  # noqa: E402

LR_C = 0.1  # fixed L2 strength on standardized embeddings; not tuned on cal (cal is for calibration)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_one(X, y):
    m = LogisticRegression(C=LR_C, max_iter=2000)
    m.fit(X, y)
    return m.coef_.ravel(), m.intercept_[0]


def logreg(d):
    sc = StandardScaler().fit(d["train"]["X"])
    Xtr = sc.transform(d["train"]["X"])
    params = Parallel(n_jobs=-1)(delayed(fit_one)(Xtr, d["train"]["Y"][:, j])
                                 for j in range(d["train"]["Y"].shape[1]))
    W = np.stack([w for w, _ in params], 1)
    b = np.array([b for _, b in params])
    out = {}
    for part in d["eval_parts"]:
        out[f"S_{part}"] = sc.transform(d[part]["X"]) @ W + b
        out[f"P_{part}"] = sigmoid(out[f"S_{part}"])
    return out


def frequency(d):
    prev = d["train"]["Y"].mean(0).clip(1e-6, 1 - 1e-6)
    out = {}
    for part in d["eval_parts"]:
        n = len(d[part]["acc"])
        out[f"P_{part}"] = np.tile(prev, (n, 1))
        out[f"S_{part}"] = np.log(out[f"P_{part}"] / (1 - out[f"P_{part}"]))
    return out


def diamond_best_hit(d, hits):
    """Transfer the labels of the best-bitscore training hit; score = its identity (0 if no hit)."""
    tr_index = {a: i for i, a in enumerate(d["train"]["acc"])}
    h = hits[hits.sseqid.isin(tr_index)].sort_values("bitscore", ascending=False)
    best = h.drop_duplicates("qseqid").set_index("qseqid")
    out = {}
    for part in d["eval_parts"]:
        S = np.zeros(d[part]["Y"].shape, dtype=np.float32)
        for i, a in enumerate(d[part]["acc"]):
            if a in best.index:
                S[i] = best.at[a, "pident"] * d["train"]["Y"][tr_index[best.at[a, "sseqid"]]]
        out[f"S_{part}"] = S
        out[f"P_{part}"] = S
    return out


def main():
    cfg = load_config()
    pred_dir = cfg["paths"]["results"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    hits = pd.read_csv(cfg["paths"]["processed"] / "hits.tsv", sep="\t")
    for split in sys.argv[1:] or ["random", "identity", "time"]:
        d = load_split(cfg, split)
        print(f"[{split}] train={len(d['train']['acc'])} cal={len(d['cal']['acc'])} "
              f"test={len(d['test']['acc'])} terms={len(d['terms'])}")
        for name, fn in [("freq", frequency), ("diamond", lambda d: diamond_best_hit(d, hits)), ("logreg", logreg)]:
            t0 = time.time()
            out = fn(d)
            extra = {f"{k}_{p}": d[p][k2] for p in d["eval_parts"] for k, k2 in (("Y", "Y"), ("acc", "acc"))}
            np.savez_compressed(pred_dir / f"{split}__{name}.npz", **out, **extra,
                                terms=d["terms"].go_id.to_numpy())
            print(f"  {name:8s} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
