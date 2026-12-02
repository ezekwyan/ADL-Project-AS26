"""Step 5 (Person 2): train logistic regression and the two baselines, save their scores for Person 3.

Models
  logreg   one logistic regression per GO term on the embeddings (standardized)
  freq     GO term frequency in the training set (same score for every protein)
  diamond  labels of the closest training protein (DIAMOND, best bitscore), score = its identity

Output: results/predictions/<split>__<aspect>__<model>.npz (format in MODELS.md).
With --emb esm2 the model is saved as 'logreg-esm2'. freq and diamond do not use embeddings,
so they are only run once.

Usage
  python scripts/05_train_models.py --tune                  # choose C by cross-validation on train
  python scripts/05_train_models.py                         # all splits, aspect F, all models
  python scripts/05_train_models.py --splits random_s1 time_F --models logreg
  python scripts/05_train_models.py --emb esm2 --tune ; python scripts/05_train_models.py --emb esm2 --models logreg
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config  # noqa: E402
from src.features import load_embeddings  # noqa: E402
from src.load import load_split  # noqa: E402
from src.predictions import eval_parts, logit, model_name, quick_check, save, sigmoid  # noqa: E402

ALL_SPLITS = ["random_s1", "random_s2", "random_s3",
              "identity_s1", "identity_s2", "identity_s3", "time_{aspect}"]
C_FILE = ROOT / "results" / "logreg_C.json"
C_GRID = [0.001, 0.01, 0.1, 1.0]
MIN_TRAIN_POS = 5   # terms with fewer training positives get the frequency score instead of a fit


def c_key(aspect, emb):
    return aspect if emb == "prott5" else f"{aspect}_{emb}"


# ---------- logistic regression ----------
def fit_term(X, y, C):
    m = LogisticRegression(C=C, max_iter=3000)
    m.fit(X, y)
    return m.coef_.ravel().astype(np.float32), float(m.intercept_[0])


def fit_logreg(X, Y, C):
    """One model per column of Y. Returns weights (features x terms) and biases (terms)."""
    prior = logit(Y.mean(0))
    fit = np.where(Y.sum(0) >= MIN_TRAIN_POS)[0]
    params = Parallel(n_jobs=-1)(delayed(fit_term)(X, Y[:, j], C) for j in fit)
    W = np.zeros((X.shape[1], Y.shape[1]), dtype=np.float32)
    b = prior.astype(np.float32)                       # unfitted terms: frequency score
    for j, (w, c) in zip(fit, params):
        W[:, j], b[j] = w, c
    return W, b


def logreg(d, X, C):
    scaler = StandardScaler().fit(X["train"])
    W, b = fit_logreg(scaler.transform(X["train"]), d["train"]["Y"], C)
    out = {}
    for p in eval_parts(d):
        out[f"S_{p}"] = scaler.transform(X[p]) @ W + b
        out[f"P_{p}"] = sigmoid(out[f"S_{p}"])
    return out


def tune_C(split, aspect, emb, n_folds=3, min_pos=10):
    """Choose C by cross-validation on the training set only (cal and test stay untouched).
    Score: mean AUPR over terms with >= min_pos positives in the held-out fold."""
    d = load_split(split, aspect)
    X, Y = load_embeddings(d["train"]["acc"], emb), d["train"]["Y"]
    scores = {C: [] for C in C_GRID}
    for k, (tr, va) in enumerate(KFold(n_folds, shuffle=True, random_state=0).split(X)):
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
        terms = np.where((Y[va].sum(0) >= min_pos) & (Y[tr].sum(0) >= MIN_TRAIN_POS))[0]
        for C in C_GRID:
            t0 = time.time()
            W, b = fit_logreg(Xtr, Y[tr][:, terms], C)
            S = Xva @ W + b
            aupr = np.mean([average_precision_score(Y[va][:, j], S[:, i]) for i, j in enumerate(terms)])
            scores[C].append(aupr)
            print(f"  fold {k + 1}  C={C:<6} AUPR={aupr:.3f}  ({len(terms)} terms, {time.time() - t0:.0f}s)")
    mean = {C: float(np.mean(v)) for C, v in scores.items()}
    best = max(mean, key=mean.get)
    print(f"mean AUPR per C: {mean}\nbest C = {best}")
    return best, mean


# ---------- baselines ----------
def frequency(d):
    s = logit(d["train"]["Y"].mean(0))
    out = {}
    for p in eval_parts(d):
        n = len(d[p]["acc"])
        out[f"S_{p}"], out[f"P_{p}"] = np.tile(s, (n, 1)), np.tile(sigmoid(s), (n, 1))
    return out


def diamond(d, hits):
    """Copy the labels of the best-bitscore training protein that has labels in this aspect.
    Score for term j = identity of that hit if it has term j, else 0 (also 0 if there is no hit).
    The identity is not a probability; Person 3 calibrates it like the other scores."""
    row = {a: i for i, a in enumerate(d["train"]["acc"])}
    best = (hits[hits.sseqid.isin(row)].sort_values("bitscore", ascending=False)
            .drop_duplicates("qseqid").set_index("qseqid"))
    out = {}
    for p in eval_parts(d):
        S = np.zeros(d[p]["Y"].shape, dtype=np.float32)
        for i, a in enumerate(d[p]["acc"]):
            if a in best.index:
                S[i] = best.at[a, "pident"] * d["train"]["Y"][row[best.at[a, "sseqid"]]]
        out[f"S_{p}"], out[f"P_{p}"] = S, S
    return out


# ---------- driver ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F", choices=["F", "P"])
    ap.add_argument("--emb", default="prott5", choices=["prott5", "esm2"])
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--models", nargs="*", default=["freq", "diamond", "logreg"])
    ap.add_argument("--tune", action="store_true", help="choose C on random_s1 train and save it")
    args = ap.parse_args()
    cfg = load_config()
    key = c_key(args.aspect, args.emb)

    if args.tune:
        best, mean = tune_C("random_s1", args.aspect, args.emb)
        C_FILE.parent.mkdir(parents=True, exist_ok=True)
        saved = json.loads(C_FILE.read_text()) if C_FILE.exists() else {}
        saved[key] = {"C": best, "cv_mean_aupr": mean, "tuned_on": "random_s1 train, 3-fold CV"}
        C_FILE.write_text(json.dumps(saved, indent=2))
        print(f"wrote {C_FILE}")
        return

    C = None
    if "logreg" in args.models:
        saved = json.loads(C_FILE.read_text()) if C_FILE.exists() else {}
        if key not in saved:
            sys.exit(f"run with --tune first (chooses C on the training set for {key})")
        C = saved[key]["C"]
    hits = pd.read_csv(cfg["paths"]["processed"] / "hits.tsv", sep="\t")
    summary = []
    for split in args.splits or [s.format(aspect=args.aspect) for s in ALL_SPLITS]:
        d = load_split(split, args.aspect)
        parts = ["train", *eval_parts(d)]
        print(f"[{split} {args.aspect}] " + ", ".join(f"{p}={len(d[p]['acc'])}" for p in parts))
        X = {p: load_embeddings(d[p]["acc"], args.emb) for p in parts} if "logreg" in args.models else None
        for model in args.models:
            t0 = time.time()
            scores = {"freq": lambda: frequency(d), "diamond": lambda: diamond(d, hits),
                      "logreg": lambda: logreg(d, X, C)}[model]()
            name = model_name(model, args.emb) if model == "logreg" else model
            save(split, args.aspect, name, d, scores)
            aupr, n = quick_check(d, scores["S_test"])
            summary.append({"split": split, "model": name, "test_mean_aupr": round(aupr, 3), "n_terms": n})
            print(f"  {name:12s} test mean AUPR {aupr:.3f} over {n} terms  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(summary)
    out = ROOT / "results" / f"quick_check_{args.aspect}_{'_'.join(df.model.unique())}.tsv"
    df.to_csv(out, sep="\t", index=False)
    print("\n" + df.pivot(index="split", columns="model", values="test_mean_aupr").to_string())


if __name__ == "__main__":
    main()
