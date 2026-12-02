"""Step 5 (Person 2): train the models and baselines, save their scores for Person 3.

Models
  logreg   one logistic regression per GO term on ProtT5 embeddings (standardized)
  freq     GO term frequency in the training set (same score for every protein)
  diamond  labels of the closest training protein (DIAMOND, best bitscore), score = its identity

Output: results/predictions/<split>__<aspect>__<model>.npz, one file per split, aspect and model.
For every evaluation part p (cal, test, and cal_iid in the identity split) it holds
  S_p            raw score, input for recalibration (logit for logreg and freq, identity for diamond)
  P_p            the probability the model reports before any recalibration
  Y_p, mask_p    labels and mask from load_split (metrics must ignore mask = 0)
  acc_p          UniProt accessions (rows)
  identity_p, bin_p, identity_cov_p, bin_cov_p   closest training protein, for H3
and once per file:
  terms          GO ids (columns), the same 327 (MF) / 1,282 (BP) for every split
  n_train_pos    positives per term in this training set

Usage
  python scripts/05_train_models.py --tune                  # choose C by cross-validation on train
  python scripts/05_train_models.py                         # all splits, aspect F, all models
  python scripts/05_train_models.py --splits random_s1 time_F --models logreg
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

ALL_SPLITS = ["random_s1", "random_s2", "random_s3",
              "identity_s1", "identity_s2", "identity_s3", "time_{aspect}"]
C_FILE = ROOT / "results" / "logreg_C.json"
C_GRID = [0.001, 0.01, 0.1, 1.0]
MIN_TRAIN_POS = 5   # terms with fewer training positives get the frequency score instead of a fit
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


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
        out[f"P_{p}"] = 1 / (1 + np.exp(-out[f"S_{p}"]))
    return out


def tune_C(split, aspect, n_folds=3, min_pos=10):
    """Choose C by cross-validation on the training set only (cal and test stay untouched).
    Score: mean AUPR over terms with >= min_pos positives in the held-out fold."""
    d = load_split(split, aspect)
    X, Y = load_embeddings(d["train"]["acc"]), d["train"]["Y"]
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
def frequency(d, X=None):
    s = logit(d["train"]["Y"].mean(0))
    return {k: np.tile(s if k[0] == "S" else 1 / (1 + np.exp(-s)), (len(d[p]["acc"]), 1)).astype(np.float32)
            for p in eval_parts(d) for k in (f"S_{p}", f"P_{p}")}


def diamond(d, hits):
    """Copy the labels of the best-bitscore training protein that has labels in this aspect.
    Score for term j = identity of that hit if it has term j, else 0 (also 0 if there is no hit).
    The identity is not a probability; Person 3 calibrates it like the other scores."""
    row = {a: i for i, a in enumerate(d["train"]["acc"])}
    h = hits[hits.sseqid.isin(row)].sort_values("bitscore", ascending=False).drop_duplicates("qseqid")
    best = h.set_index("qseqid")
    out = {}
    for p in eval_parts(d):
        S = np.zeros(d[p]["Y"].shape, dtype=np.float32)
        for i, a in enumerate(d[p]["acc"]):
            if a in best.index:
                S[i] = best.at[a, "pident"] * d["train"]["Y"][row[best.at[a, "sseqid"]]]
        out[f"S_{p}"], out[f"P_{p}"] = S, S
    return out


# ---------- driver ----------
def eval_parts(d):
    return [p for p in ("cal", "cal_iid", "test") if p in d]


def save(path, d, scores):
    # plain str arrays, so np.load works without allow_pickle
    extra = {"terms": d["terms"].go_id.to_numpy().astype(str), "n_train_pos": d["train"]["Y"].sum(0)}
    for p in eval_parts(d):
        for k in ("Y", "mask", "acc", "identity", "bin", "identity_cov", "bin_cov"):
            v = d[p][k]
            extra[f"{k}_{p}"] = v.astype(str) if v.dtype == object else v
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in scores.items()}, **extra)


def quick_check(d, scores, min_pos=30):
    """Mean AUPR on test over terms with >= min_pos test positives, masked pairs left out.
    Only a sanity check; the real evaluation is Person 3's."""
    Y, M, S = d["test"]["Y"], d["test"]["mask"].astype(bool), scores["S_test"]
    vals = []
    for j in range(Y.shape[1]):
        m = M[:, j]
        if Y[m, j].sum() >= min_pos:
            vals.append(average_precision_score(Y[m, j], S[m, j]))
    return np.mean(vals), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F", choices=["F", "P"])
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--models", nargs="*", default=["freq", "diamond", "logreg"])
    ap.add_argument("--tune", action="store_true", help="choose C on random_s1 train and save it")
    args = ap.parse_args()
    cfg = load_config()

    if args.tune:
        best, mean = tune_C("random_s1", args.aspect)
        C_FILE.parent.mkdir(parents=True, exist_ok=True)
        saved = json.loads(C_FILE.read_text()) if C_FILE.exists() else {}
        saved[args.aspect] = {"C": best, "cv_mean_aupr": mean, "tuned_on": "random_s1 train, 3-fold CV"}
        C_FILE.write_text(json.dumps(saved, indent=2))
        print(f"wrote {C_FILE}")
        return

    if "logreg" in args.models and not C_FILE.exists():
        sys.exit("run with --tune first (chooses C on the training set)")
    C = json.loads(C_FILE.read_text())[args.aspect]["C"] if C_FILE.exists() else None
    hits = pd.read_csv(cfg["paths"]["processed"] / "hits.tsv", sep="\t")
    out_dir = ROOT / "results" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for split in args.splits or [s.format(aspect=args.aspect) for s in ALL_SPLITS]:
        d = load_split(split, args.aspect)
        X = {p: load_embeddings(d[p]["acc"]) for p in ["train", *eval_parts(d)]}
        print(f"[{split} {args.aspect}] " + ", ".join(f"{p}={len(d[p]['acc'])}" for p in ["train", *eval_parts(d)]))
        for model in args.models:
            t0 = time.time()
            scores = {"freq": lambda: frequency(d), "diamond": lambda: diamond(d, hits),
                      "logreg": lambda: logreg(d, X, C)}[model]()
            save(out_dir / f"{split}__{args.aspect}__{model}.npz", d, scores)
            aupr, n = quick_check(d, scores)
            summary.append({"split": split, "model": model, "test_mean_aupr": round(aupr, 3), "n_terms": n})
            print(f"  {model:8s} test mean AUPR {aupr:.3f} over {n} terms  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(summary)
    df.to_csv(ROOT / "results" / f"quick_check_{args.aspect}.tsv", sep="\t", index=False)
    print("\n" + df.pivot(index="split", columns="model", values="test_mean_aupr").to_string())


if __name__ == "__main__":
    main()
