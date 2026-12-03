"""Step 7 (Person 2, extra): multi-label MLP and a deep ensemble of 5 MLPs.

The network (PyTorch):
  embedding (1024 ProtT5 / 1280 ESM-2 numbers, standardized on train)
    -> Linear(hidden) -> ReLU -> Dropout
    -> Linear(n_terms): one output per GO term, sigmoid, binary cross-entropy summed over terms
All terms share the hidden layer, so related terms can learn from each other.

Training uses the training set only:
  * 10% of the training proteins are held out for early stopping (stop when their loss has not
    improved for PATIENCE epochs, keep the best epoch). Cal and test are never looked at.
  * --tune picks hidden size, dropout and weight decay on random_s1 train (80/20 split of train).

Deep ensemble (Lakshminarayanan et al. 2017): the same network trained 5 times with different
random starts and a different early-stopping slice. Saved models:
  mlp     member 1 alone         S = logit, P = sigmoid(logit)
  ens5    mean of the 5 members  P = mean probability, S = logit(P),
          U = standard deviation of the 5 probabilities (disagreement = the model's own uncertainty)

Usage
  python scripts/07_train_mlp.py --tune
  python scripts/07_train_mlp.py                       # all 7 MF splits
  python scripts/07_train_mlp.py --emb esm2 --tune ; python scripts/07_train_mlp.py --emb esm2
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT  # noqa: E402
from src.features import load_embeddings  # noqa: E402
from src.load import load_split  # noqa: E402
from src.predictions import eval_parts, logit, model_name, quick_check, save  # noqa: E402

ALL_SPLITS = ["random_s1", "random_s2", "random_s3",
              "identity_s1", "identity_s2", "identity_s3", "time_{aspect}"]
CONFIG_FILE = ROOT / "results" / "mlp_config.json"
GRID = {"hidden": [512, 1024], "dropout": [0.2, 0.5], "weight_decay": [0.0, 1e-4]}
N_MEMBERS = 5
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 128, 200, 10


def make_net(n_in, n_out, hidden, dropout):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))


def train_net(X_fit, Y_fit, X_stop, Y_stop, cfg, seed):
    """Train with early stopping on (X_stop, Y_stop). Returns the network at its best epoch."""
    torch.manual_seed(seed)
    net = make_net(X_fit.shape[1], Y_fit.shape[1], cfg["hidden"], cfg["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xf, Yf = torch.tensor(X_fit), torch.tensor(Y_fit, dtype=torch.float32)
    Xs, Ys = torch.tensor(X_stop), torch.tensor(Y_stop, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, waited = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        net.train()
        for idx in torch.randperm(len(Xf), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(net(Xf[idx]), Yf[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(Xs), Ys).item()
        if val < best - 1e-5:
            best, best_epoch, waited = val, epoch, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch + 1


def predict_logits(net, X):
    with torch.no_grad():
        return net(torch.tensor(X)).numpy()


def mean_aupr(Y, S, min_pos=10):
    keep = np.where(Y.sum(0) >= min_pos)[0]
    return float(np.mean([average_precision_score(Y[:, j], S[:, j]) for j in keep]))


def tune(aspect, emb):
    """Pick hidden size, dropout and weight decay on random_s1 train only (80% fit / 20% check)."""
    d = load_split("random_s1", aspect)
    X, Y = load_embeddings(d["train"]["acc"], emb), d["train"]["Y"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    fit, check = perm[: int(0.8 * len(X))], perm[int(0.8 * len(X)):]
    scaler = StandardScaler().fit(X[fit])
    Xf, Xc = scaler.transform(X[fit]).astype(np.float32), scaler.transform(X[check]).astype(np.float32)
    results = []
    for h, dr, wd in itertools.product(*GRID.values()):
        cfg = {"hidden": h, "dropout": dr, "weight_decay": wd}
        t0 = time.time()
        net, epochs = train_net(Xf, Y[fit], Xc, Y[check], cfg, seed=0)
        aupr = mean_aupr(Y[check], predict_logits(net, Xc))
        results.append({**cfg, "aupr": round(aupr, 4), "epochs": epochs})
        print(f"  {cfg}  AUPR={aupr:.3f}  epochs={epochs}  ({time.time() - t0:.0f}s)", flush=True)
    best = max(results, key=lambda r: r["aupr"])
    print(f"best: {best}")
    return {k: best[k] for k in GRID}, results


def run_split(split, aspect, emb, cfg):
    d = load_split(split, aspect)
    parts = eval_parts(d)
    X = {p: load_embeddings(d[p]["acc"], emb) for p in ["train", *parts]}
    scaler = StandardScaler().fit(X["train"])
    X = {p: scaler.transform(v).astype(np.float32) for p, v in X.items()}
    Y = d["train"]["Y"]
    logits = {p: [] for p in parts}
    epochs = []
    for m in range(N_MEMBERS):
        perm = np.random.default_rng(100 + m).permutation(len(Y))   # different early-stopping slice per member
        n_stop = len(Y) // 10
        stop, fit = perm[:n_stop], perm[n_stop:]
        net, ep = train_net(X["train"][fit], Y[fit], X["train"][stop], Y[stop], cfg, seed=m)
        epochs.append(ep)
        for p in parts:
            logits[p].append(predict_logits(net, X[p]))
    single, ens = {}, {}
    for p in parts:
        L = np.stack(logits[p])                     # members x proteins x terms
        probs = 1 / (1 + np.exp(-L))
        single[f"S_{p}"], single[f"P_{p}"] = L[0], probs[0]
        ens[f"P_{p}"] = probs.mean(0)
        ens[f"S_{p}"] = logit(ens[f"P_{p}"])
        ens[f"U_{p}"] = probs.std(0)
    return d, single, ens, epochs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="F", choices=["F", "P"])
    ap.add_argument("--emb", default="prott5", choices=["prott5", "esm2"])
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    key = args.aspect if args.emb == "prott5" else f"{args.aspect}_{args.emb}"
    torch.set_num_threads(max(1, torch.get_num_threads()))

    if args.tune:
        best, results = tune(args.aspect, args.emb)
        saved = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
        saved[key] = {"config": best, "grid": results, "tuned_on": "random_s1 train, 80/20"}
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(saved, indent=2))
        print(f"wrote {CONFIG_FILE}")
        return

    saved = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    if key not in saved:
        sys.exit(f"run with --tune first (chooses the network settings on the training set for {key})")
    cfg = saved[key]["config"]
    print(f"config: {cfg}")
    summary = []
    for split in args.splits or [s.format(aspect=args.aspect) for s in ALL_SPLITS]:
        t0 = time.time()
        d, single, ens, epochs = run_split(split, args.aspect, args.emb, cfg)
        for model, scores in (("mlp", single), ("ens5", ens)):
            name = model_name(model, args.emb)
            save(split, args.aspect, name, d, scores)
            aupr, n = quick_check(d, scores["S_test"])
            summary.append({"split": split, "model": name, "test_mean_aupr": round(aupr, 3), "n_terms": n})
        print(f"[{split}] epochs per member {epochs}, AUPR mlp {summary[-2]['test_mean_aupr']:.3f}, "
              f"ens5 {summary[-1]['test_mean_aupr']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(summary)
    df.to_csv(ROOT / "results" / f"quick_check_{args.aspect}_{'_'.join(df.model.unique())}.tsv", sep="\t", index=False)
    print("\n" + df.pivot(index="split", columns="model", values="test_mean_aupr").to_string())


if __name__ == "__main__":
    main()
