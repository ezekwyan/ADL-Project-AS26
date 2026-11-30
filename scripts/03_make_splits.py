"""Step 3: make the random, sequence-identity and time splits.

Writes to data/processed/:
  clusters.tsv        MMseqs2 clusters (rep, member)
  hits.tsv            DIAMOND all-vs-all hits (also used by the DIAMOND baseline)
  splits.tsv          one row per protein, one column per split (see DATA.md for the values)
  nearest.tsv         for every cal/test protein: its closest training protein and identity bin
  term_counts_A.tsv   number of positive proteins per GO term in every split part (A = aspect)
  split_stats.txt     counts for the report

Splits (columns in splits.tsv)
  random_s<seed>    random 70/15/15 split. The training set is cut to the same size as in
                    identity_s<seed>, so the two splits differ only in how proteins are chosen.
  identity_s<seed>  whole MMseqs2 clusters go to train, cal or test.
                    cal_iid = random proteins taken out of the training clusters (for H4).
                    excluded = cal/test proteins that still have a close training hit (leakage filter).
  time_A            per aspect. train = proteins with labels in the old release.
                    cal/test = proteins that got new labels since then, split 50/50 at random:
                    no-knowledge (no label before) and limited-knowledge (some labels before).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import find_tool, load_config  # noqa: E402
from src.seqsearch import diamond_all_vs_all, mmseqs_cluster  # noqa: E402

EVAL_PARTS = ["cal", "cal_iid", "test"]


# ---------- split helpers ----------
def assign_random(ids, fr, rng):
    ids = rng.permutation(ids)
    n_tr, n_cal = int(fr["train"] * len(ids)), int(fr["cal"] * len(ids))
    out = dict.fromkeys(ids[:n_tr], "train")
    out.update(dict.fromkeys(ids[n_tr:n_tr + n_cal], "cal"))
    out.update(dict.fromkeys(ids[n_tr + n_cal:], "test"))
    return out


def assign_clusters(cluster_of, ids, fr, rng):
    """Shuffle the clusters, fill test first, then cal; all other clusters go to train."""
    members = pd.Series(ids, index=[cluster_of[a] for a in ids]).groupby(level=0).agg(list)
    target = {"test": fr["test"] * len(ids), "cal": fr["cal"] * len(ids)}
    filled = {"test": 0, "cal": 0}
    out = {}
    for c in rng.permutation(members.index.to_numpy()):
        part = next((p for p in ("test", "cal") if filled[p] < target[p]), "train")
        out.update(dict.fromkeys(members[c], part))
        if part != "train":
            filled[part] += len(members[c])
    return out


def leakage(hits, part, cfg):
    """Cal/test proteins with a training hit of >= x% identity over >= y% of both sequences."""
    s = cfg["splits"]
    close = hits[(hits.pident >= s["leak_min_identity"]) & (hits.qcov >= s["leak_min_coverage"])
                 & (hits.tcov >= s["leak_min_coverage"])]
    close = close[close.qseqid.map(part).isin(["cal", "test"]) & (close.sseqid.map(part) == "train")]
    return set(close.qseqid)


# ---------- closest training protein ----------
def identity_bin(x, bins):
    hi, lo = bins
    if np.isnan(x):
        return "no_hit"
    if x > hi:
        return f">{int(hi * 100)}%"
    if x >= lo:
        return f"{int(lo * 100)}-{int(hi * 100)}%"
    return f"<{int(lo * 100)}%"


def nearest_train(hits, part, name, cfg):
    """Closest training protein for every cal/cal_iid/test protein of one split.

    identity      identity of the best-scoring (bitscore) training hit, any coverage
    identity_cov  same, but only hits that cover >= bin_min_coverage of the query
    """
    s = cfg["splits"]
    h = hits[hits.qseqid.map(part).isin(EVAL_PARTS) & (hits.sseqid.map(part) == "train")]
    h = h.sort_values("bitscore", ascending=False)
    best = h.drop_duplicates("qseqid").set_index("qseqid")
    best_cov = h[h.qcov >= s["bin_min_coverage"]].drop_duplicates("qseqid").set_index("qseqid")
    q = part[part.isin(EVAL_PARTS)]
    df = pd.DataFrame({"accession": q.index, "split": name, "part": q.values})
    for col, src in [("nearest_train", "sseqid"), ("identity", "pident"), ("qcov", "qcov"),
                     ("tcov", "tcov"), ("evalue", "evalue")]:
        df[col] = df.accession.map(best[src])
    df["bin"] = [identity_bin(x, s["identity_bins"]) for x in df.identity]
    df["nearest_train_cov"] = df.accession.map(best_cov.sseqid)
    df["identity_cov"] = df.accession.map(best_cov.pident)
    df["bin_cov"] = [identity_bin(x, s["identity_bins"]) for x in df.identity_cov]
    return df


# ---------- cached sequence searches ----------
def cached(out_file, fasta, compute):
    """Recompute a search result only if the input sequences changed."""
    digest = hashlib.sha256(fasta.read_bytes()).hexdigest()
    stamp = out_file.with_suffix(".sha256")
    if not (out_file.exists() and stamp.exists() and stamp.read_text() == digest):
        compute().to_csv(out_file, sep="\t", index=False)
        stamp.write_text(digest)
    return pd.read_csv(out_file, sep="\t")


def main():
    cfg = load_config()
    out, sc = cfg["paths"]["processed"], cfg["splits"]
    fasta = out / "sequences.fasta"
    prot = pd.read_csv(out / "proteins.tsv", sep="\t")
    acc = prot.accession.to_numpy()
    aspects = cfg["labels"]["aspects"]
    Y = {a: {r: sp.load_npz(out / f"Y_{a}_{r}.npz").tocsr() for r in ("current", "old")} for a in aspects}
    has_label = np.zeros(len(acc), bool)
    for a in aspects:
        has_label |= prot[f"n_{a}_current"].to_numpy() > 0

    clusters = cached(out / "clusters.tsv", fasta, lambda: mmseqs_cluster(
        fasta, find_tool(cfg, "mmseqs"), sc["cluster_min_seq_id"], sc["cluster_coverage"]))
    hits = cached(out / "hits.tsv", fasta, lambda: diamond_all_vs_all(fasta, find_tool(cfg, "diamond")))
    hits["tcov"] = hits["length"] / hits["slen"]
    cluster_of = dict(zip(clusters.member, clusters.rep))

    splits = pd.DataFrame({"accession": acc, "cluster": [cluster_of[a] for a in acc]})
    stats = [f"clusters: {clusters.rep.nunique()} for {len(acc)} proteins "
             f"(largest cluster: {clusters.rep.value_counts().iloc[0]} proteins)"]

    for seed in sc["seeds"]:
        rng = np.random.default_rng(seed)
        labelled = acc[has_label]
        # identity split
        ide = assign_clusters(cluster_of, labelled, sc["fractions"], rng)
        train = np.array(sorted(a for a, p in ide.items() if p == "train"))
        n_cal = sum(p == "cal" for p in ide.values())
        ide.update(dict.fromkeys(rng.choice(train, n_cal, replace=False), "cal_iid"))
        leaked = leakage(hits, pd.Series(ide), cfg)
        ide.update(dict.fromkeys(leaked, "excluded"))
        n_train = sum(p == "train" for p in ide.values())
        # random split, training set cut to the identity training size
        rnd = assign_random(labelled, sc["fractions"], rng)
        rnd_train = [a for a, p in rnd.items() if p == "train"]
        rnd.update(dict.fromkeys(rng.choice(rnd_train, len(rnd_train) - n_train, replace=False), "unused"))
        splits[f"random_s{seed}"] = splits.accession.map(rnd).fillna("none")
        splits[f"identity_s{seed}"] = splits.accession.map(ide).fillna("none")
        stats.append(f"seed {seed}: leakage filter removed {len(leaked)} cal/test proteins from identity_s{seed}")

    rng = np.random.default_rng(sc["seeds"][0])
    for a in aspects:
        n_old = np.asarray(Y[a]["old"].sum(1)).ravel()
        n_cur = np.asarray(Y[a]["current"].sum(1)).ravel()
        n_new = np.asarray((Y[a]["current"] - Y[a]["current"].multiply(Y[a]["old"])).sum(1)).ravel()
        evaluate = n_new > 0                      # no-knowledge and limited-knowledge proteins
        col = np.full(len(acc), "none", dtype=object)
        col[(n_old > 0) & ~evaluate] = "train"
        ev = rng.permutation(np.where(evaluate)[0])
        col[ev[: len(ev) // 2]] = "cal"
        col[ev[len(ev) // 2:]] = "test"
        splits[f"time_{a}"] = col
        stats.append(f"time_{a}: no-knowledge {int((evaluate & (n_old == 0)).sum())}, "
                     f"limited-knowledge {int((evaluate & (n_old > 0)).sum())} proteins in cal/test")
        assert not (evaluate & (n_cur == 0)).any()
    splits.to_csv(out / "splits.tsv", sep="\t", index=False)

    split_cols = [c for c in splits.columns if c != "cluster" and c != "accession"]
    stats.append("\nproteins per split part:")
    stats.append(splits[split_cols].apply(lambda c: c.value_counts()).fillna(0).astype(int).to_string())

    nearest = pd.concat([nearest_train(hits, splits.set_index("accession")[c], c, cfg) for c in split_cols])
    nearest.to_csv(out / "nearest.tsv", sep="\t", index=False)
    for col in ("bin", "bin_cov"):
        stats.append(f"\ntest proteins per identity bin ({col}):")
        stats.append(nearest[nearest.part == "test"].groupby(["split", col]).size()
                     .unstack(fill_value=0).to_string())

    # positives per GO term in every split part (time split cal/test: only new pairs count)
    for a in aspects:
        terms = pd.read_csv(out / f"terms_{a}.tsv", sep="\t")
        counts = pd.DataFrame({"go_id": terms.go_id})
        new = Y[a]["current"] - Y[a]["current"].multiply(Y[a]["old"])
        for c in split_cols:
            if c.startswith("time_") and c != f"time_{a}":
                continue
            for p in ("train", "cal", "cal_iid", "test"):
                rows = splits[c].to_numpy() == p
                if not rows.any():
                    continue
                M = (Y[a]["old"] if p == "train" else new) if c.startswith("time_") else Y[a]["current"]
                counts[f"{c}:{p}"] = np.asarray(M[rows].sum(0)).ravel()
        counts.to_csv(out / f"term_counts_{a}.tsv", sep="\t", index=False)
        test_cols = [c for c in counts.columns if c.endswith(":test")]
        stats.append(f"\n[{a}] GO terms with >= 30 test positives: "
                     + ", ".join(f"{c.split(':')[0]} {int((counts[c] >= 30).sum())}" for c in test_cols))

    (out / "split_stats.txt").write_text("\n".join(stats) + "\n", encoding="utf-8")
    print("\n".join(stats))


if __name__ == "__main__":
    main()
