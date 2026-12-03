"""Step 6 (Person 2, extra): ESM-2 650M per-protein embeddings, computed by us (needs a GPU).

One vector of 1,280 numbers per protein = the mean of ESM-2's last-layer vectors over all residues
(start/end tokens left out).

ESM-2 reads at most 1,022 residues. Longer proteins (1,705 in our data) are cut into overlapping
windows of 1,022 residues, 511 apart; the last window ends at the last residue. A residue that sits in
two windows gets the mean of its two vectors; then we take the mean over all residues as usual.
Every protein gets the attribute n_windows (1 = short protein), so short and long ones can be
compared later.

Output: HDF5 file, key = UniProt accession, value = float32 vector (1280,), same layout as the
ProtT5 file. The script can be stopped and restarted: proteins already in the file are skipped.

Usage (on a GPU node):
  python 06_esm2_embeddings.py --fasta sequences.fasta --out esm2_per_protein.h5 [--limit 50]
"""
import argparse
import time

import h5py
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

MODEL = "facebook/esm2_t33_650M_UR50D"
MAX_LEN = 1022
STEP = 511


def read_fasta(path):
    seqs, acc, buf = {}, None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if acc:
                    seqs[acc] = "".join(buf)
                acc, buf = line[1:].split()[0], []
            elif line:
                buf.append(line)
    if acc:
        seqs[acc] = "".join(buf)
    return seqs


def windows(n):
    """Start/end of the windows that cover a protein of length n."""
    if n <= MAX_LEN:
        return [(0, n)]
    starts = list(range(0, n - MAX_LEN + 1, STEP))
    if starts[-1] + MAX_LEN < n:
        starts.append(n - MAX_LEN)
    return [(s, s + MAX_LEN) for s in starts]


@torch.inference_mode()
def embed_batch(model, tok, chunks, device):
    """Residue vectors (float32, residues x 1280) for each sequence chunk."""
    enc = tok(chunks, return_tensors="pt", padding=True).to(device)
    hidden = model(**enc).last_hidden_state.float()
    return [hidden[i, 1:len(c) + 1].cpu().numpy() for i, c in enumerate(chunks)]  # drop <cls>, <eos>, padding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-tokens", type=int, default=8000, help="max padded tokens per batch (lower if out of memory)")
    ap.add_argument("--limit", type=int, help="only the first N missing proteins (for a test run)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = EsmModel.from_pretrained(MODEL, add_pooling_layer=False).eval().to(device)
    if device == "cuda":
        model = model.half()

    seqs = read_fasta(args.fasta)
    with h5py.File(args.out, "a") as h5:
        todo = sorted((a for a in seqs if a not in h5), key=lambda a: len(seqs[a]))
    n_missing = len(todo)
    if args.limit:  # test run: proteins spread over the whole length range, incl. the longest
        todo = [todo[k] for k in sorted(set(np.linspace(0, n_missing - 1, args.limit).astype(int)))]
    print(f"{len(seqs)} proteins in fasta, {len(seqs) - n_missing} already done, {len(todo)} to do "
          f"(longest: {len(seqs[todo[-1]]) if todo else 0} residues)", flush=True)

    # all windows of all proteins, shortest proteins first (less padding)
    chunks = [(a, s, e) for a in todo for s, e in windows(len(seqs[a]))]
    sums, counts, n_win = {}, {}, {}
    t0, done = time.time(), 0
    i = 0
    with h5py.File(args.out, "a") as h5:
        while i < len(chunks):
            j = i + 1
            while j < len(chunks) and (j - i + 1) * (chunks[j][2] - chunks[j][1] + 2) <= args.batch_tokens:
                j += 1
            batch = chunks[i:j]
            vecs = embed_batch(model, tok, [seqs[a][s:e] for a, s, e in batch], device)
            for (a, s, e), v in zip(batch, vecs):
                if a not in sums:
                    n = len(seqs[a])
                    sums[a], counts[a], n_win[a] = np.zeros((n, v.shape[1]), np.float32), np.zeros(n, np.float32), 0
                sums[a][s:e] += v
                counts[a][s:e] += 1
                n_win[a] += 1
                if n_win[a] == len(windows(len(seqs[a]))):           # all windows of this protein are in
                    vec = (sums[a] / counts[a][:, None]).mean(0)
                    ds = h5.create_dataset(a, data=vec.astype(np.float32))
                    ds.attrs["n_windows"] = n_win[a]
                    del sums[a], counts[a], n_win[a]
                    done += 1
            i = j
            if done and (done % 500 < len(batch) or i == len(chunks)):
                h5.flush()
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(todo)} proteins, {rate:.1f}/s, about {(len(todo) - done) / rate / 60:.0f} min left",
                      flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
