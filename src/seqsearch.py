"""Wrappers for MMseqs2 clustering and DIAMOND all-vs-all search.

Both tools run in a temp directory without spaces (the project path contains spaces,
which the Windows mmseqs.bat wrapper does not handle well).
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


def _run(cmd):
    print(" ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True)


def mmseqs_cluster(fasta, mmseqs, min_seq_id, coverage, threads=8):
    """Return DataFrame(rep, member) from mmseqs easy-cluster."""
    tmp = Path(tempfile.mkdtemp(prefix="mmseqs_"))
    try:
        shutil.copy(fasta, tmp / "in.fasta")
        # modular workflow: easy-cluster segfaults in result2flat on the Windows build
        _run([mmseqs, "createdb", tmp / "in.fasta", tmp / "db", "-v", 1])
        _run([mmseqs, "cluster", tmp / "db", tmp / "clu", tmp / "work",
              "--min-seq-id", min_seq_id, "-c", coverage, "--cov-mode", 0,
              "--threads", threads, "-v", 1])
        _run([mmseqs, "createtsv", tmp / "db", tmp / "db", tmp / "clu", tmp / "clu.tsv", "-v", 1])
        return pd.read_csv(tmp / "clu.tsv", sep="\t", names=["rep", "member"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def diamond_all_vs_all(fasta, diamond, evalue=1e-3, threads=8):
    """All-vs-all DIAMOND blastp (ultra-sensitive). Self hits are removed."""
    tmp = Path(tempfile.mkdtemp(prefix="diamond_"))
    try:
        shutil.copy(fasta, tmp / "in.fasta")
        _run([diamond, "makedb", "--in", tmp / "in.fasta", "-d", tmp / "db", "--quiet"])
        cols = ["qseqid", "sseqid", "pident", "length", "qlen", "slen", "evalue", "bitscore"]
        _run([diamond, "blastp", "-q", tmp / "in.fasta", "-d", tmp / "db", "-o", tmp / "hits.tsv",
              "--ultra-sensitive", "--max-target-seqs", 0, "-e", evalue,
              "--threads", threads, "--quiet", "--outfmt", 6, *cols])
        hits = pd.read_csv(tmp / "hits.tsv", sep="\t", names=cols)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    hits = hits[hits.qseqid != hits.sseqid]
    hits["pident"] = hits["pident"] / 100.0
    hits["qcov"] = hits["length"] / hits["qlen"]
    return hits.reset_index(drop=True)
