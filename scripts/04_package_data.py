"""Step 4: pack data/processed (+ the download manifest) into one zip file for the team.

Teammates unzip it in the project folder; the files land in data/processed/.
Embeddings are not included (download them with step 1 or as described in DATA.md).
"""
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config  # noqa: E402


def main():
    cfg = load_config()
    proc, raw = cfg["paths"]["processed"], cfg["paths"]["raw"]
    zip_path = cfg["paths"]["share"] / f"processed_{date.today().isoformat()}.zip"
    names = ["proteins.tsv", "sequences.fasta", "splits.tsv", "nearest.tsv", "clusters.tsv", "hits.tsv",
             "label_stats.txt", "split_stats.txt"]
    for a in cfg["labels"]["aspects"]:
        names += [f"terms_{a}.tsv", f"Y_{a}_current.npz", f"Y_{a}_old.npz", f"term_counts_{a}.tsv"]
    files = [proc / n for n in names] + [raw / "manifest.json"]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"run steps 1-3 first, missing: {missing}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            name = f.relative_to(ROOT).as_posix()
            if f.name == "manifest.json":
                name = "data/processed/manifest.json"
            z.write(f, name)
    print(f"wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
