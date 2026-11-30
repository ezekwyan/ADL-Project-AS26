"""Step 1: download all raw data and write data/raw/manifest.json.

Files that already exist are not downloaded again.
The manifest records for each file: URL, download date, size, SHA-256 checksum,
server headers (UniProt release, last modified) and the versions written inside the file.
"""
import gzip
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config  # noqa: E402

FILES = {
    "fasta_url": "human_reviewed.fasta",
    "embeddings_url": "prott5_per_protein.h5",
    "goa_current_url": "goa_human_current.gaf.gz",
    "goa_old_url": "goa_human_old.gaf.gz",
    "go_current_url": "go-basic_current.obo",
    "go_old_url": "go-basic_old.obo",
}
HEADERS = ["X-UniProt-Release", "X-UniProt-Release-Date", "Last-Modified"]


def request(url, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "adl-go-calibration/0.1"})
    return urllib.request.urlopen(req)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def versions_in_file(path):
    """Read version lines from GAF / OBO headers."""
    if path.suffix == ".h5" or path.suffix == ".fasta":
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    found = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        for _, line in zip(range(40), fh):
            for key in ("date-generated", "go-version", "data-version"):
                if line.lstrip("!").startswith(key + ":"):
                    found[key] = line.split(":", 1)[1].strip()
    return found


def main():
    cfg = load_config()
    raw = cfg["paths"]["raw"]
    manifest_file = raw / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    for key, name in FILES.items():
        url, out = cfg["download"][key], raw / name
        entry = manifest.get(name, {})
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {name} (already downloaded)")
            if not entry.get("headers"):
                with request(url, "HEAD") as r:
                    entry["headers"] = {h: r.headers.get(h) for h in HEADERS if r.headers.get(h)}
                entry["note"] = "headers from a later HEAD request"
                entry["downloaded"] = datetime.fromtimestamp(out.stat().st_mtime, timezone.utc).isoformat()
        else:
            print(f"get  {name} <- {url}")
            tmp = out.with_suffix(out.suffix + ".part")
            with request(url) as r, open(tmp, "wb") as fh:
                entry["headers"] = {h: r.headers.get(h) for h in HEADERS if r.headers.get(h)}
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(out)
            entry["downloaded"] = datetime.now(timezone.utc).isoformat()
        entry.update(url=url, size_bytes=out.stat().st_size, sha256=sha256(out),
                     versions_in_file=versions_in_file(out))
        manifest[name] = entry
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_file}")


if __name__ == "__main__":
    main()
