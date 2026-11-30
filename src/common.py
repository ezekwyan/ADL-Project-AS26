"""Shared helpers: config loading, paths and external tools."""
import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, rel in cfg["paths"].items():
        p = Path(rel)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg


def find_tool(cfg: dict, name: str) -> str:
    """Find mmseqs / diamond: environment variable ADL_<NAME> first, then config, then PATH."""
    candidates = [os.environ.get(f"ADL_{name.upper()}"), cfg["tools"].get(name)]
    for c in candidates:
        if not c:
            continue
        if Path(c).is_file():
            return str(c)
        found = shutil.which(c)
        if found:
            return found
    raise FileNotFoundError(
        f"Cannot find '{name}'. Put it on your PATH or set the environment variable ADL_{name.upper()}.")
