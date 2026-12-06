#!/usr/bin/env python3
"""Build the private Kaggle dataset `<username>/helix-code` from helix_model/.

Copies helix_model/{src,configs,scripts,pyproject.toml,README.md} and LICENSE into
cloud/_bundle/helix-code/ (without __pycache__, data/, results/, checkpoints/), writes
dataset-metadata.json and BUNDLE_SHA256, and prints the exact `kaggle datasets` commands.
Nothing is pushed; review the printed commands and run them yourself.

    python cloud/build_code_bundle.py [--username <user>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "helix_model"
OUT = ROOT / "cloud" / "_bundle" / "helix-code"
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git"}
# Excluded only when they are the top-level directory of an item (src/helix/data is code).
EXCLUDE_TOP = {"data", "results", "checkpoints", "ablations"}
# `data` is excluded everywhere EXCEPT the one file the corpus kernel needs.
# Also kept: the two MEME files of the pwm_db_init / pwm_db_frozen ablations
# (helix.eval.ablations.PWM_DATABASE_FILES). The bundle root plays the role of helix_model/ (the runner
# pip-installs it editable and runs helix with cwd=<bundle>), so the configs' relative paths resolve.
KEEP_FILES = {
    Path("data/pretrain_sources.json"),
    Path("data/raw/motifs/jaspar/JASPAR2024_CORE_non-redundant_pfms_meme.txt"),
    Path("data/raw/motifs/rbp/motif_databases/RNA/Ray2013_rbp_All_Species.meme"),
}
ITEMS = ["src", "configs", "scripts", "tests", "pyproject.toml", "README.md"]


def detect_username() -> str:
    try:
        out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True,
                             timeout=60).stdout
        for line in out.splitlines():
            if "username:" in line:
                return line.split("username:")[1].strip()
    except Exception:
        pass
    sys.exit("could not detect the Kaggle username; pass --username")


def _skip(rel: Path) -> bool:
    return (any(p in EXCLUDE_DIRS or p.endswith(".egg-info") or p.endswith(".pyc") for p in rel.parts)
            or (len(rel.parts) > 1 and rel.parts[0] in EXCLUDE_TOP)
            or (len(rel.parts) > 1 and rel.parts[:1] == ("ablations",)))


def copy_tree(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if _skip(rel) or path.is_dir():
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def bundle_hash(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()
                       and p.name not in {"BUNDLE_SHA256", "dataset-metadata.json"}):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--model-dir", type=Path, default=MODEL)
    ap.add_argument("--license", type=Path, default=ROOT / "LICENSE")
    ap.add_argument("--no-tests", action="store_true", help="omit tests/ (the GPU probe runs pytest)")
    args = ap.parse_args()
    user = args.username or detect_username()
    out, model = args.out, args.model_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for item in ITEMS:
        if item == "tests" and args.no_tests:
            continue
        src = model / item
        if not src.exists():
            print(f"warning: {src} missing, skipped")
            continue
        if src.is_dir():
            copy_tree(src, out / item)
        else:
            shutil.copy2(src, out / item)
    for rel in KEEP_FILES:
        if (model / rel).exists():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model / rel, out / rel)
        else:
            print(f"warning: {model / rel} missing; the corpus kernel needs it (re-run this script)")
    if args.license.exists():
        shutil.copy2(args.license, out / "LICENSE")
    meta = {"title": "helix-code", "id": f"{user}/helix-code", "licenses": [{"name": "apache-2.0"}],
            "isPrivate": True}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    digest = bundle_hash(out)
    (out / "BUNDLE_SHA256").write_text(digest + "\n", encoding="utf-8")
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"bundle: {out}  files={n}  sha256={digest}")
    print("\n# first upload (private):")
    print(f'kaggle datasets create -p "{out}" --dir-mode zip')
    print("# later updates:")
    print(f'kaggle datasets version -p "{out}" -m "code bundle {digest[:12]}" --dir-mode zip')


if __name__ == "__main__":
    main()
