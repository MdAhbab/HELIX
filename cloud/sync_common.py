#!/usr/bin/env python3
"""Copy cloud/kaggle/_common.py into every kernel script between the COMMON markers.

`python cloud/sync_common.py` rewrites the scripts; `--check` exits 1 if any is stale.
(Kaggle script kernels upload only the code file, so each script must be self-contained.)
"""
import re
import sys
from pathlib import Path

K = Path(__file__).resolve().parent / "kaggle"
BEGIN = "# ==== COMMON BEGIN (generated from cloud/kaggle/_common.py; do not edit here) ===="
END = "# ==== COMMON END ===="
common = (K / "_common.py").read_text(encoding="utf-8").rstrip("\n")
block = f"{BEGIN}\n{common}\n{END}"
check = "--check" in sys.argv
stale = []
for path in sorted(K.glob("*/*.py")) + sorted(K.glob("*/*.tmpl")):
    text = path.read_text(encoding="utf-8")
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pat.search(text):
        continue
    new = pat.sub(lambda m: block, text)
    if new != text:
        stale.append(path)
        if not check:
            path.write_text(new, encoding="utf-8", newline="\n")
print(("stale: " if check else "updated: "), [str(p.relative_to(K)) for p in stale])
sys.exit(1 if stale and check else 0)
