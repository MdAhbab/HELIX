#!/usr/bin/env python3
"""Write cloud/colab/helix_final.ipynb: the HELIX final run from the Colab web UI ("Run all").

The same notebook serves both accounts: ROLE "stable" on the first account (ahbab.md), ROLE "final" on the second
(the friend's), which continues the first account's runs from its shared Drive folder. All work is done by
colab_final.py (on Drive under ASSETS); the notebook only mounts Drive, checks the GPU and the folders, and runs it.
    python cloud/colab/build_notebook_final.py
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("helix_final.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# HELIX final pre-training (Colab web UI)

This notebook continues (or starts) the HELIX final pre-training run. It runs by itself once started.

**Before "Run all"**
1. *Runtime -> Change runtime type*: **A100 GPU** (or **G4** if it is offered), High-RAM if offered. Not T4/L4.
2. In Google Drive, the two folders shared with you must be in *My Drive* as shortcuts
   (right-click the shared folder in *Shared with me* -> *Organize* -> *Add shortcut* -> *My Drive*):
   `helix` (the inputs) and `helix_final` (the code and the first account's runs).
3. Open the *Resources* panel (top right, RAM/Disk) and copy the **compute units** and the **usage rate (units/hour)**
   into the settings cell below.
4. *Runtime -> Run all*. Allow Google Drive access when asked.

**While it runs** (about 15-20 h for 200 units): keep this browser tab open and the computer awake (no sleep).
Progress prints every minute. Checkpoints are copied to Drive every 2 minutes, so a lost VM loses at most a few
minutes: just open the notebook again and *Run all* (same settings, new balance); it resumes from Drive.

**To stop early**: press the cell's stop button **once** and wait (both runs save, export and the VM is released).
Pressing it twice kills the runs at once (only the last checkpoint on Drive is kept).

**At the end** the VM releases itself. Share the folder `helix_final_B` in your My Drive with the owner (Viewer).
"""),
    code("""
# ---- settings (the owner fills ROLE/RUNS; the person running it fills BALANCE and RATE) ----
ROLE = "final"            # "stable" on the first account (ahbab.md), "final" on the second account
RUNS = "helix_jepa"       # single flagship run on 100% of 1 GPU: "helix_jepa" (+JEPA) or "helix" (MLM-only)
BALANCE = None            # compute units shown in the Resources panel now, e.g. 199.6
RATE = None               # units per hour shown there for this GPU, e.g. 11.8

DRIVE = "/content/drive/MyDrive"
INPUTS = f"{DRIVE}/helix/inputs"                     # helix_corpus.tar.gz, helix_evaldata.tar.gz, pack_manifest.json
ASSETS = f"{DRIVE}/helix_final/assets"               # helix-code-final.zip, g4_driver.py, colab_final.py, wheels/
if ROLE == "stable":
    RUN_ROOT, RESTORE_ROOT, RESERVE, FLOOR = f"{DRIVE}/helix_final/runs_A", "", 0.2, 1.15
else:
    RUN_ROOT, RESTORE_ROOT, RESERVE, FLOOR = f"{DRIVE}/helix_final_B/runs", f"{DRIVE}/helix_final/runs_A", 0.5, 1.5
assert BALANCE and RATE, "fill BALANCE and RATE from the Resources panel first"
print(ROLE, RUNS, BALANCE, RATE, RUN_ROOT, RESTORE_ROOT or "-")
"""),
    code("""
from google.colab import drive
drive.mount("/content/drive")
import glob, os
def find(path):
    # a shortcut to a shared folder can also appear under .shortcut-targets-by-id
    if os.path.exists(path):
        return path
    rel = path.split("/MyDrive/", 1)[1]
    hits = glob.glob(f"/content/drive/.shortcut-targets-by-id/*/{rel}")
    return hits[0] if hits else path
INPUTS, ASSETS = find(INPUTS), find(ASSETS)
if RESTORE_ROOT:
    RESTORE_ROOT = find(RESTORE_ROOT)
missing = [p for p in (f"{INPUTS}/helix_corpus.tar.gz", f"{INPUTS}/pack_manifest.json", f"{ASSETS}/colab_final.py",
                       f"{ASSETS}/g4_driver.py", f"{ASSETS}/helix-code-final.zip") if not os.path.exists(p)]
if RESTORE_ROOT and not glob.glob(f"{RESTORE_ROOT}/*/checkpoints/latest.pt"):
    missing.append(f"{RESTORE_ROOT}/<run>/checkpoints/latest.pt")
assert not missing, "not found (are the shared folders added to My Drive as shortcuts?):\\n" + "\\n".join(missing)
os.makedirs(RUN_ROOT, exist_ok=True)
print("Drive OK:", INPUTS, ASSETS, RESTORE_ROOT or "-", "->", RUN_ROOT)
"""),
    code("""
import subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "none")
assert any(x in gpu for x in ("A100", "H100", "RTX PRO 6000", "Blackwell")), \\
    "this run needs an A100, H100 or G4: Runtime -> Change runtime type"
"""),
    code("""
# The run itself (about 15-20 h). Progress prints every minute; the VM releases itself at the end.
import shlex
args = ["--role", ROLE, "--runs", RUNS, "--balance", str(BALANCE), "--rate", str(RATE), "--reserve", str(RESERVE),
        "--floor", str(FLOOR), "--inputs", INPUTS, "--assets", ASSETS, "--run-root", RUN_ROOT]
if RESTORE_ROOT:
    args += ["--restore-root", RESTORE_ROOT]
!python {shlex.quote(ASSETS + "/colab_final.py")} {" ".join(shlex.quote(a) for a in args)}
"""),
    code("""
# Release the VM (colab_final.py does this already; this is the fallback).
from google.colab import runtime
runtime.unassign()
"""),
]

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
OUT.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT}")
