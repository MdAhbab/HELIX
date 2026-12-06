#!/usr/bin/env python3
"""HELIX final pre-training on a Colab G4, run as one detached process on the VM.

Started and watched from the PC by cloud/colab/g4_watch.sh through the Colab CLI (see
cloud/colab/G4_RUNBOOK.md). Inputs come from Google Drive (MyDrive/helix/inputs, mounted by the user
once per VM); mamba wheels pre-built for sm_120 are uploaded to /content/hx_wheels.

Stages (each writes WORK/status.json; a heartbeat thread refreshes it every 30 s):
  inputs   -> code unzip; corpus + eval archives stream from Drive to local disk in a background thread
  install  -> pip install -e helix; mamba-ssm from the uploaded wheels, else the Drive cache, else a
              source build for this GPU only; the fused selective scan must pass its numeric check
  timing   -> on a 1/20 corpus slice: 150 steps at 1024 then 60 at 4096 tokens per micro-batch option
              (32x1, else 16x2, else 16x2 with activation checkpointing); an option is kept only if the
              4096-token peak memory stays under 75% of the GPU
  phase1   -> the real run up to --replan-step (inside the fixed warm-up, so the learning rate so far does
              not depend on the total)
  replan   -> total steps from the measured real step time and the units left (launch balance minus
              elapsed time x rate, minus the reserve), rounded down to a multiple of --eval-every
  phase2   -> --resume to the end (out of memory -> resume with activation checkpointing; other errors
              -> one plain retry)
  export   -> weights-only best/final checkpoints + final_summary.json, mirrored to Drive
Checkpoints are written to local disk and mirrored to Drive every 2 min (training never waits on Drive).
A unit floor stops training (keeping the last checkpoint) before the balance can run out. At the end the
driver waits up to --release-after-min for the PC to fetch the outputs, then releases the VM itself.
--rehearsal runs the same flow on a CPU VM with the tiny config (no GPU, no mamba, no Drive mount).

--v2 (HELIX final, docs/HELIX_FINAL_PREREG.md) runs one warmup-stable-decay run split over Colab accounts:
  --role stable  warm-up + constant LR; a fresh run first times the micro-batch options and sizes a provisional
                 total from --plan-units (usable units over all accounts); trains in chunks of --chunk steps and
                 stops cleanly (checkpoint) when this account's units minus --reserve are used
  --role final   restores the latest checkpoint (--restore-from: the previous account's Drive folder), measures
                 the step time, sets the end from this account's units (it may move only before the decay), then
                 the linear decay (last --decay-frac) with the last --long-fraction at --long-len, and exports
The constant LR does not depend on the total, so the split point between accounts changes nothing in training.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--run-name", default="helix-final-seed0")
P.add_argument("--seed", type=int, default=0)
P.add_argument("--balance", type=float, required=True, help="compute units at launch (colab usage)")
P.add_argument("--rate", type=float, required=True, help="units per hour of this VM (colab usage)")
P.add_argument("--reserve", type=float, default=2.0, help="units left over after export")
P.add_argument("--floor", type=float, default=0.7, help="stop training below this estimated balance")
P.add_argument("--long-fraction", type=float, default=0.15)
P.add_argument("--drive-root", default="/content/drive/MyDrive/helix")
P.add_argument("--run-drive", default="", help="Drive folder the run is mirrored to (default <drive-root>/<run-name>)")
P.add_argument("--restore-from", default="", help="Drive run folder to restore from (default --run-drive); a second "
               "account reads the shared folder and writes to its own Drive")
P.add_argument("--ckpt-every", type=int, default=0, help="override the plan's checkpoint interval (0 = keep)")
P.add_argument("--work", default="/content/hx")
P.add_argument("--wheels", default="/content/hx_wheels")
P.add_argument("--base-config", default="g4_final")
P.add_argument("--short-len", type=int, default=1024)
P.add_argument("--long-len", type=int, default=4096)
P.add_argument("--timing-short", type=int, default=150)
P.add_argument("--timing-long", type=int, default=60)
P.add_argument("--stabilize", type=int, default=500)
P.add_argument("--warmup", type=int, default=1000)
P.add_argument("--replan-step", type=int, default=900)
P.add_argument("--eval-every", type=int, default=1000)
P.add_argument("--min-total", type=int, default=6000)
P.add_argument("--max-total", type=int, default=0, help="cap on the total (rehearsal)")
P.add_argument("--num-workers", type=int, default=12)
P.add_argument("--slice-every", type=int, default=20)
P.add_argument("--overhead", type=float, default=1.05)
P.add_argument("--release-after-min", type=float, default=15.0)
P.add_argument("--no-self-release", action="store_true",
               help="browser notebook: the notebook flushes Drive and releases the VM, not the driver")
P.add_argument("--rehearsal", action="store_true")
P.add_argument("--code-zip", default="helix-code.zip", help="code bundle in <drive-root>/inputs")
# Phase 2: continued pre-training of the same run from --p2-restart-step with a re-warmed warmup-stable-decay
# schedule (helix scheduler "wsd"), sized from the units at launch (see planning/PHASE2_PREREG.md).
P.add_argument("--phase2", action="store_true")
P.add_argument("--p2-restart-step", type=int, default=40000, help="phase 1's last checkpoint step")
P.add_argument("--p2-base-total", type=int, default=41000, help="phase 1's planned total (its cosine horizon)")
P.add_argument("--p2-phase1-long-start", type=int, default=38950, help="first 4096-token step of phase 1")
P.add_argument("--p2-peak-ratio", type=float, default=0.5, help="re-warm peak as a fraction of the base LR")
P.add_argument("--p2-rewarm", type=int, default=1000)
P.add_argument("--p2-decay-frac", type=float, default=0.15, help="linear decay over this fraction of phase 2")
P.add_argument("--p2-long-fraction", type=float, default=0.05, help="last fraction of phase 2 at --long-len")
P.add_argument("--p2-t-short", type=float, default=0.46, help="s/step at --short-len (end of phase 1)")
P.add_argument("--p2-t-long", type=float, default=1.81, help="s/step at --long-len (end of phase 1)")
P.add_argument("--p2-replan-after", type=int, default=1500, help="re-plan from the measured step time after this "
               "many phase-2 steps")
P.add_argument("--p2-min-steps", type=int, default=5000)
P.add_argument("--budget-total", type=float, default=0.0, help="units this run may use over all its sessions "
               "(0 = the whole --balance); a ledger on Drive carries the spend across VM restarts")
P.add_argument("--torch-pin", default="", help="install this torch version first (e.g. 2.11.0, phase 1's), "
               "so the cached CUDA-extension wheels match and the environment equals phase 1's")
P.add_argument("--torch-index", default="cu130")
P.add_argument("--no-mamba", action="store_true", help="skip the mamba-ssm install (attention-only backbone)")
P.add_argument("--v2", action="store_true", help="HELIX final: one WSD run split over Colab accounts")
P.add_argument("--role", choices=("stable", "final"), default="stable", help="--v2: see the module docstring")
P.add_argument("--plan-units", type=float, default=0.0, help="--v2 fresh run: usable units over all accounts")
P.add_argument("--decay-frac", type=float, default=0.15, help="--v2: linear decay over this fraction of the total")
P.add_argument("--chunk", type=int, default=5000, help="--v2: re-plan from the measured step time every N steps")
P.add_argument("--measure-steps", type=int, default=3000, help="--v2 fresh run: end of the first (measuring) chunk")
P.add_argument("--measure-final", type=int, default=1000, help="--v2 --role final: steps measured before planning")
P.add_argument("--replan-margin", type=int, default=1000, help="--v2: the end is fixed from decay start minus this")
P.add_argument("--restart-s", type=float, default=180.0, help="--v2: seconds per trainer restart (chunk boundary)")
# Two runs on one VM (colab_final.py): inputs extracted and code installed once, before the drivers start.
P.add_argument("--inputs-dir", default="", help="corpus/, evaldata/ and corpus_slice.jsonl already extracted here")
P.add_argument("--code-dir", default="", help="code already extracted and pip-installed here (use with --preinstalled)")
P.add_argument("--preinstalled", action="store_true", help="skip torch pin, pip install and wheel install; for a "
               "mamba backbone the fused scan must already pass its check")
P.add_argument("--mem-fraction", type=float, default=0.75, help="timing: largest share of the GPU memory one run may "
               "use at --long-len (0.37 for two runs on one GPU)")
A = P.parse_args()

WORK = A.work
INPUTS = f"{A.drive_root}/inputs"
RUN_DRIVE = A.run_drive or f"{A.drive_root}/{A.run_name}"
RESTORE_FROM = A.restore_from or RUN_DRIVE
BASE = f"{WORK}/run"                       # local: checkpoints/<run>, results/runs/<run>
CKPT = f"{BASE}/checkpoints/{A.run_name}"
RES = f"{BASE}/results/runs/{A.run_name}"
INPUT_ROOT = A.inputs_dir or WORK
CORPUS = f"{INPUT_ROOT}/corpus/data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl"
SLICE = f"{INPUT_ROOT}/corpus_slice.jsonl"
EVAL = f"{INPUT_ROOT}/evaldata/data/processed"
T_LAUNCH = time.time()
SESSION_ID = time.strftime("%Y%m%d_%H%M%S")
LEDGER = {}
PRE_DRIVER_UNITS = 0.15   # VM time before the driver starts (connect, Drive mount), per session
STATUS = {"state": "running", "stage": "start", "run_name": A.run_name, "launch_balance": A.balance,
          "rate": A.rate, "reserve": A.reserve, "pid": os.getpid(), "args": vars(A), "events": []}
LOCK = threading.Lock()
TRAINER = {"proc": None}
STOP = {"reason": None}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def units_used():
    return (time.time() - T_LAUNCH) / 3600 * A.rate


def units_left():
    return A.balance - units_used()


def status(**kw):
    with LOCK:
        STATUS.update(kw)
        STATUS["updated"] = now()
        STATUS["updated_s"] = time.time()
        STATUS["units_used_est"] = round(units_used(), 2)
        if LEDGER:
            LEDGER["sessions"][SESSION_ID]["units_used_est"] = round(units_used() + PRE_DRIVER_UNITS, 3)
            LEDGER["sessions"][SESSION_ID]["updated"] = now()
            with open(f"{WORK}/p2_budget.json.tmp", "w") as fh:
                json.dump(LEDGER, fh, indent=1)
            os.replace(f"{WORK}/p2_budget.json.tmp", f"{WORK}/p2_budget.json")
        STATUS["units_left_est"] = round(units_left(), 2)
        tmp = f"{WORK}/status.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(STATUS, fh, indent=1)
        os.replace(tmp, f"{WORK}/status.json")


def event(msg):
    log(msg)
    with LOCK:
        STATUS["events"].append(f"{now()} {msg}")
    status()


def run(cmd, check=True, **kw):
    t = time.time()
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True, **kw)
    log(f"{time.time() - t:6.0f} s rc={r.returncode} {cmd[:140]}")
    if check and r.returncode:
        raise RuntimeError(f"{cmd[:200]} -> rc {r.returncode}: {(r.stdout + r.stderr)[-1500:]}")
    return r


def last_rows(path, phase="train"):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("phase") == phase:
                    out.append(row)
    return out


# ---------------------------------------------------------------------------------------------
# Heartbeat, unit floor, STOP file, Drive mirror
# ---------------------------------------------------------------------------------------------
def heartbeat():
    while True:
        rows = last_rows(f"{RES}/metrics.jsonl")
        if rows:
            STATUS["step"] = rows[-1]["step"]
            STATUS["last_train_row"] = {k: rows[-1].get(k) for k in ("step", "mlm", "total", "compression_ratio",
                                                                      "lr", "time_step_s", "tokens_per_s", "vram_gb")}
        plan = STATUS.get("plan") or {}
        training = STATUS.get("stage") in ("phase1", "phase2", "train")
        if plan.get("s_per_step") and STATUS.get("step") is not None and training:
            left = plan["max_steps"] - STATUS["step"]
            STATUS["eta_min"] = round(left * plan["s_per_step"] * A.overhead / 60, 1)
        status(heartbeat=now())
        trainer = TRAINER["proc"]
        if trainer is not None and trainer.poll() is None:
            reason = None
            if os.path.exists(f"{WORK}/STOP"):
                reason = "STOP file from the PC"
            elif units_left() < A.floor:
                reason = f"unit floor: estimated balance {units_left():.2f} < {A.floor}"
            if reason and not STOP["reason"]:
                STOP["reason"] = reason
                event(f"stopping the trainer: {reason}")
                os.killpg(trainer.pid, signal.SIGTERM)
        time.sleep(30)


def copy_atomic(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


MIRRORED = {}


def mirror_once():
    """Copy changed run files to Drive (latest/best checkpoints, metrics, logs, plan, status)."""
    if not os.path.isdir(A.drive_root):
        return
    pairs = [(f"{CKPT}/{n}", f"{RUN_DRIVE}/checkpoints/{n}") for n in ("latest.pt", "best.pt")]
    pairs += [(p, f"{RUN_DRIVE}/results/{os.path.relpath(p, RES)}")
              for p in glob.glob(f"{RES}/*.json*") + glob.glob(f"{RES}/*.yaml")]
    pairs += [(p, f"{RUN_DRIVE}/logs/{os.path.basename(p)}") for p in glob.glob(f"{WORK}/logs/*")]
    pairs += [(f"{WORK}/{n}", f"{RUN_DRIVE}/{n}") for n in ("plan.json", "p2_plan.json", "p2_budget.json", "status.json",
                                                             "final_summary.json")]
    pairs += [(p, f"{RUN_DRIVE}/export/{os.path.basename(p)}") for p in glob.glob(f"{WORK}/export/*")]
    for src, dst in pairs:
        try:
            if not os.path.exists(src):
                continue
            mt = os.path.getmtime(src)
            if MIRRORED.get(src) == mt:
                continue
            copy_atomic(src, dst)
            MIRRORED[src] = mt
        except OSError as e:
            log(f"mirror {src}: {e}")


SLIM_KEYS = ("helix_version", "created_at", "run_id", "train_state", "config", "model", "manifest_hashes", "env")


def slim_copy(src, dst):
    """Weights-only copy of a checkpoint (the deliverable); returns its train_state."""
    import torch
    payload = torch.load(src, map_location="cpu", weights_only=False)
    slim = {k: payload.get(k) for k in SLIM_KEYS}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(slim, dst + ".part")
    os.replace(dst + ".part", dst)
    return slim["train_state"] or {}


SLIMMED = {}


def slim_best_if_changed():
    """Phase 2 writes the deliverable at every improvement, not only at the end (a lost VM keeps it)."""
    src = f"{CKPT}/best.pt"
    if not (A.phase2 or A.v2) or not os.path.exists(src) or SLIMMED.get(src) == os.path.getmtime(src):
        return
    mt = os.path.getmtime(src)
    state = slim_copy(src, f"{WORK}/export/{A.run_name}__best.pt")
    SLIMMED[src] = mt
    log(f"slim export of best.pt: step {state.get('step')}, best_step {state.get('best_step')}")


def mirror_loop():
    while True:
        time.sleep(120)
        try:
            slim_best_if_changed()
        except Exception as e:  # noqa: BLE001 - never stop the run
            log(f"slim export: {e!r}")
        try:
            mirror_once()
        except Exception as e:  # noqa: BLE001 - mirroring must never stop the run
            log(f"mirror: {e!r}")


# ---------------------------------------------------------------------------------------------
# Inputs, install
# ---------------------------------------------------------------------------------------------
def code_dir():
    if A.code_dir:
        return A.code_dir if os.path.exists(f"{A.code_dir}/pyproject.toml") else None
    found = sorted(glob.glob(f"{WORK}/code/**/pyproject.toml", recursive=True))
    return os.path.dirname(found[0]) if found else None


def stage_inputs():
    status(stage="inputs")
    if A.inputs_dir:  # prepared once for all runs on this VM
        result = {}
        want = json.load(open(f"{A.inputs_dir}/pack_manifest.json"))["corpus"]["bytes"]
        bad = [x for x, ok in (("corpus size", os.path.exists(CORPUS) and os.path.getsize(CORPUS) == want),
                               ("slice", os.path.exists(SLICE)), ("eval sets", bool(glob.glob(f"{EVAL}/*.jsonl"))),
                               ("code", bool(code_dir()))) if not ok]
        if bad:
            raise RuntimeError(f"--inputs-dir {A.inputs_dir}: missing or wrong {bad}")
        result["ok"] = True
        thread = threading.Thread(target=lambda: None, daemon=True)
        thread.start()
        return thread, result
    if not A.rehearsal and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted at /content/drive")
    czip = A.code_zip if os.path.isabs(A.code_zip) else f"{INPUTS}/{A.code_zip}"  # absolute: uploaded to the VM
    missing = [f for f in (czip, f"{INPUTS}/helix_corpus.tar.gz", f"{INPUTS}/helix_evaldata.tar.gz",
                           f"{INPUTS}/pack_manifest.json") if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"missing inputs: {missing}")
    if not code_dir():
        run(f"mkdir -p {WORK}/code && unzip -q -o '{czip}' -d {WORK}/code")
    gz = "pigz -dc" if shutil.which("pigz") else "gzip -dc"
    result = {}

    def unpack():
        try:
            if not os.path.exists(CORPUS):
                run(f"mkdir -p {WORK}/corpus && {gz} '{INPUTS}/helix_corpus.tar.gz' | tar -xf - -C {WORK}/corpus")
            want = json.load(open(f"{INPUTS}/pack_manifest.json"))["corpus"]
            if os.path.getsize(CORPUS) != want["bytes"]:
                raise RuntimeError(f"corpus size {os.path.getsize(CORPUS)} != pack manifest {want['bytes']}")
            if not glob.glob(f"{EVAL}/*.jsonl"):
                run(f"mkdir -p {WORK}/evaldata && {gz} '{INPUTS}/helix_evaldata.tar.gz' | tar -xf - -C {WORK}/evaldata")
            if not os.path.exists(SLICE):
                run(f"awk 'NR % {A.slice_every} == 1' '{CORPUS}' > '{SLICE}.part' && mv '{SLICE}.part' '{SLICE}'")
            result["ok"] = True
            event(f"inputs ready: corpus {os.path.getsize(CORPUS) / 1e9:.2f} GB (size matches pack manifest), "
                  f"slice {os.path.getsize(SLICE) / 1e6:.0f} MB, {len(glob.glob(EVAL + '/*.jsonl'))} eval sets")
        except Exception as e:  # noqa: BLE001 - reported by the caller
            result["error"] = repr(e)

    thread = threading.Thread(target=unpack, daemon=True)
    thread.start()
    return thread, result


FUSED_CHECK = r'''
import torch, torch.nn.functional as F
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
torch.manual_seed(0)
B, D, N, L = 2, 64, 16, 256
u, dt = torch.randn(B, D, L, device="cuda"), F.softplus(torch.randn(B, D, L, device="cuda") - 1)
A = -(torch.rand(D, N, device="cuda") * 4 + 0.5)
Bm, Cm, Dv = torch.randn(B, N, L, device="cuda"), torch.randn(B, N, L, device="cuda"), torch.randn(D, device="cuda")
h, ys = u.new_zeros(B, D, N), []
for t in range(L):
    h = torch.exp(dt[:, :, t, None] * A) * h + dt[:, :, t, None] * Bm[:, None, :, t] * u[:, :, t, None]
    ys.append((h * Cm[:, None, :, t]).sum(-1))
ref = torch.stack(ys, -1) + u * Dv[:, None]
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    x = u.to(dtype).requires_grad_(True)
    y = selective_scan_fn(x, dt.to(dtype), A, Bm.to(dtype), Cm.to(dtype), Dv)
    y.float().sum().backward()
    rel = ((y.float() - ref).norm() / ref.norm()).item()
    assert torch.isfinite(y).all() and rel < (1e-3 if dtype == torch.float32 else 3e-2), (dtype, rel)
    print(dtype, "rel", rel)
import causal_conv1d
print("FUSED_OK")
'''


def fused_ok():
    r = subprocess.run([sys.executable, "-c", FUSED_CHECK], capture_output=True, text=True)
    log((r.stdout + r.stderr)[-600:])
    return "FUSED_OK" in r.stdout


def pip_wheels(wheels):
    run(f"{sys.executable} -m pip install -q --no-deps --force-reinstall " + " ".join(f"'{w}'" for w in wheels))


def build_wheels(cache):
    """Source build of the pinned sdists for this GPU only (setup.py -gencode list patched)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib
    import re
    import tarfile
    pb = importlib.import_module("prebuild_mamba")
    import torch
    cap = torch.cuda.get_device_capability(0)
    arch = f"{cap[0]}{cap[1]}"
    run(f"{sys.executable} -m pip install -q ninja packaging wheel einops")
    env = dict(os.environ, MAMBA_FORCE_BUILD="TRUE", CAUSAL_CONV1D_FORCE_BUILD="TRUE", MAMBA_KEEP_CUDA_BUILD="TRUE",
               TORCH_CUDA_ARCH_LIST=f"{cap[0]}.{cap[1]}", MAX_JOBS=str(os.cpu_count() or 8))
    os.makedirs(cache, exist_ok=True)
    for pkg, (ver, url, sha) in pb.PINS.items():
        src = f"{WORK}/mamba_src/{pkg}"
        os.makedirs(src, exist_ok=True)
        archive = f"{src}/{url.rsplit('/', 1)[1]}"
        urllib.request.urlretrieve(url, archive)
        assert hashlib.sha256(open(archive, "rb").read()).hexdigest() == sha, f"{archive}: sha256 mismatch"
        with tarfile.open(archive) as tar:
            tar.extractall(src, filter="data")
        setup = f"{archive[:-len('.tar.gz')]}/setup.py"
        text = pb.GENCODE.sub(lambda m: m.group(0) if m.group(2) == arch else f"{m.group(1)}pass\n", open(setup).read())
        kept = re.findall(r'"arch=compute_(\d+),code=sm_\d+"', text)
        assert kept == [arch], f"{pkg}: -gencode targets left {kept}, want [{arch}]"
        open(setup, "w").write(text)
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-build-isolation", "--no-deps", "-w", cache,
                            os.path.dirname(setup)], env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{pkg} build failed: {(r.stdout + r.stderr)[-1500:]}")
        event(f"built {pkg} {ver} for sm_{arch} in {(time.time() - t) / 60:.1f} min")
    return sorted(glob.glob(f"{cache}/*.whl"))


def pin_torch():
    """Install torch==<pin>+<index> before anything imports torch (the Colab image moves on: 2.11.0 at phase 1,
    2.14.1 on 2026-11-08, against which the mamba-ssm 2.3.2.post1 source build fails)."""
    if not A.torch_pin:
        return
    probe = [sys.executable, "-c", "import torch; print(torch.__version__)"]
    have = subprocess.run(probe, capture_output=True, text=True).stdout.strip()
    if have.split("+")[0] == A.torch_pin:
        STATUS["torch_pin"] = f"{have} (image already had it)"
        return
    t = time.time()
    run(f"{sys.executable} -m pip install -q 'torch=={A.torch_pin}+{A.torch_index}' "
        f"--index-url https://download.pytorch.org/whl/{A.torch_index} --extra-index-url https://pypi.org/simple")
    got = subprocess.run(probe, capture_output=True, text=True).stdout.strip()
    if got.split("+")[0] != A.torch_pin:
        raise RuntimeError(f"torch pin failed: wanted {A.torch_pin}, have {got!r} (was {have})")
    STATUS["torch_pin"] = f"{have} -> {got}"
    event(f"torch pinned {have} -> {got} in {time.time() - t:.0f} s")


def stage_install():
    status(stage="install")
    code = code_dir()
    if not A.preinstalled:
        pin_torch()
        run(f"cd '{code}' && {sys.executable} -m pip install -q -e '.[data]'")
    import torch
    STATUS["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0],
                     "cpus": os.cpu_count(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     "gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
                     if torch.cuda.is_available() else None,
                     "bundle": open(f"{code}/BUNDLE_SHA256").read().strip() if os.path.exists(f"{code}/BUNDLE_SHA256") else None}
    status()
    if A.rehearsal:
        STATUS["mamba"] = "skipped (rehearsal: portable scan on CPU)"
        return code
    if A.no_mamba:
        STATUS["mamba"] = "skipped (--no-mamba: attention-only backbone, no SSM block)"
        status()
        return code
    if A.preinstalled:
        if not fused_ok():
            raise RuntimeError("--preinstalled: the fused selective scan check failed (wheels not installed?)")
        STATUS["mamba"] = "preinstalled by colab_final.py (fused check passed)"
        event("FUSED SELECTIVE SCAN ACTIVE (preinstalled)")
        return code
    cap = torch.cuda.get_device_capability(0)
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}-torch{torch.__version__.split('+')[0]}-cu{torch.version.cuda}-sm{cap[0]}{cap[1]}"
    cache = f"{A.drive_root}/wheels/{tag}"
    method = None
    for name, wheels in (("uploaded pre-built wheels", sorted(glob.glob(f"{A.wheels}/*.whl"))),
                         ("Drive wheel cache", sorted(glob.glob(f"{cache}/*.whl")))):
        if len(wheels) >= 2 and not method:
            try:
                pip_wheels(wheels)
                method = name if fused_ok() else None
            except Exception as e:  # noqa: BLE001 - try the next source
                log(f"{name}: {e!r}")
    if not method:
        event("no working pre-built wheel: building mamba-ssm for this GPU")
        pip_wheels(build_wheels(f"{WORK}/wheels_built"))
        method = "source build" if fused_ok() else None
        if method:
            for w in glob.glob(f"{WORK}/wheels_built/*.whl"):
                try:
                    copy_atomic(w, f"{cache}/{os.path.basename(w)}")
                except OSError as e:
                    log(f"wheel cache copy: {e}")
    if not method:
        raise RuntimeError("fused selective scan unavailable: the portable scan would cost several times the units")
    STATUS["mamba"] = method
    event(f"FUSED SELECTIVE SCAN ACTIVE via {method}")
    return code


# ---------------------------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------------------------
def write_config(path, total, curriculum, batch, accum, ckpt, **train):
    import yaml
    cfg = {"extends": A.base_config, "seed": A.seed,
           "train": {"max_steps": total, "batch_size": batch, "grad_accum_steps": accum,
                     "activation_checkpointing": bool(ckpt), **train},
           "data": {"num_workers": A.num_workers},
           "curriculum": curriculum}
    if A.rehearsal:
        cfg["device"] = "cpu"
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return path


def stages(total):
    """Fixed stabilize (contrastive/adversarial off), joint_short at short_len, the last long_fraction at long_len."""
    a = A.stabilize
    c = int(round(total * A.long_fraction / 50) * 50) if A.long_fraction > 0 else 0
    if A.rehearsal:
        c = int(round(total * A.long_fraction))
    out = [{"name": "stabilize", "max_length": A.short_len, "steps": a,
            "loss_scales": {"lambda_nce": 0.0, "lambda_supcon": 0.0, "lambda_dom": 0.0}, "grl_scale": 0.0},
           {"name": "joint_short", "max_length": A.short_len, "steps": total - a - c, "loss_scales": {}, "grl_scale": 1.0}]
    if c:
        out.append({"name": "long_context", "max_length": A.long_len, "steps": c, "loss_scales": {}, "grl_scale": 1.0})
    assert sum(s["steps"] for s in out) == total and min(s["steps"] for s in out) > 0, out
    return out


def train(code, base, cfg, data, run_name, resume=False, until=None, log_name="train"):
    """Run `helix train` in its own process group; returns (rc, tail of its output)."""
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    log_path = f"{WORK}/logs/{log_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    cmd = (f"cd '{code}' && exec {sys.executable} -m helix.cli --base-dir '{base}' train --config '{cfg}' "
           f"--data '{data}' --run-name '{run_name}'" + (" --resume" if resume else "")
           + (f" --until-step {until}" if until else ""))
    log(f"train: {cmd}")
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        TRAINER["proc"] = proc
        rc = proc.wait()
        TRAINER["proc"] = None
    with open(log_path, errors="replace") as fh:
        tail = fh.read()[-4000:]
    log(f"train rc={rc} ({log_name}); tail:\n{tail[-1200:]}")
    return rc, tail


def oom(tail):
    return "out of memory" in tail.lower() or "outofmemoryerror" in tail.lower()


def stage_timing(code, options=None):
    """Pick the micro-batch option and measure s/step at both lengths on a corpus slice."""
    status(stage="timing")
    gpu_gb = STATUS["env"]["gpu_gb"] or 0
    options = options or [("32x1", 32, 1, False), ("16x2", 16, 2, False), ("16x2_ckpt", 16, 2, True)]
    if A.rehearsal:
        options = [("8x1", 8, 1, False)] if A.v2 else [("32x1", 32, 1, False)]
    ts, tl = A.timing_short, A.timing_long
    results = {}
    for name, batch, accum, ckpt in options:
        base = f"{WORK}/timing_{name}"
        shutil.rmtree(base, ignore_errors=True)
        cfg = write_config(f"{WORK}/timing_{name}.yaml", ts + tl,
                           [{"name": "short", "max_length": A.short_len, "steps": ts, "loss_scales": {}, "grl_scale": 1.0},
                            {"name": "long", "max_length": A.long_len, "steps": tl, "loss_scales": {}, "grl_scale": 1.0}],
                           batch, accum, ckpt, log_every=5 if not A.rehearsal else 1, ckpt_every=10**6, eval_every=10**6,
                           scheduler={"warmup_steps": A.warmup, **({"name": "constant"} if A.v2 else {})})
        rc, tail = train(code, base, cfg, SLICE, f"timing-{name}", log_name=f"timing_{name}")
        rows = last_rows(f"{base}/results/runs/timing-{name}/metrics.jsonl")
        if rc != 0:
            results[name] = {"ok": False, "oom": oom(tail), "tail": tail[-600:]}
            event(f"timing {name}: failed (oom={oom(tail)})")
            if not oom(tail):
                raise RuntimeError(f"timing run {name} failed without an out-of-memory error:\n{tail[-1500:]}")
            continue

        def med(lo, hi, key="time_step_s"):
            vals = [r[key] for r in rows if lo <= r["step"] < hi and r.get(key) is not None]
            return statistics.median(vals) if vals else None

        t_s, t_l = med(ts * 2 // 3, ts), med(ts + tl // 3, ts + tl)
        peak = max([r.get("vram_gb") or 0 for r in rows if r["step"] >= ts] or [0])
        cr = med(ts * 2 // 3, ts, "compression_ratio")
        results[name] = {"ok": True, "t_short_s": t_s, "t_long_s": t_l, "peak_long_gb": peak, "compression_ratio": cr,
                         "batch": batch, "accum": accum, "ckpt": ckpt}
        event(f"timing {name}: {t_s:.3f} s/step at {A.short_len}, {t_l:.3f} at {A.long_len}, "
              f"peak {peak:.1f} GB at {A.long_len} (GPU {gpu_gb} GB), compression {cr}")
        if A.rehearsal or peak <= A.mem_fraction * gpu_gb:
            STATUS["timing"] = results
            return results[name]
        event(f"timing {name}: peak {peak:.1f} GB > {A.mem_fraction:.0%} of the GPU: next option")
    STATUS["timing"] = results
    raise RuntimeError(f"no micro-batch option fits: {json.dumps(results)[:1500]}")


def save_plan(plan):
    with open(f"{WORK}/plan.json.tmp", "w") as fh:
        json.dump(plan, fh, indent=1)
    os.replace(f"{WORK}/plan.json.tmp", f"{WORK}/plan.json")
    status(plan=plan)
    mirror_once()


def steps_for_budget(per_step, start_step, restart_s):
    """Total steps that fit in the units left minus reserve, export and restart time."""
    end_s = 480 if not A.rehearsal else 0       # export, PC download, release
    budget_s = (units_left() - A.reserve) / A.rate * 3600 - end_s - restart_s
    n = start_step + int(budget_s / (per_step * A.overhead))
    total = n // A.eval_every * A.eval_every
    if A.max_total:
        total = min(total, A.max_total)
    return total, budget_s


def ckpt_state(path):
    import torch
    return (torch.load(path, map_location="cpu", weights_only=False).get("train_state") or {})


def restore_from_drive():
    """A new VM: bring the run's plan, checkpoints and metrics back from Drive."""
    src = RESTORE_FROM
    if os.path.exists(f"{CKPT}/latest.pt") or not os.path.exists(f"{src}/checkpoints/latest.pt"):
        return
    for n in ("latest.pt", "best.pt"):
        if os.path.exists(f"{src}/checkpoints/{n}"):
            copy_atomic(f"{src}/checkpoints/{n}", f"{CKPT}/{n}")
    for p in glob.glob(f"{src}/results/*"):
        if os.path.isfile(p):
            copy_atomic(p, f"{RES}/{os.path.basename(p)}")
    if os.path.exists(f"{src}/plan.json"):
        copy_atomic(f"{src}/plan.json", f"{WORK}/plan.json")
    st = ckpt_state(f"{CKPT}/latest.pt")
    best = ckpt_state(f"{CKPT}/best.pt") if os.path.exists(f"{CKPT}/best.pt") else {}
    STATUS["restored"] = {"from": src, "latest_step": st.get("step"), "best_step": best.get("step"),
                          "best_metric": best.get("best_metric")}
    event(f"restored the run from {src} (latest step {st.get('step')}, best.pt step {best.get('step')})")


def export(final_tag_path, tag_name="final"):
    """Weights-only best/final copies for the matched fine-tuning + final_summary.json."""
    import torch
    status(stage="export")
    os.makedirs(f"{WORK}/export", exist_ok=True)
    summary = {"plan": STATUS.get("plan"), "p2_plan": STATUS.get("p2_plan"), "restored": STATUS.get("restored"),
               "timing": STATUS.get("timing"), "env": STATUS.get("env"),
               "mamba": STATUS.get("mamba"), "events": STATUS["events"], "exports": {},
               "val": last_rows(f"{RES}/metrics.jsonl", "val"), "stop_reason": STOP["reason"]}
    for tag, src in (("best", f"{CKPT}/best.pt"), (tag_name, final_tag_path)):
        if not src or not os.path.exists(src):
            continue
        dst = f"{WORK}/export/{A.run_name}__{tag}.pt"
        payload = torch.load(src, map_location="cpu", weights_only=False)
        slim = {k: payload.get(k) for k in ("helix_version", "created_at", "run_id", "train_state", "config",
                                            "model", "manifest_hashes", "env")}
        torch.save(slim, dst + ".part")
        os.replace(dst + ".part", dst)
        state = slim["train_state"] or {}
        summary["exports"][tag] = {"file": os.path.basename(dst), "bytes": os.path.getsize(dst),
                                   "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest(),
                                   "step": state.get("step"), "best_step": state.get("best_step"),
                                   "best_metric": state.get("best_metric")}
        log(f"export {tag}: {summary['exports'][tag]}")
    summary["units_used_est"] = round(units_used(), 2)
    with open(f"{WORK}/final_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    mirror_once()
    return summary


def release(state):
    """Wait for the PC to fetch the outputs (it writes PC_FETCHED, then stops the VM), else release it here."""
    status(state=state, stage="release_wait")
    deadline = time.time() + A.release_after_min * 60
    while time.time() < deadline and not os.path.exists(f"{WORK}/PC_FETCHED"):
        time.sleep(15)
    mirror_once()
    if A.rehearsal or A.no_self_release:
        log("no self-release (rehearsal or browser notebook)")
        return
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    log(f"releasing the VM (TBE_RUNTIME_ADDR={'set' if addr else 'missing'})")
    status(stage="releasing")
    if addr:
        try:
            req = urllib.request.Request(f"http://{addr}/unassign", method="POST")
            urllib.request.urlopen(req, timeout=60)
        except Exception as e:  # noqa: BLE001 - nothing else to do
            log(f"unassign: {e!r}")


# ---------------------------------------------------------------------------------------------
# Phase 2: continued pre-training (planning/PHASE2_PREREG.md)
# ---------------------------------------------------------------------------------------------
P2_PLAN = f"{WORK}/p2_plan.json"


def restore_p2():
    """Phase-2 progress from --run-drive if it exists, else phase 1's step-<restart> checkpoint (--restore-from).

    Phase 1's metrics.jsonl also holds rows past its last checkpoint (steps it trained after the save and
    then lost with the VM); those rows are dropped from the working copy (the Drive original is untouched).
    """
    if os.path.exists(f"{CKPT}/latest.pt"):
        return
    from_p2 = os.path.exists(f"{RUN_DRIVE}/checkpoints/latest.pt")
    src = RUN_DRIVE if from_p2 else RESTORE_FROM
    if not os.path.exists(f"{src}/checkpoints/latest.pt"):
        raise RuntimeError(f"no checkpoint to continue: {src}/checkpoints/latest.pt is missing")
    for n in ("latest.pt", "best.pt"):
        if os.path.exists(f"{src}/checkpoints/{n}"):
            copy_atomic(f"{src}/checkpoints/{n}", f"{CKPT}/{n}")
    for p in glob.glob(f"{src}/results/*"):
        if os.path.isfile(p):
            copy_atomic(p, f"{RES}/{os.path.basename(p)}")
    for n in ("plan.json", "p2_plan.json"):
        if os.path.exists(f"{src}/{n}"):
            copy_atomic(f"{src}/{n}", f"{WORK}/{n}")
    st = ckpt_state(f"{CKPT}/latest.pt")
    dropped = 0
    metrics = f"{RES}/metrics.jsonl"
    if os.path.exists(metrics):
        keep = []
        with open(metrics) as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # a checkpoint at step N holds steps 0..N-1: a row logged at step N or later is from after the save
                if row.get("step") is not None and row["step"] >= st.get("step", 0):
                    dropped += 1
                    continue
                keep.append(line if line.endswith("\n") else line + "\n")
        with open(metrics + ".tmp", "w") as fh:
            fh.writelines(keep)
        os.replace(metrics + ".tmp", metrics)
    best = ckpt_state(f"{CKPT}/best.pt") if os.path.exists(f"{CKPT}/best.pt") else {}
    STATUS["restored"] = {"from": src, "phase2_progress": from_p2, "latest_step": st.get("step"),
                          "best_step": best.get("step"), "best_metric": best.get("best_metric"),
                          "metrics_rows_dropped_past_checkpoint": dropped}
    event(f"restored from {src} (latest step {st.get('step')}, best.pt step {best.get('step')}, "
          f"{dropped} metrics rows past the checkpoint dropped)")


def p2_stages(end, long_steps):
    """Phase 1's realized curriculum, then phase 2 (short context, then the last long_steps at --long-len)."""
    r, l1 = A.p2_restart_step, A.p2_phase1_long_start
    out = [{"name": "stabilize", "max_length": A.short_len, "steps": A.stabilize,
            "loss_scales": {"lambda_nce": 0.0, "lambda_supcon": 0.0, "lambda_dom": 0.0}, "grl_scale": 0.0},
           {"name": "joint_short", "max_length": A.short_len, "steps": l1 - A.stabilize, "loss_scales": {},
            "grl_scale": 1.0},
           {"name": "long_context", "max_length": A.long_len, "steps": r - l1, "loss_scales": {}, "grl_scale": 1.0},
           {"name": "p2_joint_short", "max_length": A.short_len, "steps": end - r - long_steps, "loss_scales": {},
            "grl_scale": 1.0},
           {"name": "p2_long_context", "max_length": A.long_len, "steps": long_steps, "loss_scales": {},
            "grl_scale": 1.0}]
    assert sum(s["steps"] for s in out) == end and min(s["steps"] for s in out) > 0, out
    return out


def p2_config(plan):
    sched = {"name": "wsd", "warmup_steps": A.warmup, "min_lr_ratio": 0.1, "restart_step": A.p2_restart_step,
             "base_total_steps": A.p2_base_total, "rewarm_steps": A.p2_rewarm, "peak_ratio": A.p2_peak_ratio,
             "decay_steps": plan["decay_steps"]}
    return write_config(f"{WORK}/g4_p2_run.yaml", plan["end"], p2_stages(plan["end"], plan["long_steps"]),
                        plan["batch"], plan["accum"], plan["ckpt"], scheduler=sched, eval_every=A.eval_every,
                        ckpt_every=plan["ckpt_every"], log_every=50 if not A.rehearsal else 2)


def p2_replan(plan, step, t_short, reason):
    """Size phase 2 from the units left. The end (and with it the decay and the long stage) may move only
    while the run has not reached the decay start; the re-warm and the stable LR never change."""
    r = A.p2_restart_step
    lf, df = A.p2_long_fraction, A.p2_decay_frac
    budget_s = (units_left() - A.reserve) / A.rate * 3600 - (0 if A.rehearsal else 420)  # export, mirror, restart
    avg = (1 - lf) * t_short + lf * A.p2_t_long
    end = step + int(max(0.0, budget_s) / (avg * A.overhead))
    end = end // A.eval_every * A.eval_every
    if A.max_total:
        end = min(end, A.max_total)
    n = end - r
    long_steps = max(50, int(round(n * lf / 50)) * 50) if not A.rehearsal else max(2, int(round(n * lf)))
    decay = max(500, int(round(n * df / 50)) * 50) if not A.rehearsal else max(4, int(round(n * df)))
    new = {"end": end, "max_steps": end, "long_steps": long_steps, "decay_steps": decay,
           "decay_start": end - decay, "long_start": end - long_steps, "t_short_s": t_short, "t_long_s": A.p2_t_long,
           "s_per_step": avg, "units_left_at_plan": round(units_left(), 2), "budget_h": round(budget_s / 3600, 2)}
    if plan is None:
        base = json.load(open(f"{WORK}/plan.json")) if os.path.exists(f"{WORK}/plan.json") else {}
        plan = {"phase": 2, "created": now(), "restart_step": r, "base_total_steps": A.p2_base_total,
                "peak_ratio": A.p2_peak_ratio, "rewarm_steps": A.p2_rewarm, "decay_frac": df, "long_fraction": lf,
                "eval_every": A.eval_every, "ckpt_every": A.ckpt_every or 500, "seed": A.seed,
                "batch": base.get("batch", 16), "accum": base.get("accum", 2), "ckpt": base.get("ckpt", False),
                "code_zip": A.code_zip, "changes": []}
        if n < A.p2_min_steps or new["decay_start"] < r + A.p2_rewarm + (500 if not A.rehearsal else 2):
            raise RuntimeError(f"only {n} phase-2 steps fit in {units_left():.1f} units (minimum {A.p2_min_steps})")
        plan.update(new)
        plan["changes"].append(f"{now()} {reason}: end {end} ({n} phase-2 steps), decay from {new['decay_start']}, "
                               f"{A.long_len} tokens from {new['long_start']}, {avg:.3f} s/step")
        return plan
    if step >= plan["decay_start"] - (200 if not A.rehearsal else 1):
        plan["changes"].append(f"{now()} {reason}: in or near the decay (step {step}); end {plan['end']} kept")
        return plan
    if new["decay_start"] < max(step, r + A.p2_rewarm) + (500 if not A.rehearsal else 2):
        plan["changes"].append(f"{now()} {reason}: units left ({units_left():.1f}) would put the decay before the "
                               f"current step; starting the decay now")
        new_end = (max(step, r + A.p2_rewarm) + 500) // A.eval_every * A.eval_every + A.eval_every
        n = new_end - r
        new.update({"end": new_end, "max_steps": new_end, "decay_steps": new_end - max(step, r + A.p2_rewarm) - 100,
                    "long_steps": max(50, int(round(n * lf / 50)) * 50)})
        new["decay_start"], new["long_start"] = new_end - new["decay_steps"], new_end - new["long_steps"]
    if new["end"] != plan["end"]:
        plan["changes"].append(f"{now()} {reason}: end {plan['end']} -> {new['end']}, decay from {new['decay_start']}, "
                               f"{A.long_len} tokens from {new['long_start']} ({t_short:.3f} s/step at {A.short_len})")
    plan.update(new)
    return plan


def save_p2_plan(plan):
    with open(P2_PLAN + ".tmp", "w") as fh:
        json.dump(plan, fh, indent=1)
    os.replace(P2_PLAN + ".tmp", P2_PLAN)
    STATUS["p2_plan"] = plan
    status(plan=plan)
    mirror_once()


def budget_init():
    """Size from the run's budget, not the account balance (a collaborator's account may hold far more).
    Units used by earlier sessions come from the ledger on Drive, so a restart cannot overspend."""
    if not A.budget_total:
        return
    src = f"{RUN_DRIVE}/p2_budget.json"
    prev = json.load(open(src)) if os.path.exists(src) else {}
    sessions = dict(prev.get("sessions", {}))
    spent = round(sum(x.get("units_used_est", 0.0) for x in sessions.values()), 3)
    left = A.budget_total - spent
    eff = min(A.balance, left)
    LEDGER.update({"budget_total": A.budget_total, "sessions": sessions})
    LEDGER["sessions"][SESSION_ID] = {"started": now(), "balance_entered": A.balance,
                                      "budget_left_at_start": round(left, 3), "units_used_est": PRE_DRIVER_UNITS}
    STATUS["budget"] = {"total": A.budget_total, "spent_before": spent, "earlier_sessions": len(sessions) - 1,
                        "balance_entered": A.balance, "sized_from": round(eff, 3)}
    A.balance = eff
    STATUS["launch_balance"] = eff
    event(f"budget {A.budget_total} units: {spent} spent in {len(sessions) - 1} earlier session(s); balance entered "
          f"{STATUS['budget']['balance_entered']}; sizing this session from {eff:.2f} units")
    if eff < 2:
        raise RuntimeError(f"budget used up: {spent} of {A.budget_total} units spent")


def main_p2():
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    budget_init()
    status(stage="start", phase=2)
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=mirror_loop, daemon=True).start()
    unpack_thread, unpack = stage_inputs()
    code = stage_install()
    unpack_thread.join()
    if "error" in unpack:
        raise RuntimeError(f"inputs: {unpack['error']}")
    restore_p2()
    r = A.p2_restart_step
    step = ckpt_state(f"{CKPT}/latest.pt").get("step", 0)
    plan = json.load(open(P2_PLAN)) if os.path.exists(P2_PLAN) else None
    if plan is None and step != r:
        raise RuntimeError(f"phase 2 must start from step {r}; the checkpoint is at step {step}")
    if step < r:
        raise RuntimeError(f"checkpoint step {step} is before the phase-2 restart step {r}")
    plan = p2_replan(plan, step, (plan or {}).get("t_short_real_s") or A.p2_t_short,
                     "launch" if plan is None else "restart on a new VM")
    if A.ckpt_every:
        plan["ckpt_every"] = A.ckpt_every
    save_p2_plan(plan)
    event(f"phase-2 plan: end {plan['end']}, decay from {plan['decay_start']}, {A.long_len} tokens from "
          f"{plan['long_start']}, {plan['units_left_at_plan']} units left")
    retries = 0
    while True:
        final = f"{CKPT}/step_{plan['end']}.pt"
        step = ckpt_state(f"{CKPT}/latest.pt").get("step", 0)
        if os.path.exists(final) or step >= plan["end"]:
            break
        until = r + A.p2_replan_after if not plan.get("measured") and step < r + A.p2_replan_after else None
        status(stage="phase2")
        rc, tail = train(code, BASE, p2_config(plan), CORPUS, A.run_name, resume=True, until=until, log_name="p2")
        if STOP["reason"]:
            break
        if rc == 0 and until:
            rows = [x for x in last_rows(f"{RES}/metrics.jsonl") if r + 200 <= x["step"] <= until]
            if len(rows) >= 2 and rows[-1]["step"] > rows[0]["step"]:
                t = (rows[-1]["time"] - rows[0]["time"]) / (rows[-1]["step"] - rows[0]["step"])
                plan["t_short_real_s"] = t
                plan = p2_replan(plan, until, t, "measured")
            plan["measured"] = True
            save_p2_plan(plan)
            event(f"phase-2 re-plan after {A.p2_replan_after} steps: end {plan['end']}, decay from "
                  f"{plan['decay_start']} ({plan.get('t_short_real_s', 0):.3f} s/step measured)")
            continue
        if rc == 0 and os.path.exists(final):
            break
        retries += 1
        if retries > 2:
            raise RuntimeError(f"phase 2 failed {retries} times (rc {rc}):\n{tail[-1500:]}")
        if oom(tail) and not plan["ckpt"]:
            plan["ckpt"] = True
            plan["changes"].append(f"{now()} out of memory -> activation checkpointing on")
            save_p2_plan(plan)
        event(f"phase 2 exited rc {rc}; retry {retries} (activation checkpointing {plan['ckpt']})")
    slim_best_if_changed()
    mirror_once()
    final = f"{CKPT}/step_{plan['end']}.pt"
    reached = ckpt_state(f"{CKPT}/latest.pt").get("step", 0) >= plan["end"]
    summary = export(final if os.path.exists(final) else f"{CKPT}/latest.pt")
    state = "done" if (os.path.exists(final) or reached) and not STOP["reason"] else "stopped"
    event(f"{state}: phase 2 exports {list(summary['exports'])}, about {units_used():.1f} units used since launch")
    release(state)


# ---------------------------------------------------------------------------------------------
# HELIX final (--v2): one warmup-stable-decay run split over Colab accounts (docs/HELIX_FINAL_PREREG.md)
# ---------------------------------------------------------------------------------------------
V2_OPTIONS = [
    ("64x1", 64, 1, False),
    ("32x2", 32, 2, False),
    ("32x2_ckpt", 32, 2, True),
    ("16x4", 16, 4, False),
    ("16x4_ckpt", 16, 4, True),
    ("8x8_ckpt", 8, 8, True),
]


def v2_step():
    return ckpt_state(f"{CKPT}/latest.pt").get("step", 0) if os.path.exists(f"{CKPT}/latest.pt") else 0


def v2_trim_metrics(step):
    """Drop metrics rows logged at or after the checkpoint step (trained, then lost with a VM)."""
    metrics, keep, dropped = f"{RES}/metrics.jsonl", [], 0
    if not os.path.exists(metrics):
        return 0
    with open(metrics) as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("step") is not None and row["step"] >= step:
                dropped += 1
                continue
            keep.append(line if line.endswith("\n") else line + "\n")
    with open(metrics + ".tmp", "w") as fh:
        fh.writelines(keep)
    os.replace(metrics + ".tmp", metrics)
    return dropped


def v2_restore():
    """This run's own Drive folder (--run-drive) if it has a checkpoint, else --restore-from (the previous account)."""
    if os.path.exists(f"{CKPT}/latest.pt"):
        st = ckpt_state(f"{CKPT}/latest.pt")
        v2_trim_metrics(st.get("step", 0))
        return
    src = RUN_DRIVE if os.path.exists(f"{RUN_DRIVE}/checkpoints/latest.pt") else RESTORE_FROM
    if not os.path.exists(f"{src}/checkpoints/latest.pt"):
        if A.role == "final":
            raise RuntimeError(f"--role final needs a checkpoint: {src}/checkpoints/latest.pt is missing")
        return  # a fresh run
    for n in ("latest.pt", "best.pt"):
        if os.path.exists(f"{src}/checkpoints/{n}"):
            copy_atomic(f"{src}/checkpoints/{n}", f"{CKPT}/{n}")
    for p in glob.glob(f"{src}/results/*"):
        if os.path.isfile(p):
            copy_atomic(p, f"{RES}/{os.path.basename(p)}")
    if os.path.exists(f"{src}/plan.json"):
        copy_atomic(f"{src}/plan.json", f"{WORK}/plan.json")
    st = ckpt_state(f"{CKPT}/latest.pt")
    dropped = v2_trim_metrics(st.get("step", 0))
    best = ckpt_state(f"{CKPT}/best.pt") if os.path.exists(f"{CKPT}/best.pt") else {}
    STATUS["restored"] = {"from": src, "latest_step": st.get("step"), "best_step": best.get("step"),
                          "best_metric": best.get("best_metric"), "metrics_rows_dropped_past_checkpoint": dropped}
    event(f"restored from {src} (latest step {st.get('step')}, best.pt step {best.get('step')}, "
          f"{dropped} metrics rows past the checkpoint dropped)")


def v2_check_backbone(code):
    """--no-mamba is only allowed for an attention-only backbone (no SSM block would fall back to a slow scan)."""
    probe = ("from helix.config.loader import load_config; b = load_config('%s').model.backbone; "
             "print('BACKBONE', b.attn_every, b.attn_window, b.n_blocks, b.hidden_size)" % A.base_config)
    out = run(f"cd '{code}' && {sys.executable} -c \"{probe}\"").stdout
    line = next((x for x in out.splitlines() if x.startswith("BACKBONE")), "")
    STATUS["backbone"] = line
    if A.no_mamba and not line.startswith("BACKBONE 1 "):
        raise RuntimeError(f"--no-mamba needs attn_every 1 in {A.base_config}: {line or out[-400:]}")


def v2_shape(total, step=0, long_steps=None):
    """Total, decay and long-context stage; a short budget shortens the decay instead of skipping it."""
    r = 1 if A.rehearsal else 50
    decay = max(r, int(round(total * A.decay_frac / r)) * r)
    if long_steps is None:
        long_steps = int(round(total * A.long_fraction / r)) * r
    long_steps = max(r, int(round(long_steps / r)) * r)
    floor_start = step + (2 if A.rehearsal else A.replan_margin)
    if total - decay < floor_start:
        decay = total - floor_start
        long_steps = min(long_steps, decay)
    if decay < r or total - long_steps <= A.stabilize:
        raise RuntimeError(f"too few steps for a decay: total {total}, step {step}")
    return {"total": total, "max_steps": total, "decay_steps": decay, "long_steps": long_steps,
            "decay_start": total - decay, "long_start": total - long_steps}


def v2_config(plan):
    a = A.stabilize
    cur = [{"name": "stabilize", "max_length": A.short_len, "steps": a, "loss_scales": {"lambda_dom": 0.0},
            "grl_scale": 0.0},
           {"name": "joint_short", "max_length": A.short_len, "steps": plan["total"] - a - plan["long_steps"],
            "loss_scales": {}, "grl_scale": 1.0},
           {"name": "long_context", "max_length": A.long_len, "steps": plan["long_steps"], "loss_scales": {},
            "grl_scale": 1.0}]
    assert sum(s["steps"] for s in cur) == plan["total"] and min(s["steps"] for s in cur) > 0, cur
    sched = {"name": "wsd", "warmup_steps": A.warmup, "restart_step": 0, "rewarm_steps": A.warmup,
             "base_total_steps": 0, "peak_ratio": 1.0, "decay_steps": plan["decay_steps"], "min_lr_ratio": 0.1}
    return write_config(f"{WORK}/v2_run.yaml", plan["total"], cur, plan["batch"], plan["accum"], plan["ckpt"],
                        scheduler=sched, eval_every=A.eval_every, ckpt_every=plan["ckpt_every"],
                        log_every=50 if not A.rehearsal else 2)


def v2_measure(lo, hi):
    """Seconds per step over the train rows in [lo, hi] (one trainer process; evals and checkpoints included)."""
    rows = [r for r in last_rows(f"{RES}/metrics.jsonl") if lo <= r["step"] <= hi and r.get("time") is not None]
    if len(rows) < 2 or rows[-1]["step"] <= rows[0]["step"]:
        return None
    return (rows[-1]["time"] - rows[0]["time"]) / (rows[-1]["step"] - rows[0]["step"])


def v2_budget_s(restarts):
    end_s = 0 if A.rehearsal else 480  # export, PC download, release
    return (units_left() - A.reserve) / A.rate * 3600 - end_s - restarts * A.restart_s


def v2_stable_target(step, t, gran=None):
    """Last step this account pays for at t s/step (chunk restarts included), on a checkpoint/eval boundary."""
    g = gran or A.eval_every
    n = 0
    for _ in range(3):
        n = int(max(0.0, v2_budget_s(1 + n // A.chunk)) / (t * A.overhead))
    return (step + n) // g * g


def v2_final_plan(plan, step, t_s, reason):
    """End of the run from this account's units. It moves only before the decay; from then on it is fixed."""
    if plan.get("final") and step >= plan["decay_start"] - A.replan_margin:
        return plan
    lf, t_l = A.long_fraction, t_s * plan["ratio_long_short"]
    total = plan["total"]
    for _ in range(3):  # restarts: one per chunk before the decay, one for the decay
        restarts = 1 + max(0, int(total * (1 - A.decay_frac)) - step) // A.chunk
        budget = max(0.0, v2_budget_s(restarts)) / A.overhead
        total = int((budget + step * t_s) / ((1 - lf) * t_s + lf * t_l))  # (T(1-lf) - step) t_s + lf T t_l = budget
    long_steps = None
    if total - step < 3 * A.replan_margin:  # fallback (few units): the long stage is lf of the steps left, not of T
        n = int(budget / ((1 - lf) * t_s + lf * t_l))
        total, long_steps = step + n, lf * n
        plan["changes"].append(f"{now()} {reason}: few units left, so the {A.long_len}-token stage is {lf} of the "
                               f"{n} steps left (not of the total) and the decay may be shortened")
    total = total // A.eval_every * A.eval_every
    if A.max_total:
        total = min(total, A.max_total)
    new = v2_shape(total, step, long_steps)
    old = plan.get("total")
    plan.update(new)
    plan.update({"final": True, "t_short_s_at_plan": t_s, "t_long_s_at_plan": t_l,
                 "units_left_at_plan": round(units_left(), 2)})
    plan["changes"].append(f"{now()} {reason}: end {old} -> {total}, decay from {new['decay_start']}, {A.long_len} tokens "
                           f"from {new['long_start']} ({t_s:.3f} s/step at {A.short_len}, {units_left():.1f} units left)")
    return plan


def main_v2():
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    status(stage="start", phase="v2", role=A.role)
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=mirror_loop, daemon=True).start()
    unpack_thread, unpack = stage_inputs()
    code = stage_install()
    if not A.rehearsal:
        v2_check_backbone(code)
    unpack_thread.join()
    if "error" in unpack:
        raise RuntimeError(f"inputs: {unpack['error']}")
    v2_restore()
    plan = json.load(open(f"{WORK}/plan.json")) if os.path.exists(f"{WORK}/plan.json") else None
    step = v2_step()
    if plan is None:
        if step or A.role != "stable":
            raise RuntimeError(f"no plan.json (step {step}, role {A.role}): a fresh run starts with --role stable")
        opts = [o for o in V2_OPTIONS if o[0] not in ("64x1", "32x2")] if (STATUS["env"].get("gpu_gb") or 0) < 45 else V2_OPTIONS
        timing = stage_timing(code, opts)
        lf = A.long_fraction
        per = (1 - lf) * timing["t_short_s"] + lf * timing["t_long_s"]
        units = A.plan_units or (units_left() - A.reserve)
        total = int(units / A.rate * 3600 / (per * A.overhead)) // A.eval_every * A.eval_every
        if A.max_total:
            total = min(total, A.max_total)
        if total < A.min_total:
            raise RuntimeError(f"only {total} steps fit in {units:.1f} units; minimum {A.min_total}")
        plan = {"phase": "v2", "created": now(), "seed": A.seed, "run_name": A.run_name, "base_config": A.base_config,
                "batch": timing["batch"], "accum": timing["accum"], "ckpt": timing["ckpt"], "warmup": A.warmup,
                "stabilize": A.stabilize, "eval_every": A.eval_every,
                "ckpt_every": int(max(100, 600 / timing["t_short_s"] // 100 * 100)) if not A.rehearsal else 10,
                "long_fraction": lf, "decay_frac": A.decay_frac,
                "ratio_long_short": timing["t_long_s"] / timing["t_short_s"],
                "t_short_timing_s": timing["t_short_s"], "t_long_timing_s": timing["t_long_s"], "plan_units": units,
                "provisional_total": total, "final": False, "changes": [], "sessions": [], "measured": []}
        plan.update(v2_shape(total))
        event(f"provisional plan: {total} steps from {units:.1f} usable units ({per:.3f} s/step from the timing run), "
              f"decay from {plan['decay_start']}")
    else:  # a resumed run keeps the plan's shape whatever this launch passed
        for arg, key in (("stabilize", "stabilize"), ("warmup", "warmup"), ("long_fraction", "long_fraction"),
                         ("decay_frac", "decay_frac"), ("eval_every", "eval_every"), ("base_config", "base_config"),
                         ("seed", "seed")):
            if getattr(A, arg) != plan[key]:
                event(f"--{arg.replace('_', '-')} {getattr(A, arg)} ignored: the plan has {plan[key]}")
                setattr(A, arg, plan[key])
    if A.ckpt_every:
        plan["ckpt_every"] = A.ckpt_every
    plan["sessions"].append({"started": now(), "role": A.role, "balance": A.balance, "rate": A.rate,
                             "gpu": (STATUS.get("env") or {}).get("gpu"), "start_step": step, "run_drive": RUN_DRIVE,
                             "bundle": (STATUS.get("env") or {}).get("bundle")})
    save_plan(plan)
    t_s = (plan["measured"][-1][2] if plan["measured"] else None) or plan["t_short_timing_s"]
    measured_here, retries, target = False, 0, None
    while True:
        step = v2_step()
        if A.role == "stable":
            if step < A.measure_steps and not plan["measured"]:
                until = min(A.measure_steps, plan["decay_start"] - A.replan_margin)
            else:
                gran = plan.get("ckpt_every") or A.eval_every
                target = min(v2_stable_target(step, t_s, gran=gran),
                             (plan["decay_start"] - A.replan_margin) // gran * gran)
                if target - step < (gran if not A.rehearsal else 1):
                    break
                until = min(target, step + A.chunk)
        else:
            if not measured_here and step + A.measure_final < plan["decay_start"] - A.replan_margin:
                until = step + A.measure_final
            else:
                plan = v2_final_plan(plan, step, t_s, "measured on this account" if measured_here else "launch")
                save_plan(plan)
                in_decay = step >= plan["decay_start"] - A.replan_margin
                until = plan["total"] if in_decay else min(plan["total"], step + A.chunk)
                if step >= plan["total"]:
                    break
        status(stage="train", until=until)
        rc, tail = train(code, BASE, v2_config(plan), CORPUS, A.run_name, resume=step > 0, until=until,
                         log_name=f"v2_{A.role}")
        if STOP["reason"]:
            break
        if rc == 0:
            retries = 0
            new = v2_step()
            hi = min(new, plan["long_start"] - 1)
            t = v2_measure(step + max(1 if A.rehearsal else 200, (hi - step) // 2), hi) if hi > step else None
            if t:
                t_s, measured_here = t, True
                plan["measured"].append([step, new, round(t, 4), now(), A.role])
            plan["sessions"][-1].update({"end_step": new, "units_used_est": round(units_used(), 2)})
            save_plan(plan)
            if A.role == "final" and new >= plan["total"]:
                break
            continue
        retries += 1
        if retries > 4:
            raise RuntimeError(f"training failed {retries} times (rc {rc}):\n{tail[-1500:]}")
        if oom(tail):
            if not plan["ckpt"]:
                plan["ckpt"] = True
                plan["changes"].append(f"{now()} out of memory -> activation checkpointing on")
            elif plan["batch"] > 8:
                plan["batch"] //= 2
                plan["accum"] *= 2
                plan["changes"].append(
                    f"{now()} out of memory -> micro-batch {plan['batch']}x{plan['accum']} (ckpt on)"
                )
            save_plan(plan)
        event(
            f"trainer exited rc {rc}; retry {retries} "
            f"(batch {plan['batch']}x{plan['accum']}, activation checkpointing {plan['ckpt']})"
        )
    slim_best_if_changed()
    mirror_once()
    step = v2_step()
    if A.role == "final":
        final = f"{CKPT}/step_{plan['total']}.pt"
        summary = export(final if os.path.exists(final) else f"{CKPT}/latest.pt")
        state = "done" if step >= plan["total"] and not STOP["reason"] else "stopped"
    else:
        summary = export(f"{CKPT}/latest.pt", tag_name=f"stable_step{step}")
        state = "done" if not STOP["reason"] else "stopped"
    plan["sessions"][-1].update({"ended": now(), "end_step": step, "state": state, "units_used_est": round(units_used(), 2)})
    save_plan(plan)
    event(f"{state} ({A.role}): step {step} of {plan['total']}, exports {list(summary['exports'])}, "
          f"about {units_used():.1f} units used since launch")
    release(state)


# ---------------------------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------------------------
def main():
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    status(stage="start")
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=mirror_loop, daemon=True).start()
    unpack_thread, unpack = stage_inputs()
    code = stage_install()
    unpack_thread.join()
    if "error" in unpack:
        raise RuntimeError(f"inputs: {unpack['error']}")
    restore_from_drive()
    plan = json.load(open(f"{WORK}/plan.json")) if os.path.exists(f"{WORK}/plan.json") else None
    if plan is None:
        timing = stage_timing(code)
        ratio = timing["t_long_s"] / timing["t_short_s"]
        per_step = (1 - A.long_fraction) * timing["t_short_s"] + A.long_fraction * timing["t_long_s"]
        total, budget_s = steps_for_budget(per_step, 0, restart_s=240)
        if total < A.min_total:
            raise RuntimeError(f"only {total} steps fit in the units left ({units_left():.1f}); minimum {A.min_total}")
        plan = {"phase": "provisional", "max_steps": total, "batch": timing["batch"], "accum": timing["accum"],
                "ckpt": timing["ckpt"], "warmup_steps": A.warmup, "eval_every": A.eval_every,
                "ckpt_every": int(max(100, 600 / timing["t_short_s"] // 100 * 100)) if not A.rehearsal else 10,
                "long_fraction": A.long_fraction, "ratio_long_short": ratio, "s_per_step": per_step,
                "t_short_timing_s": timing["t_short_s"], "t_long_timing_s": timing["t_long_s"],
                "replan_step": A.replan_step, "created": now(), "seed": A.seed}
        save_plan(plan)
        event(f"provisional plan: {total} steps ({per_step:.3f} s/step from the timing run)")
    if A.ckpt_every and plan.get("ckpt_every") != A.ckpt_every:
        plan.setdefault("changes", []).append(f"{now()} ckpt_every {plan.get('ckpt_every')} -> {A.ckpt_every} "
                                              f"(restored from {RESTORE_FROM}, mirrored to {RUN_DRIVE})")
        plan["ckpt_every"] = A.ckpt_every
        save_plan(plan)
    STATUS["plan"] = plan

    def cfg_for(p):
        return write_config(f"{WORK}/g4_run.yaml", p["max_steps"], stages(p["max_steps"]), p["batch"], p["accum"],
                            p["ckpt"], scheduler={"warmup_steps": p["warmup_steps"]}, eval_every=p["eval_every"],
                            ckpt_every=p["ckpt_every"], log_every=50 if not A.rehearsal else 2)

    # Phase 1: the first replan_step steps (inside the warm-up) of the real run.
    done = ckpt_state(f"{CKPT}/latest.pt").get("step", 0) if os.path.exists(f"{CKPT}/latest.pt") else 0
    if plan["phase"] == "provisional":
        if done < A.replan_step:
            status(stage="phase1")
            t0 = time.time()
            rc, tail = train(code, BASE, cfg_for(plan), CORPUS, A.run_name, resume=done > 0, until=A.replan_step,
                             log_name="phase1")
            if STOP["reason"]:
                raise RuntimeError(f"stopped in phase 1: {STOP['reason']}")
            if rc != 0:
                raise RuntimeError(f"phase 1 failed (rc {rc}):\n{tail[-1500:]}")
            rows = last_rows(f"{RES}/metrics.jsonl")
            first = min((r for r in rows if r["step"] >= 0), key=lambda r: r["step"])
            restart_s = min(600.0, max(60.0, first["time"] - t0 - first.get("time_step_s", 0)))  # start -> first step
        else:
            restart_s = 240.0
        # Re-plan from the real run's step time after stabilize (steps >= stabilize + 50).
        lo = A.stabilize + min(50, (A.replan_step - A.stabilize) // 4)
        rows = [r for r in last_rows(f"{RES}/metrics.jsonl") if lo <= r["step"] < A.replan_step]
        if len(rows) >= 2 and rows[-1]["step"] > rows[0]["step"]:
            t_short_real = (rows[-1]["time"] - rows[0]["time"]) / (rows[-1]["step"] - rows[0]["step"])
            plan["t_short_window"] = [rows[0]["step"], rows[-1]["step"]]
        else:
            t_short_real = plan["t_short_timing_s"]
            event(f"re-plan: no real-run rows in [{lo}, {A.replan_step}); using the timing run's step time")
        per_step = (1 - A.long_fraction) * t_short_real + A.long_fraction * t_short_real * plan["ratio_long_short"]
        total, budget_s = steps_for_budget(per_step, A.replan_step, restart_s)
        total = max(total, A.replan_step + A.eval_every)
        plan.update({"phase": "final", "max_steps": total, "t_short_real_s": t_short_real, "s_per_step": per_step,
                     "restart_s": restart_s, "replanned": now(), "units_left_at_replan": round(units_left(), 2),
                     "ckpt_every": int(max(100, 600 / t_short_real // 100 * 100)) if not A.rehearsal else 10,
                     "planned_train_h_after_replan": round((total - A.replan_step) * per_step * A.overhead / 3600, 2)})
        save_plan(plan)
        event(f"re-plan at step {A.replan_step}: {t_short_real:.3f} s/step measured at {A.short_len} -> {total} steps "
              f"({plan['planned_train_h_after_replan']} h, {units_left():.1f} units left now)")

    # Phase 2: resume to the end.
    final = f"{CKPT}/step_{plan['max_steps']}.pt"
    retries = 0
    while not os.path.exists(final):
        status(stage="phase2")
        rc, tail = train(code, BASE, cfg_for(plan), CORPUS, A.run_name, resume=True, log_name="phase2")
        if STOP["reason"]:
            break
        if rc == 0 and os.path.exists(final):
            break
        retries += 1
        if retries > 2:
            raise RuntimeError(f"phase 2 failed {retries} times (rc {rc}):\n{tail[-1500:]}")
        if oom(tail) and not plan["ckpt"]:
            plan["ckpt"] = True
            plan.setdefault("changes", []).append(f"{now()} out of memory -> activation checkpointing on")
            save_plan(plan)
        event(f"phase 2 exited rc {rc}; retry {retries} (activation checkpointing {plan['ckpt']})")
    mirror_once()
    summary = export(final if os.path.exists(final) else f"{CKPT}/latest.pt")
    state = "done" if os.path.exists(final) and not STOP["reason"] else "stopped"
    event(f"{state}: exports {list(summary['exports'])}, about {units_used():.1f} units used since launch")
    release(state)


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    try:
        main_v2() if A.v2 else (main_p2() if A.phase2 else main())
    except BaseException as e:  # noqa: BLE001 - every failure ends in a recorded state and a released VM
        STATUS["error"] = f"{e!r}"[-2000:]
        STATUS["traceback"] = traceback.format_exc()[-3000:]
        log(f"FAILED: {e!r}\n{STATUS['traceback']}")
        try:
            if os.path.exists(f"{CKPT}/latest.pt"):
                export(f"{CKPT}/latest.pt")
        except Exception as e2:  # noqa: BLE001
            log(f"export after failure: {e2!r}")
        release("failed")
        sys.exit(1)
