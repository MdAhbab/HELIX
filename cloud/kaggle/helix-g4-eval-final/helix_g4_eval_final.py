#!/usr/bin/env python3
"""PHASE-2 COPY of helix-g4-eval (docs/PHASE2_PREREG.md, "Evaluation of the phase-2 model"): the same items and
protocol on the phase-2 model `helix-final-seed0-p2` (continued pre-training to step 74,000), weights-only export
`helix-final-seed0-p2__final.pt` (dataset <user>/helix-ckpt-g4-p2, sha256 54a701ca9ff0..., tag `final`: phase 2
never beat phase 1's best val, so its best.pt stayed phase 1's; prereg deviation 3). Code bundle 3b537ffb4b21
(adds the wsd scheduler fields the phase-2 config carries, and the registry entry helix_g4_p2). Only the
constants below (RUN_NAME, CKPT_*, EXPECTED_BUNDLE_SHA256), the dataset name and the checkpoint tag differ from
helix-g4-eval; the description of the phase-1 run that follows applies with those names.

HELIX final model (Colab G4 pre-training `helix-final-seed0`): the remaining frozen evaluations
on a Kaggle T4 x2. Private script kernel; nothing here trains or changes the weights.

Checkpoint: the weights-only export `helix-final-seed0__best.pt` (dataset <user>/helix-ckpt-g4;
config g4_final, 22.87 M parameters, step 40,000, best val at 39,999, sha256 c2d2a75a9e94...).
It is copied to /kaggle/tmp/g4ckpt/helix-final-seed0/best.pt, the CheckpointManager layout the
CLI reads (`--run-name helix-final-seed0 --tag best`; run.checkpoint_root points there).

Items (one subprocess each, own result files, status/<item>.json, logs/<item>.log):
  validate      `helix validate` / `helix final-test`: masked-LM and the other loss terms on the
  final_test    held-out-species val / test split, max_length 1024, of the corpus subset every T4
                ablation trained and validated on (joint_..._decontam_abl1g). The G4 trained on the
                full 14.25 GB corpus, whose val split is about 14x larger (hours on a T4), and the
                CLI refuses any other corpus. The kernel's wrapper waives that check for these
                items only after g4-corpus-check has shown that the subset's val/test species are
                held out in the checkpoint's own species split; the check is in every provenance.
  probe         `helix benchmark --mode probe --split <validation|test> --seeds 0 --test-protocol
                both` on the 18-task panel of the T4 ablations (EVAL_TASKS, BEACON_TASKS and the split
                rule copied from cloud/kaggle/helix-ablation-runner), condition `full`, input crop
                max_length 1024 (the ablations' length; the G4 config says 4096), eval batch 8,
                logistic regression seed 0: the number is comparable with the ablation table.
  motif_export  `helix motif-export --max-examples 128` (train split of the same subset; runs
                without autocast, i.e. fp32, whatever PRECISION says).
  efficiency    forward ms / tokens per s / peak VRAM / compression and the tokenization comparison
                at max_length 1024 and 4096, autocast fp16 and fp32 (one batch of 8, as
                `helix eval --mode efficiency`), on the subset's test split.
  probe (CROSS_CHECK)  the 18 tasks again in the other precision, after everything else.
  sweep (RUN_SWEEP, off)  compression-sweep, thresholds 0.3-0.7, on the 4 ablation sweep tasks.
Not run: loso and continual need labelled files (loso_labeled.jsonl, continual_labeled.jsonl)
that do not exist.

RNA alphabet: this code (bundle 69d57dc4d626) reads RNA records in the U alphabet (dataset fix
2026-11-05). The T4 ablations' probes fed the 2 RNA tasks (BEACON ncRNA, Rfam) with T, so those
two inputs differ from the ablation table; the 16 DNA tasks are input-identical.

Precision: see PRECISION below. Every canonical result carries provenance.g4_eval.eval_precision;
every status JSON lists each attempt and its precision. The wrapper checks that the frozen
embeddings (probe, sweep) and the validate / final-test metrics are finite; in fp16 a non-finite
item is rerun in fp32 and both attempts are recorded (never silently).

Backend: mamba-ssm (the fused selective scan the model was pre-trained with) from the attached
wheel datasets, else a release wheel, else a source build (cloud/kaggle/_common.py). Every eval
config sets ssm_backend: mamba, which raises instead of falling back; the kernel stops before any
evaluation if the fused scan is unavailable on the GPU.

Both T4s: two worker threads take items in priority order (largest first), one subprocess per
GPU (CUDA_VISIBLE_DEVICES). An item starts only if its estimate x1.25 fits before STOP_AFTER_S;
a running item is killed at the deadline. Finished items leave g4eval_done/<item>.json: attach
this kernel to itself (kernel_sources) and push again to finish deferred items.

Outputs (/kaggle/working): eval_<prec>/results/runs/helix-final-seed0/{canonical,predictions,
efficiency,motifs,tables}, configs/g4_eval_<prec>.yaml, prepare.json, corpus_check.json,
status/, logs/, sidecars/, g4eval_done/, heartbeat.json, helix_g4_eval_report.json (env, versions,
bundle, checkpoint sha256 + step, backend, dtype per item, timings, errors, summary).

Local smoke test (CPU, portable scan, a few rows of 2 tasks, synthetic 120-record corpus):
  python -I cloud/kaggle/helix-g4-eval/helix_g4_eval.py --smoke --root <sandbox> \\
      --local-ckpt cloud/_bundle/helix-ckpt-g4/helix-final-seed0__best.pt --local-eval helix_model/data
"""
# ==== settings (edit here) =======================================================================
# Precision of every primary frozen evaluation. "fp32" (recommended): the checkpoint was trained in
# bf16, which a T4 cannot run; fp32 holds every bf16 value exactly and has bf16's range, while fp16
# has a far smaller range (max 65504), and the frozen probe is dominated by per-record overhead, not
# by the forward pass. "fp16": the T4 ablations' own probe precision; a non-finite item is then
# rerun in fp32 (recorded).
PRECISION = "fp32"
# The 18-task probe once more in the other precision (fp16 when PRECISION is fp32), lowest priority,
# on whatever GPU time is left: measures the fp16-vs-fp32 gap for the comparison with the ablations.
CROSS_CHECK = True
# Preregistered check (`HELIX_FINAL_PREREG.md` section 3): also evaluate `best.pt` (step 64,999 val best)
# on held-out validate, final-test, and the 18-task fp32 linear probe in `eval_best_fp32/`.
BEST_CHECK = True
# compression-sweep (5 thresholds x 4 tasks); covered in detail by `helix-diag-final`.
RUN_SWEEP = False
# Hard deadline in seconds from kernel start (estimate ~3.2 h wall with CROSS_CHECK + BEST_CHECK).
STOP_AFTER_S = 9.5 * 3600
# ==== COMMON BEGIN (generated from cloud/kaggle/_common.py; do not edit here) ====
# Shared prelude for every HELIX Kaggle script kernel. Kaggle script kernels upload ONLY the
# code_file, so this block is copied verbatim into each kernel script between the COMMON
# markers by cloud/sync_common.py. Edit this file, then run: python cloud/sync_common.py
import argparse
import glob
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

T0 = time.time()
LOCAL = False
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp")
INPUT = Path("/kaggle/input")
KERNEL = "kernel"
REPORT = {}
CODE_DIR = None  # writable copy of the helix-code bundle (pip-installed on Kaggle)
BASE_DIR = None  # --base-dir for helix.cli (results/ and checkpoints/ live below it)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


def elapsed():
    return time.time() - T0


def base_parser(desc=""):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--local-test", action="store_true",
                    help="sandbox in a temp dir, no network/GPU steps, tiny scale")
    ap.add_argument("--root", default=None, help="local-test sandbox directory (default: temp)")
    ap.add_argument("--code", default=None, help="helix-code bundle directory (local test)")
    return ap


def init_env(args, kernel):
    """Set global paths. Kaggle: /kaggle/{working,tmp,input}. Local test: a sandbox dir."""
    global LOCAL, WORK, TMP, INPUT, KERNEL, BASE_DIR
    KERNEL = kernel
    LOCAL = bool(args.local_test)
    if LOCAL:
        root = Path(args.root or tempfile.mkdtemp(prefix=f"{kernel}-local-")).resolve()
        WORK, TMP, INPUT = root / "working", root / "tmp", root / "input"
    for d in (WORK, TMP, INPUT):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            if d == TMP:
                TMP = Path(tempfile.gettempdir()) / "kaggle_tmp"
                TMP.mkdir(parents=True, exist_ok=True)
    BASE_DIR = WORK
    if LOCAL and not os.environ.get("HELIX_CODE"):
        default = Path(sys.argv[0]).resolve().parents[2] / "_bundle" / "helix-code"
        os.environ["HELIX_CODE"] = str(Path(args.code).resolve() if args.code else default)
    REPORT.update({"kernel": kernel, "local_test": LOCAL, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "python": sys.version.split()[0], "work": str(WORK), "tmp": str(TMP),
                   "stages": {}, "status": "running"})
    log(f"{kernel}: local_test={LOCAL} work={WORK} tmp={TMP} input={INPUT}")
    REPORT["system"] = system_info()
    save_report()


def _capture(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # tool missing (e.g. `free` on Windows git-bash)
        return f"unavailable: {e.__class__.__name__}"


def system_info():
    info = {"cpu_count": os.cpu_count()}
    for key, cmd in (("df_h", ["df", "-h"]), ("nproc", ["nproc"]), ("free_g", ["free", "-g"])):
        info[key] = _capture(cmd)
        log(f"$ {' '.join(cmd)}\n{info[key]}")
    info["work_free_gb"] = round(shutil.disk_usage(str(WORK)).free / 1e9, 1)
    info["tmp_free_gb"] = round(shutil.disk_usage(str(TMP)).free / 1e9, 1)
    return info


def save_report(name=None):
    REPORT["elapsed_s"] = round(elapsed(), 1)
    path = WORK / (name or f"{KERNEL}_report.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(REPORT, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def stage(name, fn, done_check=None, force=False):
    """Run fn() once, recording wall time in the JSON report. Idempotent: skipped when the
    marker from a previous run exists and done_check() (if given) still holds."""
    marker = WORK / ".stages" / f"{name}.done"
    if marker.exists() and not force and (done_check is None or done_check()):
        log(f"stage {name}: SKIP (done)")
        REPORT["stages"][name] = {"status": "skipped", "seconds": 0}
        save_report()
        return
    log(f"stage {name}: START")
    t = time.time()
    REPORT["stages"][name] = {"status": "running", "started_at_s": round(elapsed(), 1)}
    save_report()
    try:
        fn()
    except BaseException as e:
        REPORT["stages"][name] = {"status": "failed", "seconds": round(time.time() - t, 1),
                                  "error": f"{e.__class__.__name__}: {e}"}
        save_report()
        log(f"stage {name}: FAILED after {time.time() - t:.0f}s")
        raise
    REPORT["stages"][name] = {"status": "ok", "seconds": round(time.time() - t, 1)}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    save_report()
    log(f"stage {name}: OK in {time.time() - t:.0f}s")


def run_main(main):
    """Run main(); on any failure write the report with status=failed and exit non-zero."""
    try:
        main()
        REPORT["status"] = "ok"
        save_report()
        log("DONE")
    except SystemExit as e:
        if e.code not in (0, None):
            REPORT["status"] = "failed"
            REPORT["error"] = f"SystemExit({e.code})"
            save_report()
        raise
    except BaseException:
        REPORT["status"] = "failed"
        REPORT["error"] = traceback.format_exc()[-3000:]
        save_report()
        traceback.print_exc()
        sys.exit(1)


def sh(cmd, cwd=None, env=None, check=True, timeout=None, tail=None, tag=None):
    """Run a command, streaming merged output line by line. Returns (returncode, last lines)."""
    if isinstance(cmd, str):
        cmd = ["bash", "-lc", cmd]
    pre = f"[{tag}] " if tag else ""
    log(pre + "$", " ".join(map(str, cmd))[:400])
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=e, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    lines = []
    t0 = time.time()
    try:
        for line in p.stdout:
            line = line.rstrip("\n")
            print(pre + line, flush=True)
            lines.append(line)
            if len(lines) > 400:
                lines = lines[-200:]
            if timeout and time.time() - t0 > timeout:
                p.kill()
                lines.append(f"TIMEOUT after {timeout}s")
                break
    finally:
        p.wait()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed (rc={p.returncode}): {' '.join(map(str, cmd))[:300]}\n"
                           + "\n".join(lines[-15:]))
    return p.returncode, lines[-(tail or 40):]


def find_code():
    """Locate the helix-code bundle (a dir with pyproject.toml + src/helix), robust to the
    nesting that zipped datasets can introduce under /kaggle/input."""
    cands = []
    if os.environ.get("HELIX_CODE"):
        cands.append(Path(os.environ["HELIX_CODE"]))
    for pat in ("*", "*/*", "*/*/*", "*/*/*/*", "*/*/*/*/*"):
        for p in glob.glob(str(INPUT / pat / "pyproject.toml")):
            cands.append(Path(p).parent)
    for c in cands:
        if (c / "src" / "helix" / "__init__.py").exists():
            return c
    raise FileNotFoundError(f"helix-code bundle not found under {INPUT}; is the dataset attached?")


def find_dirs(rel, under=None):
    """All directories D below `under` (default INPUT) such that D/rel exists, depth <= 5."""
    root = Path(under or INPUT)
    out = []
    for pat in ("", "*", "*/*", "*/*/*", "*/*/*/*"):
        for p in glob.glob(str(root / pat / rel)):
            d = Path(p)
            for _ in Path(rel).parts:
                d = d.parent
            if d not in out:
                out.append(d)
    return out


def install_package(code, extras="", pip_args=()):
    """Copy the bundle to a writable dir and pip install it (Kaggle). Local test: use it via
    PYTHONPATH instead (no network)."""
    global CODE_DIR
    CODE_DIR = TMP / "helix-code"
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    shutil.copytree(code, CODE_DIR)
    sha = CODE_DIR / "BUNDLE_SHA256"
    REPORT["bundle_sha256"] = sha.read_text().strip() if sha.exists() else None
    if LOCAL:
        os.environ["PYTHONPATH"] = str(CODE_DIR / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
        sys.path.insert(0, str(CODE_DIR / "src"))
    else:
        sh([sys.executable, "-m", "pip", "install", "-q", *pip_args, "-e", f"{CODE_DIR}{extras}"])
        # The running interpreter never reads the editable-install .pth written above, so
        # in-process `from helix ...` imports need the source on sys.path explicitly.
        sys.path.insert(0, str(CODE_DIR / "src"))
        importlib.invalidate_caches()
    sh([sys.executable, "-c", "import helix;print('helix', helix.__file__)"])


def helix(*args, check=True, env=None, timeout=None, tag=None):
    # cwd=CODE_DIR so bare profile names (t4_ablation, ...) resolve against <bundle>/configs
    return sh([sys.executable, "-m", "helix.cli", "--base-dir", str(BASE_DIR), *args],
              cwd=CODE_DIR, check=check, env=env, timeout=timeout, tag=tag)


def dir_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e9

# ---- mamba-ssm: the fused selective scan --------------------------------------------------------
# Wheels are built once by the helix-mamba-wheel kernel (cloud/kaggle/helix-mamba-wheel) and read
# from its output (kernel_sources) by every GPU kernel: install_mamba() tries, in order, an
# already-working install, a cached wheel whose tags match this interpreter, the GitHub release
# wheels, and (if allowed) a source build. It logs one line saying whether the fused path is active.
MAMBA_WHEEL_KERNEL = "helix-mamba-wheel"
MAMBA_MANIFEST = "mamba_wheels.json"
# (import name, PyPI name, GitHub repo) in install order: mamba-ssm imports causal_conv1d.
MAMBA_PACKAGES = (("causal_conv1d", "causal-conv1d", "Dao-AILab/causal-conv1d"),
                  ("mamba_ssm", "mamba-ssm", "state-spaces/mamba"))
# A source build compiles for the T4 only (sm_75; every Kaggle GPU kernel runs on T4s). Both packages'
# setup.py hard-code their -gencode list and ignore TORCH_CUDA_ARCH_LIST: under CUDA 13 that is nine
# targets (sm_75 ... sm_121) and the build ran out of its hour on 4 CPUs (ext b05/b06, 2026-11-03, after
# Kaggle moved from torch 2.11.0+cu128 to +cu130). build_mamba_wheels() patches the list down to
# MAMBA_BUILD_ARCHS. FORCE_BUILD: never let setup.py fetch a wheel; KEEP_CUDA_BUILD: keep the
# compiled selective_scan_cuda extension.
MAMBA_BUILD_ARCHS = ("75",)
MAMBA_BUILD_ENV = {"TORCH_CUDA_ARCH_LIST": "7.5", "MAMBA_FORCE_BUILD": "TRUE",
                   "MAMBA_KEEP_CUDA_BUILD": "TRUE", "CAUSAL_CONV1D_FORCE_BUILD": "TRUE",
                   "MAX_JOBS": "4"}
# The source releases built from: the versions of the cached cu12 wheels that every run so far used
# (ablations b01-b17, ext b01-b04), pinned by the sha256 PyPI publishes for them.
MAMBA_SDISTS = {
    "causal-conv1d": ("https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db71"
                      "9a15ad37b6cd/causal_conv1d-1.7.0.tar.gz",
                      "3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b"),
    "mamba-ssm": ("https://files.pythonhosted.org/packages/af/48/aa7bec0efc7453fa0512276c0069c854bf684219050294266534"
                  "bfef34bb/mamba_ssm-2.3.2.post1.tar.gz",
                  "104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028"),
}
GENCODE_RE = re.compile(r'^([ \t]*)cc_flag\.append\("-gencode"\)\n[ \t]*cc_flag\.append\("arch=compute_(\d+),code=sm_\d+"\)\n',
                        re.M)
TORCH_ENV_CODE = (
    "import json,sys,torch;"
    "print('TORCH_ENV '+json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,"
    "abi=bool(getattr(torch._C,'_GLIBCXX_USE_CXX11_ABI',False)),py=list(sys.version_info[:2]),"
    "gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],"
    "cc=[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])))")
# Runs selective_scan_fn (and causal_conv1d_fn) on CUDA in fp32 and fp16, forward and backward,
# against a sequential float32 reference and, when helix is importable, its portable scans.
FUSED_CHECK = r'''
import json, torch
import torch.nn.functional as F
out = {"ok": False}
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    import mamba_ssm
    out["mamba_ssm"] = getattr(mamba_ssm, "__version__", "?")
except Exception as e:
    out["error"] = f"import selective_scan_fn: {type(e).__name__}: {e}"[-400:]
    print("FUSED_JSON " + json.dumps(out)); raise SystemExit(0)
dev = "cuda"
torch.manual_seed(0)
B, D, N, L = 2, 64, 16, 300
u = torch.randn(B, D, L, device=dev)
delta = F.softplus(torch.randn(B, D, L, device=dev) - 1.0)
A = -(torch.rand(D, N, device=dev) * 4 + 0.5)
Bm, Cm = torch.randn(B, N, L, device=dev), torch.randn(B, N, L, device=dev)
Dv, z = torch.randn(D, device=dev), torch.randn(B, D, L, device=dev)


def reference(u, delta):  # (B, D, L), float32, one step per token
    h = u.new_zeros(B, D, N)
    ys = []
    for t in range(L):
        h = torch.exp(delta[:, :, t, None] * A) * h + delta[:, :, t, None] * Bm[:, None, :, t] * u[:, :, t, None]
        ys.append((h * Cm[:, None, :, t]).sum(-1))
    return (torch.stack(ys, -1) + u * Dv[:, None]) * F.silu(z)


def run(fn, dtype):
    x = u.clone().to(dtype).requires_grad_(True)
    y = fn(x, delta.to(dtype))
    y.float().pow(2).mean().backward()
    return y.float().detach(), x.grad.float()


def fused(x, d):
    return selective_scan_fn(x, d, A, Bm.to(d.dtype), Cm.to(d.dtype), Dv, z=z.to(d.dtype), delta_softplus=False)


ref_y, ref_g = run(lambda x, d: reference(x.float(), d.float()), torch.float32)
refs = {"reference": (ref_y, ref_g)}
try:
    from helix.model.ssm import selective_scan
    for method in ("chunked", "ssd"):
        def portable(x, d, method=method):
            y = selective_scan(x.float().transpose(1, 2), d.float().transpose(1, 2), A,
                               Bm.transpose(1, 2), Cm.transpose(1, 2), Dv, method=method)
            return y.transpose(1, 2) * F.silu(z)
        refs[f"helix_{method}"] = run(portable, torch.float32)
except Exception as e:
    out["helix_portable"] = f"unavailable: {type(e).__name__}: {e}"[-300:]
cases, ok = {}, True
for name, dtype, lim_rel, lim_cos in (("fp32", torch.float32, 1e-3, 0.9999), ("fp16", torch.float16, 2e-2, 0.99)):
    y, g = run(fused, dtype)
    for ref_name, (ry, rg) in refs.items():
        rel = ((y - ry).norm() / ry.norm()).item()
        cos = F.cosine_similarity(g.flatten(), rg.flatten(), dim=0).item()
        good = bool(torch.isfinite(y).all().item() and rel < lim_rel and cos > lim_cos)
        cases[f"{name}_vs_{ref_name}"] = {"rel_l2": rel, "grad_u_cosine": cos,
                                          "limits": [lim_rel, lim_cos], "pass": good}
        ok = ok and good
try:
    from causal_conv1d import causal_conv1d_fn
    w, b = torch.randn(D, 4, device=dev), torch.randn(D, device=dev)
    yc = causal_conv1d_fn(u, w, b, activation="silu")
    rc = F.silu(F.conv1d(u, w.unsqueeze(1), b, padding=3, groups=D)[..., :L])
    cases["causal_conv1d"] = {"max_abs": (yc - rc).abs().max().item(), "pass": bool(torch.allclose(yc, rc, atol=1e-4))}
    ok = ok and cases["causal_conv1d"]["pass"]
except Exception as e:
    cases["causal_conv1d"] = {"pass": None, "error": f"{type(e).__name__}: {e}"[-300:]}
torch.cuda.synchronize()
out.update(ok=ok, cases=cases, gpu=torch.cuda.get_device_name(0))
print("FUSED_JSON " + json.dumps(out))
'''


def torch_env():
    """torch / CUDA / Python / C++ ABI / GPUs of this interpreter, read in a subprocess."""
    _, out = sh([sys.executable, "-c", TORCH_ENV_CODE], tail=5)
    line = next(l for l in out if l.startswith("TORCH_ENV "))
    return json.loads(line[len("TORCH_ENV "):])


def mamba_tags(env):
    """The tags a mamba-ssm / causal-conv1d wheel must match (as in the release file names)."""
    return {"torch": ".".join(env["torch"].split("+")[0].split(".")[:2]),
            "cuda": (env["cuda"] or "").split(".")[0], "cxx11abi": "TRUE" if env["abi"] else "FALSE",
            "python": f"cp{env['py'][0]}{env['py'][1]}"}


def fused_check(timeout=600):
    """Run FUSED_CHECK in a fresh interpreter; {"ok": bool, "cases": ..., ...}."""
    path = TMP / "fused_check.py"
    path.write_text(FUSED_CHECK)
    rc, out = sh([sys.executable, str(path)], check=False, timeout=timeout, tail=10, cwd=CODE_DIR)
    line = next((l for l in out if l.startswith("FUSED_JSON ")), None)
    if not line:
        return {"ok": False, "error": f"check crashed (rc={rc}): " + " | ".join(out[-4:])[-500:]}
    return json.loads(line[len("FUSED_JSON "):])


def release_wheel_url(repo, pkg, tags):
    """Newest GitHub release asset of `repo` named <pkg>-<ver>+cu<cuda>torch<torch>cxx11abi<abi>-..."""
    from packaging.version import Version

    pat = re.compile(rf"^{pkg}-(?P<ver>[^+]+)\+cu{tags['cuda']}torch{re.escape(tags['torch'])}"
                     rf"cxx11abi{tags['cxx11abi']}-{tags['python']}-{tags['python']}-linux_x86_64\.whl$")
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases?per_page=40",
                                 headers={"User-Agent": "helix-kaggle"})
    best = None
    for rel in json.loads(urllib.request.urlopen(req, timeout=60).read()):
        for asset in rel.get("assets", []):
            m = pat.match(urllib.parse.unquote(asset["name"]))
            if m and (best is None or Version(m["ver"]) > best[0]):
                best = (Version(m["ver"]), asset["browser_download_url"], asset["name"])
    return best


def find_cached_wheels():
    """[(dir, manifest)] of every attached wheel cache: a helix-mamba-wheel kernel output
    (wheels/mamba_wheels.json) or the flat helix-mamba-wheels dataset (mamba_wheels.json)."""
    found = []
    for d in find_dirs(MAMBA_MANIFEST):
        if any(d == f for f, _ in found):
            continue
        try:
            found.append((d, json.loads((d / MAMBA_MANIFEST).read_text())))
        except (OSError, ValueError) as e:
            log(f"unreadable wheel manifest under {d}: {e}")
    return found


def pip_install_wheels(paths):
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *map(str, paths)])
    # Runtime imports of mamba_ssm that a --no-deps install does not pull in (no-ops when present).
    sh([sys.executable, "-m", "pip", "install", "-q", "einops", "packaging"], check=False)


def limit_gencode(setup_py, archs=MAMBA_BUILD_ARCHS):
    """Keep only the -gencode pairs of `archs` in a mamba-ssm / causal-conv1d setup.py (in place).

    A dropped pair becomes `pass` at its indentation, so an `if bare_metal_version >= ...:` block
    whose pairs are all dropped stays valid Python. Returns the kept architectures.
    """
    text = Path(setup_py).read_text(encoding="utf-8")
    new = GENCODE_RE.sub(lambda m: m.group(0) if m.group(2) in archs else f"{m.group(1)}pass\n", text)
    kept = re.findall(r'"arch=compute_(\d+),code=sm_\d+"', new)
    compile(new, str(setup_py), "exec")
    if sorted(set(kept)) != sorted(archs):
        raise RuntimeError(f"{setup_py}: expected -gencode targets {list(archs)}, found {kept}")
    Path(setup_py).write_text(new, encoding="utf-8")
    return kept


def fetch_sdist(pip_name, dest):
    """Download the pinned source release of pip_name, check its sha256, unpack it; returns its dir."""
    import hashlib
    import tarfile

    url, sha = MAMBA_SDISTS[pip_name]
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / url.rsplit("/", 1)[1]
    urllib.request.urlretrieve(url, archive)
    got = hashlib.sha256(archive.read_bytes()).hexdigest()
    if got != sha:
        raise RuntimeError(f"{archive.name}: sha256 {got} != pinned {sha}")
    with tarfile.open(archive) as tar:
        root = dest.resolve()
        for member in tar.getmembers():
            if not (dest / member.name).resolve().is_relative_to(root) or member.issym() or member.islnk():
                raise RuntimeError(f"unsafe path in {archive.name}: {member.name}")
        tar.extractall(dest, filter="data")
    return dest / archive.name[: -len(".tar.gz")]


def build_mamba_wheels(out_dir, deadline_s):
    """Build causal-conv1d and mamba-ssm wheels from their pinned source releases into out_dir,
    for MAMBA_BUILD_ARCHS only; returns the wheel paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "packaging", "ninja", "wheel", "setuptools"], check=False)
    env = dict(MAMBA_BUILD_ENV)
    built = []
    for _, pip_name, _ in MAMBA_PACKAGES:
        left = deadline_s - time.time()
        if left < 120:
            raise RuntimeError(f"no build time left for {pip_name}")
        t = time.time()
        src = fetch_sdist(pip_name, TMP / "mamba_src" / pip_name)
        kept = limit_gencode(src / "setup.py")
        log(f"{pip_name}: building {src.name} for sm_{kept}")
        before = set(out_dir.glob("*.whl"))
        sh([sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "--no-cache-dir",
            "-w", str(out_dir), str(src)], env=env, timeout=left, tag=f"build {pip_name}")
        new = sorted(set(out_dir.glob("*.whl")) - before) or sorted(out_dir.glob(f"{pip_name.replace('-', '_')}-*.whl"))
        built += new
        log(f"built {pip_name} in {(time.time() - t) / 60:.1f} min: {[w.name for w in new]}")
    return built


def write_wheel_manifest(out_dir, info):
    """wheels/mamba_wheels.json: the tags consumers match, file hashes, and the check results."""
    import hashlib

    rows = []
    for name in info.get("wheels") or []:
        path = out_dir / name
        if path.exists():
            rows.append({"file": name, "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"tags": info["tags"], "env": info["env"], "method": info["method"],
                "build_env": MAMBA_BUILD_ENV if info["method"] == "source build" else None,
                "build_archs": list(MAMBA_BUILD_ARCHS) if info["method"] == "source build" else None,
                "sdists": {k: v[1] for k, v in MAMBA_SDISTS.items()} if info["method"] == "source build" else None,
                "wheels": rows, "check": info.get("check"), "kernel": KERNEL,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / MAMBA_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {out_dir / MAMBA_MANIFEST}: {[r['file'] for r in rows]}")
    return manifest


def install_mamba(allow_build=True, build_budget_s=7200, keep_wheels=None):
    """Make the fused selective scan importable and working; returns an info dict.

    Order: (1) already installed and passing FUSED_CHECK; (2) a cached wheel of the
    helix-mamba-wheel kernel whose tags (torch major.minor, CUDA major, C++ ABI, Python) match;
    (3) the GitHub release wheels; (4) when allow_build, a source build (pip wheel, build_budget_s).
    Wheels obtained by (3)/(4) are copied to keep_wheels (if given) so this kernel's output caches
    them too. Logs a FUSED PATH ACTIVE / UNAVAILABLE line either way.
    """
    info = {"method": None, "ok": False}
    if LOCAL:
        info["method"] = "skipped (local test)"
        log("FUSED SELECTIVE SCAN: not tried (local test); the portable PyTorch scan is used")
        return info
    env = torch_env()
    tags = mamba_tags(env)
    info.update(env=env, tags=tags, attempts=[])
    if not env["gpus"]:
        info["method"] = "no GPU"
        log("FUSED SELECTIVE SCAN: UNAVAILABLE (no CUDA GPU visible); the portable PyTorch scan is used")
        return info

    def attempt(method, wheels=None):
        t = time.time()
        if wheels:
            pip_install_wheels(wheels)
        check = fused_check()
        info["attempts"].append({"method": method, "ok": check.get("ok"), "seconds": round(time.time() - t),
                                 "check": check})
        if check.get("ok"):
            info.update(method=method, ok=True, check=check,
                        wheels=[Path(w).name for w in wheels] if wheels else None)
        return check.get("ok")

    if attempt("already installed"):
        pass
    else:
        for d, manifest in find_cached_wheels():
            if manifest.get("tags") != tags:
                info["attempts"].append({"method": "cached wheel", "dir": str(d), "skipped": "tag mismatch",
                                         "cached_tags": manifest.get("tags"), "need": tags})
                continue
            wheels = [d / w["file"] for w in manifest.get("wheels", [])]
            if wheels and all(w.exists() for w in wheels) and attempt(f"cached wheel ({MAMBA_WHEEL_KERNEL})", wheels):
                break
        if not info["ok"]:
            try:
                picks = {pip_name: release_wheel_url(repo, imp, tags) for imp, pip_name, repo in MAMBA_PACKAGES}
                info["release_wheels"] = {k: (v[2] if v else None) for k, v in picks.items()}
                if all(picks.values()):
                    dl = keep_wheels or (TMP / "release_wheels")
                    dl.mkdir(parents=True, exist_ok=True)
                    wheels = []
                    for _, url, name in picks.values():
                        urllib.request.urlretrieve(url, dl / name)
                        wheels.append(dl / name)
                    attempt("release wheel", wheels)
            except Exception as e:  # noqa: BLE001 (network/API problems -> try the build)
                info["release_error"] = f"{type(e).__name__}: {e}"[-300:]
        if not info["ok"] and allow_build:
            out_dir = keep_wheels or (TMP / "built_wheels")
            try:
                wheels = build_mamba_wheels(out_dir, time.time() + build_budget_s)
                attempt("source build", wheels)
            except Exception as e:  # noqa: BLE001
                info["build_error"] = f"{type(e).__name__}: {e}"[-500:]
    if info["ok"] and keep_wheels and info["method"] in ("release wheel", "source build"):
        write_wheel_manifest(keep_wheels, info)
    if info["ok"]:
        log(f"FUSED SELECTIVE SCAN: ACTIVE via {info['method']} (mamba_ssm {info['check'].get('mamba_ssm')})")
    else:
        info["method"] = info["method"] or "failed"
        log("FUSED SELECTIVE SCAN: UNAVAILABLE; the portable PyTorch scan is used "
            f"(tags {tags}; attempts: {[a['method'] for a in info['attempts']]})")
    return info


# One helix MambaMixer, route forced per call (portable = PyTorch scan, mamba = fused kernels,
# which raises instead of falling back): fp32 and fp16 outputs plus input and parameter gradients.
MIXER_AGREE = r'''
import json, sys
import torch
import torch.nn.functional as F
from helix.config.loader import load_config
from helix.model.ssm import MambaMixer

cfg = load_config(sys.argv[1])
bb = cfg.model.backbone
dev = "cuda"
torch.manual_seed(0)
mixer = MambaMixer(bb).to(dev)  # ONE module: the two routes share every parameter


def run(route, x0, fp16):
    # backend "portable" = chunked PyTorch scan; "mamba" = fused kernels, raises instead of falling back.
    mixer.backend = route
    mixer.zero_grad(set_to_none=True)
    x = x0.clone().requires_grad_(True)
    if fp16:
        with torch.autocast("cuda", dtype=torch.float16):
            y = mixer(x)
    else:
        y = mixer(x)
    # fp16: scale the loss as training's GradScaler does (init 2**16). Unscaled, dL/dy ~ 1e-7
    # underflows in the fused kernels' fp16 backward (the portable scan runs in fp32), which
    # made grad_x disagree (cos 0.77) although fp32 matched to 1e-7. Cosines/rel_l2 are scale-free.
    scale = 2.0 ** 16 if fp16 else 1.0
    (y.float().pow(2).mean() * scale).backward()
    pg = torch.cat([p.grad.float().flatten() for p in mixer.parameters() if p.grad is not None])
    return y.float().detach(), x.grad.float().detach(), pg


res = {"cases": {}}
ok = True
for name, length, fp16 in (("fp32_L1024", 1024, False), ("fp32_L1000", 1000, False), ("fp16_L1024", 1024, True)):
    x0 = torch.randn(2, length, bb.hidden_size, device=dev)
    yp, gp, pp = run("portable", x0, fp16)
    yf, gf, pf = run("mamba", x0, fp16)
    rel = ((yp - yf).norm() / yp.norm()).item()
    cos_x = F.cosine_similarity(gp.flatten(), gf.flatten(), dim=0).item()
    cos_p = F.cosine_similarity(pp, pf, dim=0).item()
    rel_p = ((pp - pf).norm() / pp.norm()).item()
    lim_rel, lim_cos = (0.05, 0.98) if fp16 else (2e-3, 0.999)
    case_ok = bool(rel < lim_rel and cos_x > lim_cos and cos_p > lim_cos and torch.isfinite(yf).all().item())
    res["cases"][name] = {"max_abs_diff": (yp - yf).abs().max().item(), "rel_l2": rel, "grad_x_cosine": cos_x,
                          "grad_params_cosine": cos_p, "grad_params_rel_l2": rel_p,
                          "out_scale": yp.abs().mean().item(), "limits": [lim_rel, lim_cos], "pass": case_ok}
    ok = ok and case_ok
res["pass"] = ok
print("AGREE_JSON " + json.dumps(res))
'''


def mixer_agreement(config_name, timeout=900):
    """MIXER_AGREE on `config_name`'s backbone; {"pass": bool, "cases": ...} or {"status": "error"}."""
    path = TMP / "mixer_agree.py"
    path.write_text(MIXER_AGREE)
    rc, out = sh([sys.executable, str(path), config_name], cwd=CODE_DIR, check=False, tail=15,
                 timeout=timeout)
    line = next((l for l in out if l.startswith("AGREE_JSON ")), None)
    if rc != 0 or not line:
        return {"status": "error", "pass": False, "tail": out[-8:]}
    res = json.loads(line[len("AGREE_JSON "):])
    res["status"] = "ok" if res["pass"] else "MISMATCH"
    return res
# ==== COMMON END ====
import math
import threading
from collections import Counter

KERNEL_SLUG = "helix-g4-eval-final"
# helix-code bundle this kernel was written and smoke-tested against.
EXPECTED_BUNDLE_SHA256 = "a49d69d15b87849c29aed0ad77bb65964535cc23c8878518add464ad172d686e"
RUN_NAME = "helix-final-v2c-jepa-seed0"
CKPT_TAG = "final"  # primary preregistered flagship deliverable (end of WSD decay + 4096 stage, step 65,000)
CKPT_FILE = f"{RUN_NAME}__{CKPT_TAG}.pt"
CKPT_SHA256 = "59c627d1a1c6e160f8d6c0499c71db8cc9c29fb3c3463802e6876e98e1ffb204"
CKPT_STEP = 65000
CKPT_NUMEL = 47_918_377  # sum of numel over the state dict (strict load checks the layout too)
BEST_CKPT_TAG = "best"
BEST_CKPT_FILE = f"{RUN_NAME}__{BEST_CKPT_TAG}.pt"
BEST_CKPT_SHA256 = "b8c3463d9386bfc44e436f865d29b2c05b3cd700f2e4fb89fd804bfac56b2b2e"
BEST_CKPT_STEP = 65000
# manifest_hashes stored in the checkpoint: the full decontaminated corpus the G4 trained on.
CKPT_DATA_SHA256 = "b118538087e41ca3680442f2c3e38ed8af99833ed78e528a5ac0de0fd13145f0"
CKPT_MANIFEST_SHA256 = "4d3629dbac3304cf29d681efad1e066a72e4ddd26d09cf9fbe77281f21b31a9b"
CORPUS = "joint_dna_rna_pretrain_v1_decontam"
SUBSET = f"{CORPUS}_abl1g"
# data_jsonl of every T4 ablation run b01-b17 (results/runs/*/data_provenance.json).
ABL_SUBSET_SHA256 = "4a074c6382f47d3edbcd7b74f87710563278df6c14fe148b8bffc66fdadd41cd"
PROBE_MAX_LENGTH = 1024  # t4_ablation data.max_length
EFFICIENCY_LENGTHS = (1024, 4096)
MOTIF_MAX_EXAMPLES = 128
NONFINITE_RC = 3
RUNS_BACKBONE = ("probe", "validate", "final_test", "efficiency", "sweep")  # motif-export: motif module only

# ---- the ablation runner's probe panel, verbatim (cloud/kaggle/helix-ablation-runner) ----------
BEACON_TASKS = ["noncoding_rna_family"]  # secondary_structure has no scorer in `helix benchmark`
EVAL_TASKS = [
    "gue__emp_H3", "gue__emp_H4", "gue__human_tf_0", "gue__human_tf_4", "gue__mouse_0", "gue__mouse_3",
    "gue__prom_core_all", "gue__prom_core_tata", "gue__splice_reconstructed",
    "genomic_benchmarks__human_nontata_promoters", "genomic_benchmarks__human_enhancers_cohn",
    "genomic_benchmarks__dummy_mouse_enhancers_ensembl", "beacon__noncoding_rna_family", "rfam__multi-",
    "nt__promoter_all", "nt__enhancers", "nt__splice_sites_all", "nt__H3K4me3",
]  # "rfam__multi-" is a prefix (the stem carries a content hash)
SWEEP_TASKS = ["gue__prom_core_all", "gue__splice_reconstructed",
               "genomic_benchmarks__human_nontata_promoters", "beacon__noncoding_rna_family"]
SWEEP_THRESHOLDS = ["0.3", "0.4", "0.5", "0.6", "0.7"]

# ---- time estimates --------------------------------------------------------------------------
# Measured T4 seconds per probe task of the 6.4 M ablation model (b17 no_vicreg seed0, bench_done;
# 2846 s for the panel; 129 M tokens, i.e. ~6 min of forward at the 337 k tokens/s its validate
# measured: the rest is per-record overhead and the scikit-learn fit).
T4_PROBE_S = {
    "gue__emp_H3": 79.6, "gue__emp_H4": 83.6, "gue__human_tf_0": 178.6, "gue__human_tf_4": 113.4,
    "gue__mouse_0": 61.7, "gue__mouse_3": 31.1, "gue__prom_core_all": 295.5, "gue__prom_core_tata": 48.6,
    "gue__splice_reconstructed": 339.5, "genomic_benchmarks__human_nontata_promoters": 238.9,
    "genomic_benchmarks__human_enhancers_cohn": 147.5, "genomic_benchmarks__dummy_mouse_enhancers_ensembl": 21.1,
    "beacon__noncoding_rna_family": 186.4, "rfam__multi-": 236.1, "nt__promoter_all": 163.7,
    "nt__enhancers": 249.4, "nt__splice_sites_all": 262.6, "nt__H3K4me3": 108.8,
}
# Measured T4 sweep seconds (b01 full seed0, 5 thresholds per task).
T4_SWEEP_S = {"gue__prom_core_all": 1345.5, "gue__splice_reconstructed": 1432.0,
              "genomic_benchmarks__human_nontata_promoters": 1004.0, "beacon__noncoding_rna_family": 484.3}
# G4 model / T4 model time per item (guesses until calibrated at run time): 3.6x the parameters,
# 10 vs 6 blocks; short-sequence batches are launch-bound (~1.6x), 1024-token batches compute-bound
# (~3x in fp16), sklearn on 384- instead of 256-dim features (~1.5x). fp32 runs the matmuls without
# tensor cores.
EST_SCALE = {"fp16": 2.0, "fp32": 2.4}
# validate: T4 model 370-527 s on the subset's 74,634 val windows (b01), ~76 M tokens at 1024.
EST_FIXED_S = {("validate", "fp16"): 1000, ("validate", "fp32"): 1800,
               ("final_test", "fp16"): 1000, ("final_test", "fp32"): 1800,
               ("motif_export", "fp32"): 300, ("efficiency", "fp32"): 400, ("efficiency", "fp16"): 400}
SPLIT_OF = {t: ("test" if t.startswith(("genomic_benchmarks__", "nt__")) else "validation") for t in EVAL_TASKS}

ABLATION_REFERENCE = {
    "full_mean_probe_mcc": 0.447, "full_sd_over_seeds": 0.010, "seeds": 3,
    "source": "planning/HANDOFF.md section 4 (T4 ablations b01-b17, 6000 steps, 6.4 M parameters, fp16 probe, "
              "RNA tasks fed in T)",
}
NOTES = {
    "rna_alphabet": "HELIX reads RNA records in the U alphabet (dataset fix 2026-11-05; bundle 3b537ffb4b21). The T4 "
                    "ablations' probes fed the RNA tasks (beacon__noncoding_rna_family, rfam__multi-*) in T, so the "
                    "RNA inputs differ from the ablation table; the 16 DNA tasks are input-identical.",
    "probe_protocol": "Ablation runner protocol: same 18 tasks, split rule (validation when the manifest has "
                      "validation/dev, else test), `benchmark --mode probe --seeds 0 --test-protocol both`, "
                      "condition full, eval batch 8, sklearn LogisticRegression(max_iter=1000, random_state=0), "
                      "input crop max_length 1024 (the G4 config's 4096 is overridden), ssm_backend mamba.",
    "validate_final_test": f"On {SUBSET} (the file the T4 ablations validated on), held-out-species split, "
                           "max_length 1024. The CLI's corpus-hash check is waived by the kernel wrapper only "
                           "after g4-corpus-check (corpus_check.json, also in each result's provenance).",
    "skipped": "loso and continual: no labelled files (loso_labeled.jsonl / continual_labeled.jsonl) exist.",
    "efficiency": "One batch of 8 from the subset's test split, 2 warm-up + 5 timed forwards, at 1024 and 4096, "
                  "autocast fp16 and fp32.",
}
S = {}           # located inputs and prepared paths
ITEMS = []
LOCK = threading.RLock()
STOP_HB = threading.Event()
STAMP = None
DEADLINE = None

# ---- the helix.cli wrapper the items run (written to TMP/g4_cli.py) ----------------------------
G4_CLI = r'''
"""helix.cli plus three kernel-side guards (helix-g4-eval; the HELIX library is unchanged).

1. Finite check: the frozen embeddings (probe, compression sweep) and the validate / final-test
   metrics must be finite, else print G4_NONFINITE and exit 3 (the kernel reruns in fp32 or records).
2. Data-match waiver (env G4_WAIVER_FILE = corpus_check.json): validate / final-test / motif-export
   of the checkpoint on the ablation subset of its own corpus, only when that check passed; the
   check is copied into the provenance of every result.
3. Provenance: eval precision, SSM backend and the fused-scan state in every canonical result, and a
   sidecar JSON (env G4_SIDECAR) per call.
Extra verbs: g4-prepare, g4-corpus-check, g4-efficiency.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

NONFINITE_RC = 3
SIDE = os.environ.get("G4_SIDECAR")
INFO = {"argv": sys.argv[1:], "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": []}
T0 = time.time()


def save():
    if SIDE:
        tmp = SIDE + ".tmp"
        Path(tmp).write_text(json.dumps(INFO, indent=1, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, SIDE)


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


class NonFinite(Exception):
    pass


def install_guards():
    import numpy as np
    import helix.cli as cli
    import helix.eval.probing as probing
    import helix.eval.supervised as supervised

    fake = os.environ.get("G4_FAKE_NONFINITE") == "1"  # local test of the fallback path only
    orig_extract = supervised.extract_embeddings

    def extract_embeddings(model, dataset, data_config, device, batch_size=16):
        x, y = orig_extract(model, dataset, data_config, device, batch_size)
        ok = np.isfinite(x)
        bad = int((~ok.all(axis=1)).sum()) if x.ndim == 2 and x.size else 0
        INFO["checks"].append({"what": "embeddings", "rows": int(x.shape[0]),
                               "dim": int(x.shape[1]) if x.ndim == 2 else None, "nonfinite_rows": bad,
                               "max_abs": float(np.abs(x[ok]).max()) if ok.any() else None,
                               "fake_nonfinite": fake})
        save()
        if bad or fake:
            raise NonFinite(f"{bad}/{x.shape[0]} embedding rows are not finite" + (" (FAKE, local test)" if fake else ""))
        return x, y

    supervised.extract_embeddings = extract_embeddings
    probing.extract_embeddings = extract_embeddings  # probing imported the name

    orig_eval = cli._evaluate_split

    def evaluate_split(cfg, model, dataset, device):
        metrics, predictions = orig_eval(cfg, model, dataset, device)
        bad = sorted(k for k, v in metrics.items() if isinstance(v, float) and not math.isfinite(v))
        INFO["checks"].append({"what": "split_metrics", "n_windows": len(dataset), "nonfinite": bad,
                               "mlm": metrics.get("mlm"), "total": metrics.get("total"),
                               "mlm_accuracy": metrics.get("mlm_accuracy"), "fake_nonfinite": fake})
        save()
        if bad or fake:
            raise NonFinite(f"non-finite metrics {bad}" + (" (FAKE, local test)" if fake else ""))
        return metrics, predictions

    cli._evaluate_split = evaluate_split

    orig_load = cli._load_trained
    waiver_file = os.environ.get("G4_WAIVER_FILE")

    def load_trained(config, base_dir, run_name, data_path, tag, **kw):
        waiver = None
        if kw.get("require_data_match", True) and waiver_file:
            waiver = json.loads(Path(waiver_file).read_text(encoding="utf-8"))
            if not waiver.get("ok"):
                raise SystemExit(f"data-match waiver refused (corpus check failed): {waiver.get('problems')}")
            if Path(data_path).resolve() != Path(waiver["subset_file"]).resolve():
                raise SystemExit(f"data-match waiver covers {waiver['subset_file']} only, not {data_path}")
            kw["require_data_match"] = False
        cfg, model, data, device, prov = orig_load(config, base_dir, run_name, data_path, tag, **kw)
        g4 = {"eval_precision": cfg.dtype, "autocast_active": device.type == "cuda" and cfg.dtype != "fp32",
              "device": str(device), "ssm_backend": cfg.model.backbone.ssm_backend,
              "data_max_length": cfg.data.max_length, "kernel": "helix-g4-eval"}
        if device.type == "cuda":
            import torch
            g4["gpu"] = torch.cuda.get_device_name(0)
        prov["g4_eval"] = g4
        if waiver is not None:
            prov["data_match_waived"] = {
                "reason": "G4 checkpoint (trained on the full corpus) evaluated on the ablation subset of that corpus",
                "subset_sha256": waiver.get("subset_sha256"),
                "same_subset_as_t4_ablations": waiver.get("same_subset_as_t4_ablations"),
                "split_validation_species": waiver.get("split_subset", {}).get("validation"),
                "split_test_species": waiver.get("split_subset", {}).get("test"),
                "identical_held_out_split": waiver.get("identical_split"),
                "warnings": waiver.get("warnings"),
            }
        INFO.update(g4_eval=g4, data_match_waived=waiver is not None, checkpoint_sha256=prov.get("checkpoint_sha256"))
        save()
        return cfg, model, data, device, prov

    cli._load_trained = load_trained


def fused_state():
    try:
        from helix.model import ssm
        scan, conv = ssm._fused_kernels()
        return {"fused_kernels_importable": scan is not None, "causal_conv1d_importable": conv is not None,
                **{k: bool(v) for k, v in ssm._FUSED_STATE.items()}}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    return x


def prepare(a):
    """Eval configs from the checkpoint's own config + a strict load; writes --out (JSON)."""
    import torch
    import yaml
    from helix.build import build_model
    from helix.config.loader import load_config

    ck = Path(a.ckpt)
    problems = []
    sha = sha256(ck)
    if a.expect_sha and sha != a.expect_sha:
        problems.append(f"checkpoint sha256 {sha} != expected {a.expect_sha}")
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    ts = payload.get("train_state") or {}
    if a.expect_step and int(ts.get("step", -1)) != a.expect_step:
        problems.append(f"checkpoint step {ts.get('step')} != expected {a.expect_step}")
    hashes = payload.get("manifest_hashes") or {}
    if a.expect_data_sha and hashes.get("data_jsonl") != a.expect_data_sha:
        problems.append(f"checkpoint manifest_hashes.data_jsonl {hashes.get('data_jsonl')} != {a.expect_data_sha}")
    base = _plain(payload["config"])
    overrides = {"dtype": "<precision>", "device": a.device, "model.backbone.ssm_backend": a.backend,
                 "data.max_length": a.max_length, "run.checkpoint_root": str(Path(a.ckpt_root).resolve()),
                 "run.run_name": a.run_name}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = {}
    for prec in a.precisions:
        c = copy.deepcopy(base)
        c["dtype"] = prec
        c["device"] = a.device
        c["model"]["backbone"]["ssm_backend"] = a.backend
        c["data"]["max_length"] = a.max_length
        c["data"]["length_buckets"] = [b for b in (c["data"].get("length_buckets") or []) if b <= a.max_length] or [a.max_length]
        c["data"]["num_workers"] = min(int(c["data"].get("num_workers") or 0), 4)
        c["run"]["checkpoint_root"] = str(Path(a.ckpt_root).resolve())
        c["run"]["run_name"] = a.run_name
        path = out_dir / f"g4_eval_{prec}.yaml"
        path.write_text("# helix-g4-eval: the checkpoint's own config; overrides: " + json.dumps(overrides) + "\n"
                        + yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
        load_config(path)  # must load and validate
        configs[prec] = str(path)
    cfg = load_config(configs[a.precisions[0]])
    model = build_model(cfg, initialize_motifs=False)
    model.load_state_dict(payload["model"])  # strict: every key and shape
    numel = int(sum(v.numel() for v in payload["model"].values()))
    n_params = int(sum(p.numel() for p in model.parameters()))
    if a.expect_numel and numel != a.expect_numel:
        problems.append(f"state-dict numel {numel} != expected {a.expect_numel}")
    want = (Path(a.ckpt_root) / a.run_name / f"{a.expect_tag}.pt").resolve()
    if ck.resolve() != want:
        problems.append(f"checkpoint is not at the CheckpointManager path {want}")
    env = payload.get("env") or {}
    out = {"ok": not problems, "problems": problems, "file": str(ck), "bytes": ck.stat().st_size, "sha256": sha,
           "step": ts.get("step"), "best_step": ts.get("best_step"), "best_metric": ts.get("best_metric"),
           "tokens_seen": ts.get("tokens_seen"), "helix_version": payload.get("helix_version"),
           "run_id": payload.get("run_id"), "created_at": payload.get("created_at"),
           "keys": sorted(payload), "state_numel": numel, "n_parameters": n_params,
           "manifest_hashes": hashes, "n_domains": base["model"]["heads"].get("n_domains"),
           "train_config": {"profile": base.get("profile"), "dtype": base.get("dtype"),
                            "ssm_backend": base["model"]["backbone"].get("ssm_backend"),
                            "max_length": base["data"].get("max_length"),
                            "lambda_vicreg": base["loss"].get("lambda_vicreg"), "seed": base.get("seed")},
           "train_env": {k: env.get(k) for k in ("torch_version", "cuda_version", "device_name",
                                                 "device_capability", "mamba_ssm", "python")},
           "configs": configs, "overrides": overrides}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print("G4_PREPARE " + json.dumps({"ok": out["ok"], "problems": problems, "step": out["step"],
                                      "n_parameters": n_params, "sha256": sha[:12]}), flush=True)
    if problems:
        sys.exit(1)


def corpus_check(a):
    """Is the subset's held-out (val / test) species split held out for the checkpoint too?"""
    from helix.config.loader import load_config
    from helix.data.schema import SequenceRecord
    from helix.data.splits import grouped_split

    cfg = load_config(a.config)
    prep = json.loads(Path(a.prepare).read_text(encoding="utf-8"))
    want = prep.get("manifest_hashes") or {}
    problems, warnings, info = [], [], {}
    dm_path, sm_path, sub = Path(a.decontam_manifest), Path(a.subset_manifest), Path(a.subset)
    for p in (dm_path, sm_path, sub):
        if not p.is_file():
            problems.append(f"missing input {p}")
    split_full = split_sub = None
    if not problems:
        dm = json.loads(dm_path.read_text(encoding="utf-8"))
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        info["decontam_manifest_sha256"] = sha256(dm_path)
        if info["decontam_manifest_sha256"] != want.get("manifest"):
            warnings.append("the corpus manifest attached is not the one in the checkpoint's manifest_hashes")
        if dm.get("content_sha256") != want.get("data_jsonl"):
            warnings.append("the corpus manifest's content_sha256 differs from the checkpoint's data_jsonl hash")
        if a.decontam_jsonl:
            p = Path(a.decontam_jsonl)
            info["decontam_jsonl_bytes"] = p.stat().st_size if p.is_file() else None
        parent = (sm.get("extra") or {}).get("parent") or {}
        info["subset_manifest_parent"] = parent
        if parent.get("content_sha256") and parent.get("content_sha256") != want.get("data_jsonl"):
            warnings.append("the subset manifest names another parent corpus hash (e.g. an earlier "
                            "decontamination round); the species check decides")
        full_species = sorted(k.split(":", 1)[1] for k in (dm.get("split_stats") or {}) if k.startswith("species:"))
        info["corpus_species_from"] = "corpus manifest split_stats species:<id>"
        if not full_species and a.pretrain_sources and Path(a.pretrain_sources).is_file():
            # fallback: the corpus's source list (the bundle's data/pretrain_sources.json), accepted only
            # when its size matches the checkpoint's domain head (species + 1 for <unk>)
            src = json.loads(Path(a.pretrain_sources).read_text(encoding="utf-8"))
            listed = sorted({s["species"] for s in src.get("sources", []) if s.get("species")})
            if listed and len(listed) + 1 == prep.get("n_domains"):
                full_species = listed
                info["corpus_species_from"] = "data/pretrain_sources.json (the manifest lists no species)"
                warnings.append("corpus species taken from pretrain_sources.json (size matches n_domains)")
        counts, mods, n = Counter(), Counter(), 0
        with open(sub, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    counts[r.get("species") or "unknown"] += 1
                    mods[r.get("modality") or "?"] += 1
                    n += 1
        sub_species = sorted(counts)
        info.update(subset_records=n, subset_modalities=dict(mods), n_species_subset=len(sub_species),
                    n_species_corpus=len(full_species), subset_records_by_species=dict(sorted(counts.items())))
        if not full_species:
            problems.append("the corpus manifest has no species:<id> counts")
        extra = sorted(set(sub_species) - set(full_species))
        if full_species and extra:
            problems.append(f"subset species absent from the corpus manifest: {extra}")
        # the domain vocabulary reserves id 0 for <unk>: n_domains = species + 1
        if prep.get("n_domains") and full_species and len(full_species) + 1 != prep["n_domains"]:
            warnings.append(f"{len(full_species)} corpus species but the checkpoint has n_domains {prep['n_domains']} "
                            "(expected species + 1 for <unk>)")
        seed = cfg.data.split_seed if cfg.data.split_seed is not None else cfg.seed

        def split(species):
            recs = [SequenceRecord(sequence="ACGT" * 8, species=s) for s in species]
            tr, va, te = grouped_split(recs, cfg.data.split_group_key, cfg.data.val_fraction,
                                       cfg.data.test_fraction, seed=seed, pin=cfg.data.split_pin)
            return {"train": sorted(r.species for r in tr), "validation": sorted(r.species for r in va),
                    "test": sorted(r.species for r in te)}

        split_sub = split(sub_species)
        if full_species:
            split_full = split(full_species)
            leak = sorted((set(split_sub["validation"]) | set(split_sub["test"])) & set(split_full["train"]))
            if leak:
                problems.append(f"subset val/test species are in the checkpoint's TRAIN split: {leak}")
            for part in ("validation", "test"):
                moved = sorted(set(split_sub[part]) - set(split_full[part]))
                if moved:
                    warnings.append(f"subset {part} species outside the checkpoint's {part} split: {moved}")
            info["identical_split"] = split_sub == split_full
        info["subset_sha256"] = sha256(sub)
        info["same_subset_as_t4_ablations"] = info["subset_sha256"] == a.ablation_sha
        if not info["same_subset_as_t4_ablations"]:
            warnings.append("the subset is not the file the T4 ablations validated on (sha256 differs)")
    out = {"ok": not problems, "problems": problems, "warnings": warnings,
           "subset_file": str(sub.resolve()), "split_seed": cfg.data.split_seed,
           "val_fraction": cfg.data.val_fraction, "test_fraction": cfg.data.test_fraction,
           "split_pin": cfg.data.split_pin, "split_corpus": split_full, "split_subset": split_sub, **info}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print("G4_CORPUS_CHECK " + json.dumps({"ok": out["ok"], "problems": problems, "warnings": warnings,
                                           "identical_split": info.get("identical_split")}), flush=True)


def efficiency(a, base_dir):
    """`helix eval --mode efficiency` at several lengths and autocast dtypes from one load."""
    import torch
    import helix.cli as cli
    from helix.config.loader import load_config
    from helix.eval.efficiency import compare_tokenization, measure_efficiency

    config = load_config(a.config)
    cfg, model, data, device, prov = cli._load_trained(config, Path(base_dir), a.run_name, a.data, a.tag,
                                                       require_data_match=False, apply_masking=False)
    ds = data.test
    if not len(ds):
        raise ValueError("efficiency needs a non-empty test split")
    task = Path(a.data).stem
    for length in a.lengths:
        ds.set_max_length(length)
        for dt in a.dtypes:
            model.compute_dtype = dt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            eff, trace = measure_efficiency(model, ds, cfg.data, device, batch_size=cfg.eval.batch_size,
                                            return_trace=True)
            tok = compare_tokenization(model, ds, cfg.data, device, batch_size=cfg.eval.batch_size)
            name = cli._result_name(task, f"eval_efficiency_L{length}_{dt}_seed{cfg.seed}")
            cli._write_evaluation(
                cfg, Path(base_dir), a.run_name, name, workflow="eval", task=task, split="test",
                seed=cfg.seed, condition="efficiency", metrics={"efficiency": eff, "tokenization": tok},
                predictions=[], efficiency_trace=trace,
                provenance={**prov, "efficiency_autocast_dtype": dt, "max_length": length,
                            "autocast_active": device.type == "cuda" and dt != "fp32"})
            INFO["checks"].append({"what": "efficiency", "length": length, "dtype": dt, **eff})
            save()
            print(f"[{name}]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in eff.items()}),
                  flush=True)
    model.compute_dtype = cfg.dtype


def main():
    argv = sys.argv[1:]
    base_dir = argv[1] if argv[:1] == ["--base-dir"] else "."
    rest = argv[2:] if argv[:1] == ["--base-dir"] else argv
    verb = rest[0] if rest else ""
    rc = 0
    try:
        if verb == "g4-prepare":
            ap = argparse.ArgumentParser(prog="g4-prepare")
            for k in ("--ckpt", "--out-dir", "--out", "--ckpt-root", "--run-name", "--device", "--backend"):
                ap.add_argument(k, required=True)
            ap.add_argument("--precisions", nargs="+", required=True)
            ap.add_argument("--max-length", type=int, required=True)
            ap.add_argument("--expect-sha", default=None)
            ap.add_argument("--expect-data-sha", default=None)
            ap.add_argument("--expect-step", type=int, default=None)
            ap.add_argument("--expect-numel", type=int, default=None)
            ap.add_argument("--expect-tag", default="final")
            prepare(ap.parse_args(rest[1:]))
        elif verb == "g4-corpus-check":
            ap = argparse.ArgumentParser(prog="g4-corpus-check")
            for k in ("--config", "--prepare", "--decontam-manifest", "--subset", "--subset-manifest", "--out"):
                ap.add_argument(k, required=True)
            ap.add_argument("--decontam-jsonl", default=None)
            ap.add_argument("--ablation-sha", default=None)
            ap.add_argument("--pretrain-sources", default=None)
            corpus_check(ap.parse_args(rest[1:]))
        else:
            install_guards()
            if verb == "g4-efficiency":
                ap = argparse.ArgumentParser(prog="g4-efficiency")
                for k in ("--config", "--run-name", "--data"):
                    ap.add_argument(k, required=True)
                ap.add_argument("--tag", default="best")
                ap.add_argument("--lengths", type=int, nargs="+", required=True)
                ap.add_argument("--dtypes", nargs="+", required=True)
                efficiency(ap.parse_args(rest[1:]), base_dir)
            else:
                import helix.cli as cli
                cli.main(argv)
    except NonFinite as e:
        INFO["nonfinite"] = str(e)
        print("G4_NONFINITE " + json.dumps({"error": str(e)}), flush=True)
        rc = NONFINITE_RC
    finally:
        if verb != "g4-corpus-check":
            INFO["fused"] = fused_state()
        try:
            import torch
            if torch.cuda.is_available():
                INFO["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        except Exception:  # noqa: BLE001
            pass
        INFO["seconds"] = round(time.time() - T0, 1)
        INFO["rc"] = rc
        save()
    sys.exit(rc)


if __name__ == "__main__":
    main()
'''

VERSIONS_CODE = r'''
import json, sys, importlib.metadata as md
out = {"python": sys.version.split()[0]}
for p in ("torch", "numpy", "scipy", "scikit-learn", "pyyaml", "einops", "triton", "mamba-ssm", "causal-conv1d", "helix"):
    try:
        out[p] = md.version(p)
    except Exception:
        out[p] = None
try:
    import torch
    out.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               capability=[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])
except Exception as e:
    out["torch_error"] = repr(e)
print("VERSIONS " + json.dumps(out))
'''


def other(prec):
    return "fp16" if prec == "fp32" else "fp32"


def rel(p):
    try:
        return str(Path(p).relative_to(WORK))
    except ValueError:
        return str(p)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def report_save():
    with LOCK:
        save_report()


def stage_status(name, **kw):
    """status/stage_<name>.json, written as each setup stage finishes."""
    write_json(WORK / "status" / f"stage_{name}.json", {"stage": name, "elapsed_s": round(elapsed(), 1), **kw})


def run_logged(cmd, log_path, env=None, timeout=None, tag=None):
    """Run cmd (cwd = the code bundle), tee its output to log_path and stdout; kill it after
    `timeout` s. Returns (returncode, last lines, seconds, timed_out)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ)
    e.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    e.update(env or {})
    pre = f"[{tag}] " if tag else ""
    log(pre + "$ " + " ".join(map(str, cmd))[:600])
    t0 = time.time()
    tail, timed_out = [], [False]
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S')} $ {' '.join(map(str, cmd))}\n")
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(CODE_DIR), env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        killer = None
        if timeout:
            def _kill():
                timed_out[0] = True
                try:
                    p.kill()
                except OSError:
                    pass
            killer = threading.Timer(max(1.0, timeout), _kill)
            killer.daemon = True
            killer.start()
        try:
            for line in p.stdout:
                line = line.rstrip("\n")
                print(pre + line, flush=True)
                fh.write(line + "\n")
                tail.append(line)
                if len(tail) > 400:
                    del tail[:200]
        finally:
            p.wait()
            if killer:
                killer.cancel()
    return p.returncode, tail[-40:], round(time.time() - t0, 1), timed_out[0]


def g4cli(*args, tag, log_name, env=None, timeout=None, base=None):
    """Run the wrapper (TMP/g4_cli.py) with --base-dir base."""
    cmd = [sys.executable, str(S["g4_cli"]), "--base-dir", str(base or WORK), *args]
    return run_logged(cmd, WORK / "logs" / f"{log_name}.log", env=env, timeout=timeout, tag=tag)


def find_files(name, under=None, max_depth=7):
    """Files called `name` below `under` (default INPUT), depth <= max_depth, no symlink loops."""
    root = Path(under or INPUT)
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth >= max_depth:
            dirnames[:] = []
        if name in filenames:
            out.append(Path(dirpath) / name)
    return sorted(out)


# ---- local smoke inputs ------------------------------------------------------------------------
def smoke_slice_task(src, dst, stem, rows):
    """Every k-th train row and eval-split row of one prepared task; manifest hash and counts updated."""
    man = json.loads((src / "manifests" / f"{stem}.json").read_text(encoding="utf-8"))
    parts = (man.get("split_stats") or {}).get("source_partitions") or {}
    split = "validation" if ("validation" in parts or "dev" in parts) else "test"
    keep_eval = {"validation", "dev"} if split == "validation" else {"test"}
    by = {"train": [], "eval": []}
    with open(src / "processed" / f"{stem}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            s = (json.loads(line).get("meta") or {}).get("source_split")
            if s == "train":
                by["train"].append(line)
            elif s in keep_eval:
                by["eval"].append(line)
    picked = []
    for key, n in (("train", rows), ("eval", max(8, rows // 3))):
        lines = by[key]
        step = max(1, len(lines) // n)
        picked += lines[::step][:n]
    (dst / "processed").mkdir(parents=True, exist_ok=True)
    (dst / "manifests").mkdir(parents=True, exist_ok=True)
    out = dst / "processed" / f"{stem}.jsonl"
    out.write_text("".join(picked), encoding="utf-8", newline="\n")
    import hashlib
    counts = Counter((json.loads(l).get("meta") or {}).get("source_split") for l in picked)
    man["content_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    man["n_records"] = len(picked)
    man.setdefault("split_stats", {})["source_partitions"] = dict(counts)
    man.setdefault("extra", {})["smoke_slice"] = {"rows": dict(counts), "source": str(src / "processed" / f"{stem}.jsonl")}
    (dst / "manifests" / f"{stem}.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return dict(counts)


def smoke_corpus(dst, code_dir):
    """Synthetic subset + corpus manifest: 3 records per species of the bundle's pretrain_sources.json."""
    import hashlib
    import random

    rng = random.Random(0)
    src = json.loads((Path(code_dir) / "data" / "pretrain_sources.json").read_text(encoding="utf-8"))
    species = list(dict.fromkeys(s["species"] for s in src["sources"]))
    (dst / "processed").mkdir(parents=True, exist_ok=True)
    (dst / "manifests").mkdir(parents=True, exist_ok=True)
    lines, bases = [], Counter()
    for sp in species:
        rna = sp == "rnacentral_multi"
        for i in range(3):
            n = rng.randint(200, 1500)
            seq = "".join(rng.choice("ACGU" if rna else "ACGT") for _ in range(n))
            lines.append(json.dumps({"sequence": seq, "modality": "RNA" if rna else "DNA", "strand": None,
                                     "species": sp, "record_id": f"smoke:{sp}:{i}",
                                     "meta": {"pretraining_source": f"{sp}_{'rna' if rna else 'dna'}"}},
                                    separators=(",", ":")) + "\n")
            bases[sp] += n
    sub = dst / "processed" / f"{SUBSET}.jsonl"
    sub.write_text("".join(lines), encoding="utf-8", newline="\n")
    (dst / "processed" / f"{CORPUS}.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    sha = hashlib.sha256(sub.read_bytes()).hexdigest()
    base_man = {"source_url": None, "license": None, "version": "smoke", "preprocessing": {},
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (dst / "manifests" / f"{SUBSET}.json").write_text(json.dumps({
        **base_man, "name": SUBSET, "description": "SMOKE TEST synthetic subset", "n_records": len(lines),
        "content_sha256": sha, "split_stats": {"bases": sum(bases.values()), "by_species": dict(bases)},
        "extra": {"parent": {"content_sha256": CKPT_DATA_SHA256, "manifest_sha256": CKPT_MANIFEST_SHA256},
                  "smoke": True}}, indent=2), encoding="utf-8")
    (dst / "manifests" / f"{CORPUS}.json").write_text(json.dumps({
        **base_man, "name": CORPUS, "description": "SMOKE TEST stand-in for the corpus manifest",
        "n_records": len(lines), "content_sha256": CKPT_DATA_SHA256,
        "split_stats": {"source_partitions": {"unspecified": len(lines)},
                        **{f"species:{sp}": 3 for sp in species}}, "extra": {"smoke": True}}, indent=2),
        encoding="utf-8")
    return len(lines)


def smoke_inputs(code_dir):
    """Stage --local-ckpt, sliced --local-eval tasks and a synthetic corpus as the kernel inputs."""
    ck = Path(ARGS.local_ckpt)
    dst = INPUT / "helix-ckpt-final" / CKPT_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != ck.stat().st_size:
        shutil.copyfile(ck, dst)
    if ARGS.local_best_ckpt:
        bck = Path(ARGS.local_best_ckpt)
        bdst = INPUT / "helix-ckpt-final" / BEST_CKPT_FILE
        if not bdst.exists() or bdst.stat().st_size != bck.stat().st_size:
            shutil.copyfile(bck, bdst)
    ev = INPUT / "helix-eval-data" / "data"
    rows = {stem: smoke_slice_task(Path(ARGS.local_eval), ev, stem, ARGS.smoke_rows) for stem in ARGS.smoke_tasks}
    n = smoke_corpus(INPUT / "helix-corpus" / "data", code_dir)
    REPORT["smoke"] = {"tasks": rows, "corpus_records": n, "fake_nonfinite": ARGS.smoke_fake_nonfinite}
    log(f"smoke inputs: tasks {rows}; synthetic corpus {n} records")


# ---- setup stages ------------------------------------------------------------------------------
def setup_versions():
    _, out = sh([sys.executable, "-c", VERSIONS_CODE], cwd=CODE_DIR, tail=5, check=False)
    line = next((l for l in out if l.startswith("VERSIONS ")), None)
    REPORT["versions"] = json.loads(line[len("VERSIONS "):]) if line else {"error": out[-3:]}
    if not LOCAL:
        _, smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                    check=False, tail=8)
        REPORT["nvidia_smi"] = smi
    stage_status("versions", versions=REPORT["versions"])


def setup_inputs():
    """Locate every input by name (Kaggle extracts uploads and nests them unpredictably)."""
    inputs = {}
    cks = find_files(CKPT_FILE)
    inputs["checkpoint_candidates"] = [str(p) for p in cks]
    S["ckpt_src"] = cks[0] if cks else None
    bcks = find_files(BEST_CKPT_FILE)
    inputs["best_checkpoint_candidates"] = [str(p) for p in bcks]
    S["best_ckpt_src"] = bcks[0] if bcks else None
    ev = [d for d in find_dirs("data/processed") if list((d / "data" / "processed").glob("gue__*.jsonl"))]
    S["eval"] = ev[0] / "data" if ev else None
    inputs["eval_data"] = str(S["eval"]) if S["eval"] else None
    sub = find_dirs(f"data/processed/{SUBSET}.jsonl")
    if sub:
        d = sub[0] / "data"
        S.update(subset=d / "processed" / f"{SUBSET}.jsonl", subset_manifest=d / "manifests" / f"{SUBSET}.json",
                 decontam_manifest=d / "manifests" / f"{CORPUS}.json", decontam_jsonl=d / "processed" / f"{CORPUS}.jsonl")
        inputs["corpus"] = {k: {"path": str(S[k]), "bytes": S[k].stat().st_size if S[k].exists() else None}
                            for k in ("subset", "subset_manifest", "decontam_manifest", "decontam_jsonl")}
    else:
        inputs["corpus"] = None
    tasks, missing = [], []
    if S["eval"]:
        for f in sorted((S["eval"] / "processed").glob("*.jsonl")):
            stem = f.stem
            ds = stem.split("__")[0]
            if ds == "beacon" and stem.split("__", 1)[1] not in BEACON_TASKS:
                continue
            if ds not in ("gue", "genomic_benchmarks", "beacon", "rfam", "nt"):
                continue
            if not any(stem == t or (t.endswith("-") and stem.startswith(t)) for t in EVAL_TASKS):
                continue
            man = S["eval"] / "manifests" / f"{stem}.json"
            if not man.exists():
                missing.append(f"{stem} (manifest)")
                continue
            parts = (json.loads(man.read_text(encoding="utf-8")).get("split_stats") or {}).get("source_partitions") or {}
            split = "validation" if ("validation" in parts or "dev" in parts) else "test"
            tasks.append((stem, f, split))
    if not LOCAL:  # the smoke test runs a slice of the panel on purpose
        found = {t for t in EVAL_TASKS if any(s == t or (t.endswith("-") and s.startswith(t)) for s, _, _ in tasks)}
        missing += [t for t in EVAL_TASKS if t not in found]
    S["tasks"] = tasks
    S["missing_tasks"] = missing
    inputs["probe_tasks"] = {s: sp for s, _, sp in tasks}
    inputs["probe_tasks_missing"] = missing
    REPORT["inputs"] = inputs
    stage_status("inputs", **inputs)
    if S["ckpt_src"] is None:
        raise FileNotFoundError(f"{CKPT_FILE} not found under {INPUT}: attach <user>/helix-ckpt-final")
    if S["eval"] is None:
        log("WARNING: helix-eval-data not attached: every probe item will fail")
    if not sub:
        log("WARNING: helix-corpus not attached: validate / final-test / motif-export / efficiency will fail")


def setup_prepare():
    """Copy the checkpoint into the CheckpointManager layout, write the eval configs, strict-load."""
    S["ckpt_root"] = TMP / "g4ckpt"
    dst = S["ckpt_root"] / RUN_NAME / f"{CKPT_TAG}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(S["ckpt_src"])
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    S["g4_cli"] = TMP / "g4_cli.py"
    S["g4_cli"].write_text(G4_CLI, encoding="utf-8")
    device, backend = ("cpu", "portable") if LOCAL else ("cuda", "mamba")
    rc, tail, secs, _ = g4cli("g4-prepare", "--ckpt", dst, "--out-dir", WORK / "configs", "--out", WORK / "prepare.json",
                              "--ckpt-root", S["ckpt_root"], "--run-name", RUN_NAME, "--device", device,
                              "--backend", backend, "--precisions", "fp32", "fp16", "--max-length", PROBE_MAX_LENGTH,
                              "--expect-sha", CKPT_SHA256, "--expect-data-sha", CKPT_DATA_SHA256,
                              "--expect-step", CKPT_STEP, "--expect-numel", CKPT_NUMEL, "--expect-tag", CKPT_TAG,
                              tag="prepare", log_name="prepare")
    prep = json.loads((WORK / "prepare.json").read_text(encoding="utf-8")) if (WORK / "prepare.json").exists() else {}
    REPORT["checkpoint"] = {k: prep.get(k) for k in ("file", "bytes", "sha256", "step", "best_step", "best_metric",
                                                     "tokens_seen", "run_id", "created_at", "helix_version",
                                                     "state_numel", "n_parameters", "manifest_hashes", "train_config",
                                                     "train_env", "problems")}
    REPORT["checkpoint"]["source"] = str(src)
    REPORT["eval_configs"] = prep.get("configs")
    stage_status("prepare", rc=rc, seconds=secs, ok=bool(prep.get("ok")), problems=prep.get("problems"))
    if rc != 0 or not prep.get("ok"):
        raise RuntimeError(f"checkpoint prepare failed (rc={rc}): {prep.get('problems') or tail[-8:]}")
    S["configs"] = {k: Path(v) for k, v in prep["configs"].items()}
    S["device"], S["backend"] = device, backend
    S["best_ok"] = False
    if BEST_CHECK and S.get("best_ckpt_src"):
        bsrc = Path(S["best_ckpt_src"])
        bdst = S["ckpt_root"] / RUN_NAME / f"{BEST_CKPT_TAG}.pt"
        if not bdst.exists() or bdst.stat().st_size != bsrc.stat().st_size:
            shutil.copyfile(bsrc, bdst)
        brc, btail, bsecs, _ = g4cli("g4-prepare", "--ckpt", bdst, "--out-dir", WORK / "configs_best",
                                     "--out", WORK / "prepare_best.json", "--ckpt-root", S["ckpt_root"],
                                     "--run-name", RUN_NAME, "--device", device, "--backend", backend,
                                     "--precisions", "fp32", "--max-length", PROBE_MAX_LENGTH,
                                     "--expect-sha", BEST_CKPT_SHA256, "--expect-data-sha", CKPT_DATA_SHA256,
                                     "--expect-step", BEST_CKPT_STEP, "--expect-numel", CKPT_NUMEL,
                                     "--expect-tag", BEST_CKPT_TAG, tag="prepare-best", log_name="prepare_best")
        bprep = json.loads((WORK / "prepare_best.json").read_text(encoding="utf-8")) if (WORK / "prepare_best.json").exists() else {}
        S["best_ok"] = brc == 0 and bool(bprep.get("ok"))
        REPORT["best_checkpoint"] = {
            "ok": S["best_ok"], "source": str(bsrc), "sha256": bprep.get("sha256"),
            "step": bprep.get("step"), "best_step": bprep.get("best_step"),
            "best_metric": bprep.get("best_metric"), "problems": bprep.get("problems"),
        }
        if not S["best_ok"]:
            log(f"WARNING: best.pt prepare failed (rc={brc}): {bprep.get('problems') or btail[-4:]}")


def setup_corpus_check():
    """g4-corpus-check -> corpus_check.json (the waiver file). Failure blocks the corpus items only."""
    S["corpus_ok"] = False
    if not S.get("subset"):
        S["corpus_problem"] = "helix-corpus (the ablation subset) is not attached"
        stage_status("corpus_check", ok=False, problems=[S["corpus_problem"]])
        return
    S["waiver"] = WORK / "corpus_check.json"
    rc, tail, secs, _ = g4cli("g4-corpus-check", "--config", S["configs"]["fp32"], "--prepare", WORK / "prepare.json",
                              "--decontam-manifest", S["decontam_manifest"], "--subset", S["subset"],
                              "--subset-manifest", S["subset_manifest"], "--decontam-jsonl", S["decontam_jsonl"],
                              "--ablation-sha", ABL_SUBSET_SHA256, "--out", S["waiver"],
                              "--pretrain-sources", Path(CODE_DIR) / "data" / "pretrain_sources.json",
                              tag="corpus-check", log_name="corpus_check")
    res = json.loads(S["waiver"].read_text(encoding="utf-8")) if S["waiver"].exists() else {}
    S["corpus_ok"] = rc == 0 and bool(res.get("ok"))
    if not S["corpus_ok"]:
        S["corpus_problem"] = f"corpus check failed (rc={rc}): {res.get('problems') or tail[-6:]}"
    REPORT["corpus_check"] = {k: res.get(k) for k in ("ok", "problems", "warnings", "identical_split",
                                                      "same_subset_as_t4_ablations", "subset_sha256",
                                                      "decontam_manifest_sha256", "n_species_corpus",
                                                      "n_species_subset", "subset_records", "split_subset")}
    stage_status("corpus_check", rc=rc, seconds=secs, **REPORT["corpus_check"])
    if LOCAL and res.get("warnings"):
        log(f"corpus check warnings (expected in the smoke test): {res['warnings']}")


def setup_mixer_check():
    """Fused vs portable MambaMixer with the G4 backbone (fp32 + fp16); a MISMATCH stops the kernel."""
    if LOCAL:
        REPORT["mixer_agreement"] = {"status": "skipped (local test: portable scan only)"}
        return
    res = mixer_agreement(str(S["configs"]["fp32"]))
    REPORT["mixer_agreement"] = res
    stage_status("mixer_check", **res)
    if res.get("status") == "MISMATCH":
        raise RuntimeError("fused and portable MambaMixer disagree on the G4 backbone: refusing to evaluate")


def restore_previous():
    """Finished items of an earlier version of this kernel (attached to itself) come back."""
    n = 0
    for d in find_dirs("g4eval_done"):
        if str(d).startswith(str(WORK)):
            continue
        for sub in ("g4eval_done", "eval_fp16", "eval_fp32", "eval_best_fp32", "status", "logs", "sidecars"):
            if (d / sub).is_dir():
                shutil.copytree(d / sub, WORK / sub, dirs_exist_ok=True)
                n += 1
        log(f"restored finished items from {d}")
    REPORT["restored_from_previous"] = bool(n)


# ---- the item queue ----------------------------------------------------------------------------
def probe_est(stem, prec):
    key = next((t for t in T4_PROBE_S if stem == t or (t.endswith("-") and stem.startswith(t))), None)
    return T4_PROBE_S.get(key, 300.0) * EST_SCALE[prec]


def sweep_est(stem, prec):
    return T4_SWEEP_S.get(stem, 1500.0) * EST_SCALE[prec]


def make_items(tasks, precision, cross_check, run_sweep, only=None, best_check=False):
    """Priority order (two workers take the first item that fits): the two long corpus passes,
    the probe panel largest first, motif export and efficiency, then the cross-check, best.pt check, and sweep."""
    items = []

    def add(kind, prec, task=None, split=None, data=None, est=0.0, primary=True, label=None, ckpt_tag=CKPT_TAG):
        iid = f"{kind}__{task}__{label or prec}" if task else f"{kind}__{label or prec}"
        items.append({"id": iid, "kind": kind, "precision": prec, "label": label or prec, "task": task,
                      "split": split, "data": str(data) if data else None, "est_s": round(est), "primary": primary,
                      "ckpt_tag": ckpt_tag,
                      "fallback": primary and prec == "fp16" and kind in ("probe", "validate", "final_test", "sweep"),
                      "state": "pending", "attempts": []})

    p, x = precision, other(precision)
    add("validate", p, est=EST_FIXED_S[("validate", p)])
    add("final_test", p, est=EST_FIXED_S[("final_test", p)])
    for stem, f, split in sorted(tasks, key=lambda t: -probe_est(t[0], p)):
        add("probe", p, stem, split, f, probe_est(stem, p))
    add("motif_export", "fp32", est=EST_FIXED_S[("motif_export", "fp32")], label="fp32")
    add("efficiency", p, est=EST_FIXED_S[("efficiency", p)], label="fp16+fp32")
    if cross_check:
        for stem, f, split in sorted(tasks, key=lambda t: -probe_est(t[0], x)):
            add("probe", x, stem, split, f, probe_est(stem, x), primary=False)
    if best_check:
        add("validate", "fp32", est=EST_FIXED_S[("validate", "fp32")], primary=False,
            label="best_fp32", ckpt_tag=BEST_CKPT_TAG)
        add("final_test", "fp32", est=EST_FIXED_S[("final_test", "fp32")], primary=False,
            label="best_fp32", ckpt_tag=BEST_CKPT_TAG)
        for stem, f, split in sorted(tasks, key=lambda t: -probe_est(t[0], "fp32")):
            add("probe", "fp32", stem, split, f, probe_est(stem, "fp32"), primary=False,
                label="best_fp32", ckpt_tag=BEST_CKPT_TAG)
    if run_sweep:
        by = {s: (f, sp) for s, f, sp in tasks}
        for stem in SWEEP_TASKS:
            if stem in by:
                add("sweep", p, stem, by[stem][1], by[stem][0], sweep_est(stem, p))
    if only:
        items = [it for it in items if it["kind"] in only]
    return items


def precondition(it):
    """'' if the item's inputs are present, else why not (the item then fails at once)."""
    if it["kind"] in ("probe", "sweep"):
        f = Path(it["data"])
        man = f.parent.parent / "manifests" / f"{f.stem}.json"
        missing = [str(p) for p in (f, man) if not p.exists()]
        return f"missing input {missing}" if missing else ""
    if not S.get("corpus_ok"):
        return S.get("corpus_problem") or "corpus check did not pass"
    if not Path(S["subset"]).exists():
        return f"missing input {S['subset']}"
    return ""


def calibrated_est(it, prec=None):
    prec = prec or it["precision"]
    est = it["est_s"] if prec == it["precision"] else it["est_s"] / EST_SCALE[it["precision"]] * EST_SCALE[prec]
    group = ("probe", "sweep") if it["kind"] in ("probe", "sweep") else (it["kind"],)
    done = [o for o in ITEMS if o["kind"] in group and o["state"] == "done" and o.get("seconds")]
    if len(done) >= 2 or (done and it["kind"] not in ("probe", "sweep")):
        ratio = sum(o["seconds"] for o in done) / max(1.0, sum(o["est_s"] for o in done))
        est *= min(3.0, max(0.5, ratio))
    return est


def finish(it, state, **kw):
    with LOCK:
        it.update(state=state, finished_at_s=round(elapsed(), 1), **kw)
        write_json(WORK / "status" / f"{it['id']}.json", it)
        if state == "done":
            write_json(WORK / "g4eval_done" / f"{it['id']}.json",
                       {k: it.get(k) for k in ("id", "result_precision", "seconds", "outputs")})
        REPORT["items"] = {o["id"]: {k: o.get(k) for k in ("state", "kind", "task", "split", "label",
                                                           "result_precision", "seconds", "est_s", "gpu", "error",
                                                           "fallback_used", "note")}
                           for o in ITEMS}
        try:
            REPORT["summary"] = summarize()
        except Exception as e:  # noqa: BLE001 (a summary bug must not lose the item results)
            REPORT["summary_error"] = f"{type(e).__name__}: {e}"
        save_report()
    log(f"[{it['id']}] {state.upper()}" + (f" in {it.get('seconds')} s" if it.get("seconds") else "")
        + (f": {str(it.get('error'))[:300]}" if it.get("error") else ""))


def next_item():
    with LOCK:
        for it in ITEMS:
            if it["state"] != "pending":
                continue
            why = precondition(it)
            if why:
                finish(it, "failed", error=f"not started: {why}")
                continue
            left = DEADLINE - time.time() - 60
            est = calibrated_est(it)
            if est * 1.25 > left:
                finish(it, "deferred", error=f"estimate {est:.0f} s x1.25 > {left:.0f} s left before STOP_AFTER_S")
                continue
            it["state"] = "running"
            return it
    return None


def _item_base(it, prec):
    if it.get("ckpt_tag") == BEST_CKPT_TAG:
        return WORK / f"eval_best_{prec}"
    return WORK / (f"eval_{PRECISION}" if it["kind"] == "motif_export" else f"eval_{prec}")


def item_cmd(it, prec):
    """(wrapper args, base dir, waiver?) of one attempt."""
    cfg = S["configs"][prec]
    tag = it.get("ckpt_tag") or CKPT_TAG
    common = ["--config", str(cfg), "--run-name", RUN_NAME, "--tag", tag]
    bdir = _item_base(it, prec)
    k = it["kind"]
    if k == "probe":
        args = ["benchmark", *common, "--data", it["data"], "--mode", "probe", "--split", it["split"],
                "--seeds", "0", "--task", it["task"], "--test-protocol", "both"]
        return args, bdir, False
    if k == "validate":
        return ["validate", *common, "--data", str(S["subset"])], bdir, True
    if k == "final_test":
        return ["final-test", *common, "--data", str(S["subset"])], bdir, True
    if k == "motif_export":
        return (["motif-export", *common, "--data", str(S["subset"]), "--max-examples", str(MOTIF_MAX_EXAMPLES)],
                WORK / f"eval_{PRECISION}", True)
    if k == "efficiency":
        return (["g4-efficiency", *common, "--data", str(S["subset"]), "--lengths", *map(str, EFFICIENCY_LENGTHS),
                 "--dtypes", *S["eff_dtypes"]], WORK / f"eval_{prec}", False)
    if k == "sweep":
        return (["compression-sweep", *common, "--data", it["data"], "--task", it["task"], "--mode", "probe",
                 "--split", it["split"], "--seeds", "0", "--test-protocol", "both", "--thresholds", *SWEEP_THRESHOLDS],
                WORK / f"eval_{prec}", False)
    raise ValueError(k)


def expected_outputs(it, prec):
    base = _item_base(it, prec)
    run = base / "results" / "runs" / RUN_NAME
    c = run / "canonical"
    k = it["kind"]
    if k == "probe":
        return [c / f"{it['task']}__benchmark_full_probe_{it['split']}_seed0.json"]
    if k == "validate":
        return [c / "validation.json"]
    if k == "final_test":
        return [c / "final_test.json"]
    if k == "motif_export":
        return [run / "motifs" / "motif_metrics.json", run / "motifs" / "filters.meme"]
    if k == "efficiency":
        return [c / f"{SUBSET}__eval_efficiency_L{L}_{dt}_seed0.json" for L in EFFICIENCY_LENGTHS for dt in S["eff_dtypes"]]
    if k == "sweep":
        return [c / f"{it['task']}__compression_sweep_probe_knob_t{th}_{it['split']}_seed0.json" for th in SWEEP_THRESHOLDS]
    raise ValueError(k)


def run_item(it, slot):
    it["gpu"] = slot
    it["started_at_s"] = round(elapsed(), 1)
    write_json(WORK / "status" / f"{it['id']}.json", it)
    precs = [it["precision"]]
    while precs:
        prec = precs.pop(0)
        args, base, waive = item_cmd(it, prec)
        name = f"{it['id']}__{prec}" if prec != it["precision"] else it["id"]
        side = WORK / "sidecars" / f"{name}.json"
        side.parent.mkdir(parents=True, exist_ok=True)
        env = {"G4_SIDECAR": str(side)}
        if not LOCAL:
            env["CUDA_VISIBLE_DEVICES"] = str(slot)
        if waive:
            env["G4_WAIVER_FILE"] = str(S["waiver"])
        if LOCAL and ARGS.smoke_fake_nonfinite and prec == "fp16":
            env["G4_FAKE_NONFINITE"] = "1"
        rc, tail, secs, timed_out = g4cli(*args, base=base, tag=f"gpu{slot} {name}", log_name=name, env=env,
                                          timeout=max(30.0, DEADLINE - time.time()))
        side_info = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
        att = {"precision": prec, "rc": rc, "seconds": secs, "timed_out": timed_out, "log": f"logs/{name}.log",
               "sidecar": rel(side), "fused": side_info.get("fused"), "peak_vram_gb": side_info.get("peak_vram_gb"),
               "g4_eval": side_info.get("g4_eval"),
               "checks": [{k: c.get(k) for k in ("what", "rows", "nonfinite_rows", "max_abs", "nonfinite", "mlm")}
                          for c in side_info.get("checks", [])][:6]}
        outs = expected_outputs(it, prec)
        missing = [rel(p) for p in outs if not p.exists()]
        # On the GPU every item that runs the backbone must have run the fused scan (ssm_backend mamba
        # raises instead of falling back; this also catches a wrapper that never reached the model).
        att["fused_verified"] = bool((att["fused"] or {}).get("verified"))
        unfused = rc == 0 and not LOCAL and it["kind"] in RUNS_BACKBONE and not att["fused_verified"]
        if rc == 0 and not missing and not unfused:
            att["ok"] = True
            it["attempts"].append(att)
            finish(it, "done", result_precision=prec, seconds=round(sum(a["seconds"] for a in it["attempts"]), 1),
                   outputs=[rel(p) for p in outs])
            if it.get("fallback_used"):
                with LOCK:
                    twin = next((o for o in ITEMS if o["kind"] == it["kind"] and o["task"] == it["task"]
                                 and o["precision"] == "fp32" and o["state"] == "pending"), None)
                    if twin:
                        finish(twin, "skipped", note=f"the fp32 result came from the fallback of {it['id']}")
            return
        if unfused:
            att["error"] = f"exit 0 but the fused scan was not verified in this process: {att['fused']}"
            it["attempts"].append(att)
            finish(it, "failed", error=att["error"], seconds=secs)
            return
        if rc == NONFINITE_RC:
            att["nonfinite"] = True
            att["error"] = next((l for l in tail if l.startswith("G4_NONFINITE")), "non-finite")
            it["attempts"].append(att)
            if it.get("fallback") and prec == "fp16":
                left = DEADLINE - time.time() - 60
                if calibrated_est(it, "fp32") * 1.25 > left:
                    finish(it, "nonfinite", error=f"fp16 non-finite; no time left for the fp32 rerun ({left:.0f} s)")
                    return
                log(f"[{it['id']}] NON-FINITE in fp16 -> rerunning this item in fp32 (recorded)")
                it["fallback_used"] = True
                precs.append("fp32")
                continue
            finish(it, "nonfinite", error=att["error"], seconds=secs)
            return
        att["error"] = ("killed at STOP_AFTER_S; " if timed_out else "") + (
            f"exit 0 but missing outputs {missing}" if rc == 0 else " | ".join(tail[-12:])[-1500:])
        it["attempts"].append(att)
        finish(it, "killed_at_deadline" if timed_out else "failed", error=att["error"], seconds=secs)
        return


def worker(slot):
    while True:
        it = next_item()
        if it is None:
            return
        try:
            run_item(it, slot)
        except Exception as e:  # noqa: BLE001 (one broken item must not stop the queue)
            finish(it, "failed", error=f"kernel error: {type(e).__name__}: {e}"[-1500:])


def heartbeat():
    while not STOP_HB.is_set():
        with LOCK:
            hb = {"stamp": STAMP, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(elapsed()),
                  "stop_after_s": STOP_AFTER, "running": {it["id"]: it.get("gpu") for it in ITEMS if it["state"] == "running"},
                  "states": dict(Counter(it["state"] for it in ITEMS))}
        try:
            write_json(WORK / "heartbeat.json", hb)
        except OSError:
            pass
        STOP_HB.wait(60)


# ---- summary -----------------------------------------------------------------------------------
def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return round(sum(xs) / len(xs), 4) if xs else None


def _metrics(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("metrics") or {}


def summarize():
    out = {"probe": {}, "validate": {}, "final_test": {}, "efficiency": {}, "ablation_reference": ABLATION_REFERENCE}
    tasks = S.get("tasks") or []
    for prec in ("fp32", "fp16"):
        c = WORK / f"eval_{prec}" / "results" / "runs" / RUN_NAME / "canonical"
        rows = {}
        for stem, _, split in tasks:
            m = _metrics(c / f"{stem}__benchmark_full_probe_{split}_seed0.json")
            if m is None:
                continue
            md = _metrics(c / f"{stem}__benchmark_full_probe_{split}_dedup_seed0.json") or {}
            rows[stem] = {"split": split, "mcc": m.get("mcc"), "mcc_dedup": md.get("mcc"),
                          "macro_f1": m.get("macro_f1"), "auroc": m.get("auroc")}
        if rows:
            rna = [r["mcc"] for s, r in rows.items() if s.startswith(("beacon__", "rfam__"))]
            dna = [r["mcc"] for s, r in rows.items() if not s.startswith(("beacon__", "rfam__"))]
            out["probe"][prec] = {"n_tasks": len(rows), "complete_panel": len(rows) == 18,
                                  "mean_mcc": _mean([r["mcc"] for r in rows.values()]),
                                  "mean_mcc_dedup": _mean([r["mcc_dedup"] for r in rows.values()]),
                                  "mean_mcc_dna": _mean(dna), "mean_mcc_rna": _mean(rna), "tasks": rows}
        for fname, key in (("validation.json", "validate"), ("final_test.json", "final_test")):
            m = _metrics(c / fname)
            if m is not None:
                out[key][prec] = {k: m.get(k) for k in ("mlm", "mlm_accuracy", "total", "motif", "ratio",
                                                        "compression_ratio", "efficiency")}
        for L in EFFICIENCY_LENGTHS:
            for dt in ("fp16", "fp32"):
                m = _metrics(c / f"{SUBSET}__eval_efficiency_L{L}_{dt}_seed0.json")
                if m is not None:
                    out["efficiency"][f"L{L}_{dt}"] = {**(m.get("efficiency") or {}), **(m.get("tokenization") or {})}
    a, b = out["probe"].get("fp32"), out["probe"].get("fp16")
    if a and b:
        common = sorted(set(a["tasks"]) & set(b["tasks"]))
        diffs = [b["tasks"][t]["mcc"] - a["tasks"][t]["mcc"] for t in common
                 if isinstance(b["tasks"][t]["mcc"], float) and isinstance(a["tasks"][t]["mcc"], float)]
        out["probe_fp16_minus_fp32"] = {"n_tasks": len(diffs), "mean": _mean(diffs),
                                        "max_abs": round(max(map(abs, diffs)), 4) if diffs else None}
    prim = {}
    for it in ITEMS:
        if it["kind"] == "probe" and it["primary"]:
            prim[it["task"]] = it.get("result_precision") or it["state"]
    out["probe_primary_precision_per_task"] = prim
    mm = WORK / f"eval_{PRECISION}" / "results" / "runs" / RUN_NAME / "motifs" / "motif_metrics.json"
    if mm.exists():
        d = json.loads(mm.read_text(encoding="utf-8"))
        out["motif_export"] = {"n_filters": d.get("n_filters"), "n_seqlet_motifs": d.get("n_seqlet_motifs")}
    bc = WORK / "eval_best_fp32" / "results" / "runs" / RUN_NAME / "canonical"
    if bc.exists():
        brows = {}
        for stem, _, split in tasks:
            m = _metrics(bc / f"{stem}__benchmark_full_probe_{split}_seed0.json")
            if m is None:
                continue
            md = _metrics(bc / f"{stem}__benchmark_full_probe_{split}_dedup_seed0.json") or {}
            brows[stem] = {"split": split, "mcc": m.get("mcc"), "mcc_dedup": md.get("mcc")}
        bcheck = {}
        if brows:
            rna = [r["mcc"] for s, r in brows.items() if s.startswith(("beacon__", "rfam__"))]
            dna = [r["mcc"] for s, r in brows.items() if not s.startswith(("beacon__", "rfam__"))]
            bcheck["probe_fp32"] = {
                "n_tasks": len(brows), "complete_panel": len(brows) == 18,
                "mean_mcc": _mean([r["mcc"] for r in brows.values()]),
                "mean_mcc_dedup": _mean([r["mcc_dedup"] for r in brows.values()]),
                "mean_mcc_dna": _mean(dna), "mean_mcc_rna": _mean(rna), "tasks": brows,
            }
            if out["probe"].get("fp32"):
                f_tasks = out["probe"]["fp32"]["tasks"]
                shared = sorted(set(f_tasks) & set(brows))
                deltas = [f_tasks[t]["mcc"] - brows[t]["mcc"] for t in shared
                          if isinstance(f_tasks[t]["mcc"], float) and isinstance(brows[t]["mcc"], float)]
                bcheck["final_minus_best_mcc"] = {"n_tasks": len(deltas), "mean": _mean(deltas),
                                                  "max_abs": round(max(map(abs, deltas)), 4) if deltas else None}
        for fname, key in (("validation.json", "validate_fp32"), ("final_test.json", "final_test_fp32")):
            m = _metrics(bc / fname)
            if m is not None:
                bcheck[key] = {k: m.get(k) for k in ("mlm", "mlm_accuracy", "total", "motif", "ratio", "compression_ratio")}
        if bcheck:
            out["best_check"] = bcheck
    return out


# ---- main --------------------------------------------------------------------------------------
def main():
    global PRECISION, CROSS_CHECK, RUN_SWEEP, STOP_AFTER, DEADLINE, STAMP
    PRECISION = ARGS.precision or PRECISION
    CROSS_CHECK = CROSS_CHECK if ARGS.cross_check is None else ARGS.cross_check
    RUN_SWEEP = RUN_SWEEP or ARGS.sweep
    STOP_AFTER = float(ARGS.stop_after_s or STOP_AFTER_S)
    if PRECISION not in ("fp16", "fp32"):
        raise SystemExit(f"PRECISION must be fp16 or fp32, not {PRECISION!r}")
    if LOCAL:
        CROSS_CHECK = bool(ARGS.smoke_cross_check)
    DEADLINE = T0 + STOP_AFTER
    STAMP = f"{KERNEL_SLUG}-{time.strftime('%Y%m%dT%H%M%S')}"
    S["eff_dtypes"] = ["fp32"] if LOCAL else ["fp16", "fp32"]
    REPORT.update(stamp=STAMP, settings={"PRECISION": PRECISION, "CROSS_CHECK": CROSS_CHECK, "RUN_SWEEP": RUN_SWEEP,
                                         "STOP_AFTER_S": STOP_AFTER, "only": ARGS.only},
                  notes=NOTES, run_name=RUN_NAME, expected_checkpoint_sha256=CKPT_SHA256)
    if LOCAL:
        REPORT["notes"]["smoke"] = ("LOCAL SMOKE TEST: CPU, portable scan, fp32 numerics whatever the label "
                                    "(autocast is CUDA-only), a few rows per task, synthetic corpus: not results.")
    threading.Thread(target=heartbeat, daemon=True).start()

    code = find_code()
    stage("install", lambda: install_package(code), done_check=lambda: False)
    REPORT["bundle_matches_expected"] = REPORT.get("bundle_sha256") == EXPECTED_BUNDLE_SHA256
    if not REPORT["bundle_matches_expected"]:
        log(f"WARNING: helix-code bundle {REPORT.get('bundle_sha256')} is not the tested {EXPECTED_BUNDLE_SHA256[:12]}")
    if LOCAL:
        smoke_inputs(CODE_DIR)

    def mamba():
        info = install_mamba(allow_build=True, build_budget_s=ARGS.mamba_build_min * 60, keep_wheels=WORK / "wheels")
        REPORT["mamba"] = info
        REPORT["fused_path_active"] = bool(info.get("ok"))
        stage_status("mamba", method=info.get("method"), ok=info.get("ok"),
                     mamba_ssm=(info.get("check") or {}).get("mamba_ssm"))
        if not LOCAL and not info.get("ok"):
            raise RuntimeError("the fused selective scan is unavailable on the GPU: refusing the portable fallback "
                               "(the model was pre-trained with the fused scan)")

    stage("mamba", mamba, done_check=lambda: False)
    REPORT["ssm_backend_eval"] = "portable (local test)" if LOCAL else "mamba (fused, no fallback)"
    stage("versions", setup_versions, done_check=lambda: False)
    stage("inputs", setup_inputs, done_check=lambda: False)
    stage("prepare", setup_prepare, done_check=lambda: False)
    only = set(ARGS.only) if ARGS.only else None
    if not only or only & {"validate", "final_test", "motif_export", "efficiency"}:
        try:
            stage("corpus_check", setup_corpus_check, done_check=lambda: False)
        except Exception as e:  # noqa: BLE001 (blocks the corpus items only)
            S["corpus_ok"] = False
            S["corpus_problem"] = f"corpus check crashed: {e}"
    stage("mixer_check", setup_mixer_check, done_check=lambda: False)
    restore_previous()

    n_slots = 1
    if not LOCAL:
        _, out = sh(["nvidia-smi", "-L"], check=False)
        n_gpu = sum(1 for l in out if l.startswith("GPU "))
        REPORT["gpus_visible"] = n_gpu
        if n_gpu < 1:
            raise RuntimeError("no GPU visible: set enable_gpu / --accelerator NvidiaTeslaT4")
        n_slots = min(2, n_gpu)
    tasks = S["tasks"]
    if LOCAL and ARGS.smoke_tasks:
        tasks = [t for t in tasks if t[0] in ARGS.smoke_tasks]
    with LOCK:
        use_best = bool(BEST_CHECK and S.get("best_ok") and (not LOCAL or ARGS.local_best_ckpt))
        ITEMS.extend(make_items(tasks, PRECISION, CROSS_CHECK, RUN_SWEEP, only, best_check=use_best))
        for stem in S.get("missing_tasks") or []:
            if not only or "probe" in only:
                ITEMS.append({"id": f"probe__{stem}__{PRECISION}", "kind": "probe", "precision": PRECISION,
                              "task": stem, "state": "pending", "attempts": [], "est_s": 0, "primary": True,
                              "data": str(Path(S["eval"] or INPUT) / "processed" / f"{stem}.jsonl"), "split": None})
        for it in ITEMS:
            mark = WORK / "g4eval_done" / f"{it['id']}.json"
            if mark.exists():
                it.update(json.loads(mark.read_text(encoding="utf-8")), state="done", note="restored")
        REPORT["plan"] = [{k: it[k] for k in ("id", "est_s", "state")} for it in ITEMS]
        REPORT["estimate_gpu_s"] = round(sum(it["est_s"] for it in ITEMS if it["state"] == "pending"))
        REPORT["estimate_wall_s"] = round(REPORT["estimate_gpu_s"] / n_slots)
        REPORT["workers"] = n_slots
        save_report()
    log(f"{len(ITEMS)} items on {n_slots} worker(s); estimate {REPORT['estimate_gpu_s'] / 3600:.2f} GPU-h of work, "
        f"~{REPORT['estimate_wall_s'] / 3600:.2f} h wall; deadline {STOP_AFTER / 3600:.2f} h after start")

    def queue():
        ths = [threading.Thread(target=worker, args=(slot,)) for slot in range(n_slots)]
        [t.start() for t in ths]
        [t.join() for t in ths]

    stage("eval_queue", queue, done_check=lambda: False)
    STOP_HB.set()
    with LOCK:
        states = Counter(it["state"] for it in ITEMS)
        REPORT["final_states"] = dict(states)
        REPORT["incomplete"] = any(s in ("deferred", "killed_at_deadline", "pending") for s in states)
        REPORT["failed_items"] = [it["id"] for it in ITEMS if it["state"] == "failed"]
        REPORT["nonfinite_items"] = [it["id"] for it in ITEMS if it["state"] == "nonfinite"]
        REPORT["summary"] = summarize()
        save_report()
    log(f"final states: {dict(states)}")
    if REPORT["failed_items"]:
        log(f"FAILED items (see status/<item>.json): {REPORT['failed_items']}")
    if REPORT["incomplete"]:
        log("INCOMPLETE: attach this kernel to itself (kernel_sources) and push again to finish the deferred items")
    s = REPORT["summary"].get("probe", {})
    for prec, row in s.items():
        log(f"probe {prec}: {row['n_tasks']} tasks, mean MCC {row['mean_mcc']} (DNA {row['mean_mcc_dna']}, "
            f"RNA {row['mean_mcc_rna']}); ablation full = {ABLATION_REFERENCE['full_mean_probe_mcc']}")
    # Item failures are in the report; exit 0 so a later version can attach this output and resume.


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default=None, help="override PRECISION")
    ap.add_argument("--cross-check", dest="cross_check", action="store_true", default=None)
    ap.add_argument("--no-cross-check", dest="cross_check", action="store_false")
    ap.add_argument("--sweep", action="store_true", help="also run the compression sweep (RUN_SWEEP)")
    ap.add_argument("--stop-after-s", type=float, default=None, help="override STOP_AFTER_S")
    ap.add_argument("--only", nargs="+", default=None,
                    choices=["probe", "validate", "final_test", "motif_export", "efficiency", "sweep"])
    ap.add_argument("--mamba-build-min", type=float, default=100,
                    help="source-build budget when no cached or release mamba-ssm wheel matches")
    ap.add_argument("--smoke", action="store_true", help="local CPU smoke test (implies --local-test)")
    ap.add_argument("--local-ckpt", default=None, help="smoke: the weights-only final.pt checkpoint file")
    ap.add_argument("--local-best-ckpt", default=None, help="smoke: optional weights-only best.pt checkpoint file")
    ap.add_argument("--local-eval", default=None, help="smoke: a helix_model/data dir (processed/ + manifests/)")
    ap.add_argument("--smoke-tasks", nargs="+", default=["gue__mouse_3", "beacon__noncoding_rna_family"])
    ap.add_argument("--smoke-rows", type=int, default=48, help="smoke: train rows per task (eval rows: a third)")
    ap.add_argument("--smoke-cross-check", action="store_true", help="smoke: exercise the cross-check items")
    ap.add_argument("--smoke-fake-nonfinite", action="store_true",
                    help="smoke: make every fp16 attempt report non-finite (tests the fp32 fallback)")
    ARGS = ap.parse_args()
    if ARGS.smoke:
        ARGS.local_test = True
        if not (ARGS.local_ckpt and ARGS.local_eval):
            raise SystemExit("--smoke needs --local-ckpt and --local-eval")
    STOP_AFTER = STOP_AFTER_S
    init_env(ARGS, "helix_g4_eval")
    run_main(main)
