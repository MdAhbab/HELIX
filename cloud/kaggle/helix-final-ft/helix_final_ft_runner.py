#!/usr/bin/env python3
"""Kaggle T4x2 runner for Phase 4 Preregistered 18-Task Matched Fine-Tuning (`HELIX_FINAL_PREREG.md` §5).

Protocol per task (assigned to this batch):
  - Phase 1 (`lr_grid`, runs first across all batch tasks on 2 T4 GPUs):
      Fit `seed=0` at `lr in {1e-4, 3e-4, 1e-3}` with fp16 AMP (`helix.baselines.runner.run_task`,
      model `helix_final`, `--run-name ext_helix_final`, official `test` and `test_dedup` canonical JSONs).
      Select `selected_lr` strictly by highest finite validation MCC (`best_val_mcc`); any diverged run
      is recorded and excluded from selection.
  - Phase 2 (`multi_seed`, runs immediately after Phase 1 in the same session):
      Fit `seeds=[1, 2]` at `selected_lr` (`helix.baselines.runner.run_task`, `skip_existing=True`),
      producing 3-seed (`0, 1, 2`) test & dedup MCC at the validation-chosen LR without requiring a
      second Kaggle wave.

Outputs (/kaggle/working):
  - `results/runs/ext_helix_final/canonical/*.json` (exact `helix.baselines` layout for `ext_lrselect.py` / `ext_compare.py`)
  - `final_ft/lr_grid/<task>.json` (Phase 1 3-LR validation selection record)
  - `final_ft/tasks/<task>.json` (Phase 1 + Phase 2 complete 3-seed record)
  - `final_ft/summary.json` and `final_ft/SUMMARY.md`
  - `<KERNEL>_report.json`
"""
from __future__ import annotations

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

# ==== SPEC BEGIN ====
KERNEL_SLUG = "helix-final-ft-template"
TASKS_SPEC: list[dict] = []
CONFIG: dict = {
    "model_key": "helix_final",
    "checkpoint_run": "helix-final-v2c-jepa-seed0",
    "checkpoint_tag": "final",
    "lrs": [1e-4, 3e-4, 1e-3],
    "extra_seeds": [1, 2],
    "max_nt": 1022,
    "max_steps": 3000,
    "eval_every": 250,
    "patience": 5,
    "stop_after_s": int(11.25 * 3600),
}
# ==== SPEC END ====


def find_eval_dir() -> Path | None:
    for d in find_dirs("processed"):
        cand = d / "processed"
        if any(cand.glob("*.jsonl")):
            return cand
    for d in find_dirs("beacon__noncoding_rna_family.jsonl"):
        return d
    return None


def resolve_task_file(eval_dir: Path, task_spec: str) -> Path:
    if task_spec.endswith("-"):
        matches = sorted(
            p for p in eval_dir.glob(f"{task_spec}*.jsonl")
            if not p.name.endswith(".removed.jsonl")
        )
        if not matches:
            raise FileNotFoundError(f"No task file matching prefix {task_spec!r} in {eval_dir}")
        return matches[0]
    p = eval_dir / f"{task_spec}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Task file missing: {p}")
    return p


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _task_slug(task_spec: str) -> str:
    return task_spec.rstrip("-")


def restore_prior_outputs(tasks: list[dict], out_root: Path, results_base: Path) -> int:
    """Copy completed canonical/ext_done records for assigned tasks from attached prior kernel outputs."""
    prefixes = tuple(_task_slug(t["task"]) for t in tasks)
    copied = 0
    model_key = str(CONFIG.get("model_key", "helix_final"))
    dst_run = results_base / f"results/runs/ext_{model_key}"
    # Check both `results/runs/...` (kernel_sources) and `runs/...` (Kaggle `--dir-mode zip` strips top `results/`)
    for run_rel in (f"results/runs/ext_{model_key}", f"runs/ext_{model_key}"):
        for d in find_dirs(run_rel):
            src_run = d / run_rel
            for sub in ("canonical", "ext_done", "efficiency", "tables", "predictions"):
                sdir = src_run / sub
                if not sdir.exists():
                    continue
                for p in sdir.iterdir():
                    if p.is_file() and p.name.startswith(prefixes):
                        target = dst_run / sub / p.name
                        if not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(p, target)
                            copied += 1

    for d in find_dirs("final_ft"):
        src_ft = d / "final_ft"
        for sub in ("lr_grid", "tasks"):
            sdir = src_ft / sub
            if not sdir.exists():
                continue
            for p in sdir.glob("*.json"):
                if p.stem.startswith(prefixes):
                    target = out_root / sub / p.name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, target)
                        copied += 1

    if copied:
        log(f"Restored {copied} prior output files for {prefixes} from attached inputs")
    return copied


def _is_divergence_exc(exc: BaseException) -> bool:
    msg = str(exc)
    return (
        "diverged before any validation check" in msg
        or "Input contains NaN" in msg
        or "Input contains infinity" in msg
    )


def _is_oom_exc(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def run_phase_worker(
    phase: str,
    task_entry: dict,
    eval_dir: Path,
    out_root: Path,
    results_base: Path,
    *,
    seed_one: int | None = None,
) -> None:
    """Execute Phase 1 (`lr_grid`), per-seed worker (`seed_one`), or Phase 2 (`multi_seed`) in an isolated subprocess."""
    import gc
    import math
    import statistics

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from helix.baselines.registry import MODELS, ModelSpec
    from helix.baselines.runner import Overrides, condition_name, result_name, run_dir_for, run_task

    task_spec = task_entry["task"]
    tslug = _task_slug(task_spec)
    data_path = resolve_task_file(eval_dir, task_spec)
    actual_stem = data_path.stem

    device_str = "cuda:0" if (torch.cuda.is_available() and not LOCAL) else "cpu"
    device = torch.device(device_str)
    max_nt = int(task_entry.get("max_nt", CONFIG.get("max_nt", 1022)))
    batch_size = 4 if LOCAL else int(task_entry.get("batch_size", 16))
    grad_accum = 1 if LOCAL else int(task_entry.get("grad_accum", 2))
    max_steps = int(CONFIG["max_steps"])
    eval_every = int(CONFIG["eval_every"])
    patience = int(CONFIG["patience"])
    lrs = [float(x) for x in task_entry.get("lrs", CONFIG.get("lrs", [1e-4, 3e-4, 1e-3]))]
    extra_seeds = [int(s) for s in task_entry.get("extra_seeds", CONFIG.get("extra_seeds", [1, 2]))]

    model_key = str(CONFIG.get("model_key", "helix_final"))
    if task_entry.get("checkpoint_path"):
        spec = ModelSpec(
            key=model_key,
            kind="helix",
            family="joint",
            loader="helix",
            stack="torch",
            max_tokens=max_nt + 2,
            max_nt=max_nt,
            lr_full=1e-4,
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_steps=max_steps,
            eval_every=eval_every,
            patience=patience,
            amp=not LOCAL,
            needs_mamba=not LOCAL,
            pip_requires=("mamba_ssm",) if not LOCAL else (),
            extra={
                "checkpoint_run": CONFIG.get("checkpoint_run", model_key),
                "checkpoint_tag": CONFIG.get("checkpoint_tag", "final"),
                "checkpoint_path": task_entry["checkpoint_path"],
            },
        )
    else:
        base_spec = MODELS[model_key]
        spec = ModelSpec(
            **{
                **base_spec.to_dict(),
                "max_tokens": max_nt + 2,
                "max_nt": max_nt,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "max_steps": max_steps,
                "eval_every": eval_every,
                "patience": patience,
                "amp": not LOCAL,
                "needs_mamba": not LOCAL,
                "pip_requires": ("mamba_ssm",) if not LOCAL else (),
            }
        )

    run_name = f"ext_{model_key}"
    rdir = run_dir_for(results_base, run_name)
    grid_file = out_root / "lr_grid" / f"{tslug}.json"
    task_file = out_root / "tasks" / f"{tslug}.json"

    def _run_guarded(lr_val: float, seeds_list: list[int], tag_label: str) -> tuple[bool, str | None]:
        """Run `run_task` with automatic effective-batch-preserving OOM step-down and divergence capture."""
        cur_bs, cur_ga = batch_size, grad_accum
        while True:
            over = Overrides(
                lr=lr_val,
                max_nt=max_nt,
                batch_size=cur_bs,
                grad_accum=cur_ga,
                max_steps=max_steps,
                eval_every=eval_every,
                patience=patience,
                amp=not LOCAL,
            )
            try:
                run_task(
                    spec,
                    data_path,
                    run_name=run_name,
                    base_dir=results_base,
                    seeds=seeds_list,
                    mode="full",
                    over=over,
                    device=device_str,
                    skip_existing=True,
                    log=lambda m, tl=tag_label: log(f"[{tl}] {m}"),
                )
                return True, None
            except BaseException as exc:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if _is_oom_exc(exc) and cur_bs >= 4 and not LOCAL:
                    new_bs, new_ga = cur_bs // 2, cur_ga * 2
                    log(
                        f"[{tag_label}] CUDA OOM at batch={cur_bs}x{cur_ga}; "
                        f"stepping down to batch={new_bs}x{new_ga} (same effective batch {new_bs * new_ga})"
                    )
                    cur_bs, cur_ga = new_bs, new_ga
                    continue
                if isinstance(exc, (RuntimeError, ValueError)) and _is_divergence_exc(exc):
                    return False, str(exc)
                raise

    def _read_seed_record(lr_val: float, seed_val: int) -> dict:
        cond = condition_name(spec, "full", lr_val)
        test_json = rdir / "canonical" / f"{result_name(actual_stem, f'ext_{cond}_test_seed{seed_val}')}.json"
        dedup_json = rdir / "canonical" / f"{result_name(actual_stem, f'ext_{cond}_test_dedup_seed{seed_val}')}.json"
        rec_test = json.loads(test_json.read_text(encoding="utf-8"))
        rec_dedup = json.loads(dedup_json.read_text(encoding="utf-8")) if dedup_json.exists() else {}
        sel = rec_test["provenance"]["selection"]
        return {
            "lr": lr_val,
            "seed": seed_val,
            "condition": cond,
            "best_val_mcc": float(sel.get("best_val_mcc", float("-inf"))),
            "best_step": sel.get("best_step"),
            "steps_run": (rec_test["provenance"].get("matched_compute") or {}).get("steps_run"),
            "stopped_early": sel.get("stopped_early"),
            "diverged_at_step": sel.get("diverged_at_step"),
            "test_metrics": rec_test["metrics"],
            "test_dedup_metrics": rec_dedup.get("metrics", {}),
            "checkpoint_info": rec_test["resolved_config"]["ext_baseline"].get("helix_checkpoint", {}),
        }

    if phase == "lr_grid":
        if grid_file.exists():
            log(f"[{tslug}] lr_grid already complete, skipping")
            return
        t0 = time.time()
        trials = []
        best_trial = None
        for lr in lrs:
            ok, err_msg = _run_guarded(lr, [0], f"{tslug} lr_grid lr={lr:g}")
            if not ok:
                log(f"[{tslug}] lr={lr:g} diverged without finite checkpoint: {err_msg}")
                trials.append({
                    "lr": lr,
                    "seed": 0,
                    "best_val_mcc": float("-inf"),
                    "best_step": 0,
                    "stopped_early": True,
                    "diverged_at_step": 1,
                    "pre_check_diverged": True,
                    "test_metrics": {},
                    "test_dedup_metrics": {},
                    "error": err_msg,
                })
                continue

            trial = _read_seed_record(lr, 0)
            trials.append(trial)
            val_mcc = trial["best_val_mcc"]
            # Preregistration rule: a run with no valid validation MCC is not selectable;
            # finite validation checkpoints saved before divergence keep their best finite val MCC.
            selectable = math.isfinite(val_mcc) and not trial.get("pre_check_diverged")
            if selectable and (best_trial is None or val_mcc > best_trial["best_val_mcc"]):
                best_trial = trial
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if best_trial is None:
            raise RuntimeError(f"[{tslug}] All LR grid points failed to produce a finite validation MCC")

        _write_json(grid_file, {
            "task_spec": task_spec,
            "task_stem": actual_stem,
            "model_key": model_key,
            "selected_lr": best_trial["lr"],
            "seed0_best_val_mcc": best_trial["best_val_mcc"],
            "seed0_test": best_trial["test_metrics"],
            "seed0_test_dedup": best_trial["test_dedup_metrics"],
            "any_diverged": any(t.get("diverged_at_step") is not None for t in trials),
            "lr_1e3_diverged": any(
                t.get("diverged_at_step") is not None for t in trials if abs(t["lr"] - 1e-3) < 1e-9
            ),
            "trials": trials,
            "wall_seconds_lr_grid": round(time.time() - t0, 1),
        })
        return

    if phase == "seed_one":
        if seed_one is None:
            raise ValueError("seed_one phase requires --seed")
        if task_file.exists():
            log(f"[{tslug}] multi_seed already complete, skipping seed={seed_one}")
            return
        if not grid_file.exists():
            raise FileNotFoundError(f"[{tslug}] Missing lr_grid result {grid_file}")
        gdata = json.loads(grid_file.read_text(encoding="utf-8"))
        sel_lr = float(gdata["selected_lr"])
        ok, err_msg = _run_guarded(sel_lr, [int(seed_one)], f"{tslug} seed={seed_one}")
        if not ok:
            raise RuntimeError(f"[{tslug}] seed={seed_one} diverged at selected_lr={sel_lr:g}: {err_msg}")
        return

    if phase == "multi_seed":
        if task_file.exists():
            log(f"[{tslug}] multi_seed already complete, skipping")
            return
        if not grid_file.exists():
            raise FileNotFoundError(f"[{tslug}] Missing lr_grid result {grid_file}")
        gdata = json.loads(grid_file.read_text(encoding="utf-8"))
        sel_lr = float(gdata["selected_lr"])
        t0 = time.time()
        if extra_seeds:
            ok, err_msg = _run_guarded(sel_lr, extra_seeds, f"{tslug} seeds={extra_seeds}")
            if not ok:
                raise RuntimeError(f"[{tslug}] seeds={extra_seeds} diverged at selected_lr={sel_lr:g}: {err_msg}")

        all_seeds = [0, *extra_seeds]
        seed_records = [_read_seed_record(sel_lr, s) for s in all_seeds]
        test_mccs = [float(r["test_metrics"]["mcc"]) for r in seed_records if "mcc" in r["test_metrics"]]
        dedup_mccs = [
            float(r["test_dedup_metrics"]["mcc"])
            for r in seed_records
            if "mcc" in r.get("test_dedup_metrics", {})
        ]
        _write_json(task_file, {
            **gdata,
            "seeds_evaluated": all_seeds,
            "seed_records_at_selected_lr": seed_records,
            "mean_test_mcc": round(statistics.mean(test_mccs), 6) if test_mccs else None,
            "sd_test_mcc": round(statistics.stdev(test_mccs), 6) if len(test_mccs) > 1 else 0.0,
            "mean_test_dedup_mcc": round(statistics.mean(dedup_mccs), 6) if dedup_mccs else None,
            "sd_test_dedup_mcc": round(statistics.stdev(dedup_mccs), 6) if len(dedup_mccs) > 1 else 0.0,
            "wall_seconds_multi_seed": round(time.time() - t0, 1),
            "wall_seconds_total": round(float(gdata.get("wall_seconds_lr_grid", 0.0)) + (time.time() - t0), 1),
        })
        return

    raise ValueError(f"Unknown phase: {phase!r}")


def _make_local_test_sandbox() -> tuple[list[dict], Path]:
    """Build 2 synthetic tasks (including an `rfam__multi-<hash>` prefix task) + tiny HELIX checkpoint."""
    import numpy as np
    import torch
    from helix.build import build_model
    from helix.config.loader import load_config

    sb = TMP / "final_ft_synth"
    eval_dir = sb / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    for fname, mod, alpha in (
        ("gue__mouse_3.jsonl", "DNA", "ACGT"),
        ("rfam__multi-abcdef012345.jsonl", "RNA", "ACGU"),
    ):
        rows = []
        for i in range(48):
            lbl = i % 2
            motif = ("GATTACAGAT" if mod == "DNA" else "GAUUACAGAU") if lbl else "CCCCGGGGCC"
            body = "".join(rng.choice(list(alpha), size=64))
            seq = body[:20] + motif + body[30:]
            split = "train" if i < 32 else ("validation" if i < 40 else "test")
            rows.append(json.dumps({
                "sequence": seq, "modality": mod, "function_label": str(lbl),
                "record_id": f"{fname}_{i}", "meta": {"source_split": split},
            }))
        (eval_dir / fname).write_text("\n".join(rows) + "\n", encoding="utf-8")

    cfg = load_config(CODE_DIR / "configs" / "tiny.yaml", overrides={
        "data": {"max_length": 64},
        "model": {
            "tokenizer": {"rc_symmetric_dna_only": True, "target_compression": 4.0},
            "backbone": {"ssm_backend": "portable", "norm_type": "rmsnorm", "qk_norm": True, "layer_scale_init": 0.1},
            "heads": {"latent_predictor": True},
        },
        "loss": {"per_modality_ratio_loss": True, "lambda_jepa": 0.1, "lambda_sigreg": 0.0},
    })
    model = build_model(cfg, initialize_motifs=False)
    ckpt = sb / "helix-final-v2c-jepa-seed0__final.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "train_state": {"step": 65000}}, ckpt)

    tasks = [
        {"task": "gue__mouse_3", "checkpoint_path": str(ckpt), "max_nt": 62, "lrs": [1e-4, 3e-4], "extra_seeds": [1, 2]},
        {"task": "rfam__multi-", "checkpoint_path": str(ckpt), "max_nt": 62, "lrs": [1e-4, 3e-4], "extra_seeds": [1, 2]},
    ]
    return tasks, eval_dir


def summarize_final_ft(out_root: Path) -> dict:
    grid_dir = out_root / "lr_grid"
    task_dir = out_root / "tasks"
    grid_recs = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(grid_dir.glob("*.json"))
    } if grid_dir.exists() else {}
    task_recs = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(task_dir.glob("*.json"))
    } if task_dir.exists() else {}

    all_keys = sorted(set(grid_recs) | set(task_recs))
    lines = [
        f"# HELIX Flagship 18-Task Matched Fine-Tuning (`{KERNEL}`)",
        "",
        "| Task | Sel LR | Seed0 Val MCC | Seed0 Test MCC | 3-Seed Test MCC (Mean +- SD) | 3-Seed Dedup MCC | 1e-3 Div? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    s0_mccs, mean3_mccs = [], []
    rows_out = []
    for k in all_keys:
        r = task_recs.get(k) or grid_recs[k]
        rows_out.append(r)
        s0_t = float((r.get("seed0_test") or {}).get("mcc", float("nan")))
        s0_v = float(r.get("seed0_best_val_mcc", float("nan")))
        m3 = r.get("mean_test_mcc")
        sd3 = r.get("sd_test_mcc", 0.0)
        d3 = r.get("mean_test_dedup_mcc")
        if s0_t == s0_t:
            s0_mccs.append(s0_t)
        if isinstance(m3, (int, float)):
            mean3_mccs.append(float(m3))
        m3_str = f"{m3:.4f} +- {sd3:.4f}" if isinstance(m3, (int, float)) else "pending"
        d3_str = f"{d3:.4f}" if isinstance(d3, (int, float)) else "pending"
        lines.append(
            f"| `{r['task_spec'].rstrip('-')}` | {r['selected_lr']:g} | {s0_v:.4f} | {s0_t:.4f} "
            f"| {m3_str} | {d3_str} | {'YES' if r.get('lr_1e3_diverged') else 'no'} |"
        )
    lines.append("")
    summary = {
        "kernel": KERNEL,
        "n_lr_grid_completed": len(grid_recs),
        "n_3seed_completed": len(task_recs),
        "mean_seed0_test_mcc": round(sum(s0_mccs) / len(s0_mccs), 4) if s0_mccs else None,
        "mean_3seed_test_mcc": round(sum(mean3_mccs) / len(mean3_mccs), 4) if mean3_mccs else None,
        "any_fp16_divergence": any(r.get("any_diverged") for r in rows_out),
        "tasks": rows_out,
    }
    _write_json(out_root / "summary.json", summary)
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = base_parser("HELIX Phase 4 flagship 18-task matched fine-tuning (3-LR val selection + 3 seeds)")
    ap.add_argument("--phase", choices=["lr_grid", "seed_one", "multi_seed"], default=None, help="internal worker phase")
    ap.add_argument("--seed", type=int, default=None, help="seed for --phase seed_one")
    ap.add_argument("--task-idx", type=int, default=None, help="internal task index")
    ap.add_argument("--tasks-file", default=None, help="internal tasks JSON path")
    ap.add_argument("--eval-dir", default=None, help="internal eval dir")
    args = ap.parse_args()

    if args.phase is not None and args.task_idx is not None:
        sfx = f"_s{args.seed}" if args.seed is not None else ""
        init_env(args, f"{KERNEL_SLUG}_{args.phase}_{args.task_idx}{sfx}")
        code = find_code()
        sys.path.insert(0, str(code / "src"))
        tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
        eval_dir = Path(args.eval_dir) if args.eval_dir else find_eval_dir()
        if eval_dir is None:
            raise FileNotFoundError("Eval directory not found in worker")
        if LOCAL:
            CONFIG.update({"max_steps": 6, "eval_every": 3, "patience": 2})
        run_phase_worker(
            args.phase, tasks[args.task_idx], eval_dir, WORK / "final_ft", WORK, seed_one=args.seed
        )
        return

    init_env(args, KERNEL_SLUG)
    code = find_code()
    stage(
        "install_helix",
        lambda: install_package(code, extras="" if LOCAL else "[baselines]"),
        done_check=lambda: (TMP / "helix-code" / "src" / "helix").exists(),
    )
    global CODE_DIR
    if CODE_DIR is None:
        CODE_DIR = TMP / "helix-code"
        sys.path.insert(0, str(CODE_DIR / "src"))

    if not LOCAL:
        stage("install_mamba", lambda: REPORT.update(
            mamba=install_mamba(allow_build=True, build_budget_s=2400, keep_wheels=WORK / "wheels")
        ))
        if not (REPORT.get("mamba") or {}).get("ok"):
            raise RuntimeError("mamba-ssm fused selective scan unavailable on GPU; refusing fallback")

    out_root = WORK / "final_ft"
    out_root.mkdir(parents=True, exist_ok=True)

    if LOCAL:
        CONFIG.update({"max_steps": 6, "eval_every": 3, "patience": 2})
        tasks, eval_dir = _make_local_test_sandbox()
        for entry in tasks:
            run_phase_worker("lr_grid", entry, eval_dir, out_root, WORK)
        for entry in tasks:
            for s_val in entry.get("extra_seeds", CONFIG.get("extra_seeds", [1, 2])):
                run_phase_worker("seed_one", entry, eval_dir, out_root, WORK, seed_one=int(s_val))
            run_phase_worker("multi_seed", entry, eval_dir, out_root, WORK)
    else:
        import torch

        tasks = list(TASKS_SPEC)
        eval_dir = find_eval_dir()
        if eval_dir is None:
            raise FileNotFoundError("Could not locate processed evaluation JSONLs under /kaggle/input")

        restored_n = restore_prior_outputs(tasks, out_root, WORK)
        REPORT["restored_prior_files"] = restored_n

        tasks_file = TMP / "final_ft_tasks.json"
        tasks_file.write_text(json.dumps(tasks, indent=2), encoding="utf-8")

        n_gpus = max(1, min(2, torch.cuda.device_count()))
        # Priority queue:
        #   1. All tasks finish Phase 1 (seed=0 3-LR grid)
        #   2. Individual `seed_one` items run across both GPUs in parallel (`seed=1` on GPU 0, `seed=2` on GPU 1)
        #   3. `multi_seed` aggregates all 3 seeds (`skip_existing=True`) into `final_ft/tasks/<task>.json`.
        queue: list[tuple[str, int, int | None, dict]] = (
            [("lr_grid", idx, None, t) for idx, t in enumerate(tasks)]
            + [
                ("seed_one", idx, int(s), t)
                for idx, t in enumerate(tasks)
                for s in t.get("extra_seeds", CONFIG.get("extra_seeds", [1, 2]))
            ]
            + [("multi_seed", idx, None, t) for idx, t in enumerate(tasks)]
        )
        active: list[tuple[int, str, int, int | None, dict, subprocess.Popen]] = []
        failed: list[str] = []
        deferred: list[str] = []
        grid_running: set[int] = set()
        grid_failed: set[int] = set()
        seed_failed: set[int] = set()
        deadline = T0 + float(CONFIG.get("stop_after_s", 11.25 * 3600))

        while queue or active:
            if time.time() > deadline - 300 and queue:
                deferred.extend(
                    f"{ph}:{_task_slug(t['task'])}" + (f":s{sv}" if sv is not None else "")
                    for ph, _, sv, t in queue
                )
                log(f"Approaching stop_after_s deadline; deferring {len(queue)} items: {deferred}")
                queue.clear()

            busy = {g for g, _, _, _, _, _ in active}
            free_gpus = [g for g in range(n_gpus) if g not in busy]
            for gpu in free_gpus:
                picked_pos = None
                for pos, (ph, idx, sv, t) in enumerate(queue):
                    tslug = _task_slug(t["task"])
                    if ph == "lr_grid" and (out_root / "lr_grid" / f"{tslug}.json").exists():
                        picked_pos = pos
                        break
                    if ph == "seed_one":
                        if (out_root / "tasks" / f"{tslug}.json").exists() or idx in grid_failed:
                            picked_pos = pos
                            break
                        if idx in grid_running or not (out_root / "lr_grid" / f"{tslug}.json").exists():
                            continue
                    if ph == "multi_seed":
                        if (out_root / "tasks" / f"{tslug}.json").exists() or idx in grid_failed or idx in seed_failed:
                            picked_pos = pos
                            break
                        seeds_pending = any(
                            qph == "seed_one" and qidx == idx for qph, qidx, _, _ in queue
                        ) or any(
                            aph == "seed_one" and aidx == idx for _, aph, aidx, _, _, _ in active
                        )
                        if idx in grid_running or seeds_pending or not (out_root / "lr_grid" / f"{tslug}.json").exists():
                            continue
                    picked_pos = pos
                    break
                if picked_pos is None:
                    break
                ph, idx, sv, t = queue.pop(picked_pos)
                tslug = _task_slug(t["task"])
                item_lbl = f"{ph}:{tslug}" + (f":s{sv}" if sv is not None else "")
                if ph == "lr_grid" and (out_root / "lr_grid" / f"{tslug}.json").exists():
                    log(f"[{tslug}] lr_grid already complete, skipping")
                    continue
                if ph in ("seed_one", "multi_seed") and (out_root / "tasks" / f"{tslug}.json").exists():
                    log(f"[{item_lbl}] task already complete, skipping")
                    continue
                if ph in ("seed_one", "multi_seed") and idx in grid_failed:
                    log(f"[{item_lbl}] skipping because lr_grid failed")
                    failed.append(f"{item_lbl}(lr_grid_failed)")
                    continue
                if ph == "multi_seed" and idx in seed_failed:
                    log(f"[{item_lbl}] skipping because a seed_one worker failed")
                    failed.append(f"{item_lbl}(seed_one_failed)")
                    continue

                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env["HELIX_CODE"] = str(CODE_DIR)
                env["HELIX_BASELINE_CACHE"] = str(TMP / "helix_baselines")
                env["HF_HOME"] = str(TMP / f"hf_home_g{gpu}")
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--phase", ph,
                    "--task-idx", str(idx),
                    "--tasks-file", str(tasks_file),
                    "--eval-dir", str(eval_dir),
                ]
                if sv is not None:
                    cmd.extend(["--seed", str(sv)])
                log(f"Launching {item_lbl} on GPU {gpu}")
                if ph == "lr_grid":
                    grid_running.add(idx)
                active.append((gpu, ph, idx, sv, t, subprocess.Popen(cmd, env=env)))

            time.sleep(3)
            still = []
            for gpu, ph, idx, sv, t, proc in active:
                rc = proc.poll()
                if rc is None:
                    still.append((gpu, ph, idx, sv, t, proc))
                    continue
                tslug = _task_slug(t["task"])
                item_lbl = f"{ph}:{tslug}" + (f":s{sv}" if sv is not None else "")
                if ph == "lr_grid":
                    grid_running.discard(idx)
                if rc != 0:
                    log(f"FAILED {item_lbl} (rc={rc})")
                    failed.append(f"{item_lbl}(rc={rc})")
                    if ph == "lr_grid":
                        grid_failed.add(idx)
                    elif ph == "seed_one":
                        seed_failed.add(idx)
                else:
                    log(f"OK {item_lbl}")
                summarize_final_ft(out_root)
                save_report()
            active = still

        if failed:
            REPORT["failed_items"] = failed
        if deferred:
            REPORT["deferred_items"] = deferred

    summary = summarize_final_ft(out_root)
    REPORT["summary"] = summary
    if REPORT.get("failed_items"):
        log(f"WARNING: failed items: {REPORT['failed_items']}")
        if LOCAL:
            raise RuntimeError(f"final-ft failed items: {REPORT['failed_items']}")


if __name__ == "__main__":
    run_main(main)
