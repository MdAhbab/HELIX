#!/usr/bin/env python3
"""HELIX Extended Evaluation Suite Runner (T4x2).

Executes two matched evaluation experiments across isolated per-job GPU subprocesses:
  1. `reg_lrgrid`: Matched validation-selected learning-rate search
     (reporting both exact 2-rate {1e-4, 3e-4} parity with HELIX and 3-rate
     model-appropriate grids) across seeds 0, 1, 2 on all 4 continuous regression tasks
     (BEACON APA, BEACON MRL, DeepSTARR Dev, DeepSTARR HK) for external baselines
     (dnabert2, ntv2_50m, caduceus_ps, cnn, ldarnet_2m, hyenadna_small) and helix_final.
  2. `rc_pred`: Post-fine-tuning reverse-complement prediction consistency
     (y_hat(x) vs y_hat(RC(x))) and test-time strand-averaged accuracy
     0.5 * (y_hat(x) + y_hat(RC(x))) across helix_final (3 seeds), dnabert2, ntv2_50m,
     caduceus_ps (algebraic RCPS positive control), and cnn on DNA regression and
     DNA classification benchmarks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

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
KERNEL_SLUG = "helix-eval-suite"
JOBS_SPEC: list[dict] = []
CONFIG: dict = {
    "seed": 0,
    "cls_max_steps": 3000,
    "cls_eval_every": 250,
    "cls_patience": 5,
    "reg_max_steps": 1200,
    "reg_eval_every": 200,
    "reg_patience": 4,
    "max_reg_train": 16000,
    "max_reg_val": 4000,
    "max_reg_test": 4000,
    "stop_after_s": 11 * 3600,
}
# ==== SPEC END ====

REGRESSION_TASKS = {
    "beacon_mrl": {
        "hf_id": "jiahaozhang2003/beacon-mean-ribosome-loading",
        "revision": "4bfd8966d00a166c5126eb6c859dce4c6f6389cb",
        "modality": "RNA",
        "seq_col": "seq",
        "target_col": "label",
    },
    "beacon_apa": {
        "hf_id": "jiahaozhang2003/beacon-isoform",
        "revision": "24fb86b7fb92606e9a9a019e59062d6d01bfcc0b",
        "modality": "RNA",
        "seq_col": "seq",
        "target_col": "proximal_isoform_proportion",
    },
    "deepstarr_dev": {
        "hf_id": "GenerTeam/DeepSTARR-enhancer-activity",
        "revision": "8cddef6def36ff4644a8dfe4a5137c2c7c29725e",
        "modality": "DNA",
        "seq_col": "sequence",
        "target_col": "Dev_log2_enrichment",
    },
    "deepstarr_hk": {
        "hf_id": "GenerTeam/DeepSTARR-enhancer-activity",
        "revision": "8cddef6def36ff4644a8dfe4a5137c2c7c29725e",
        "modality": "DNA",
        "seq_col": "sequence",
        "target_col": "Hk_log2_enrichment",
    },
}

_DNA_RC_TABLE = str.maketrans(
    "ACGTRYMKWSBDHVNacgtrymkwsbdhvnUu",
    "TGCAYRKMSWVHDBNtgcayrkmswvhdbnAA",
)


def rc_dna_string(seq: str) -> str:
    """Exact reverse complement of a DNA nucleotide string."""
    return seq.translate(_DNA_RC_TABLE)[::-1]


def find_eval_dir() -> Path | None:
    for d in find_dirs("processed"):
        cand = d / "processed"
        if any(cand.glob("*.jsonl")):
            return cand
    for d in find_dirs("beacon__noncoding_rna_family.jsonl"):
        return d
    return None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _subsample_arrays(seqs, ys, cap: int, seed: int):
    import numpy as np

    if cap <= 0 or len(seqs) <= cap:
        return list(seqs), np.asarray(ys)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seqs), size=cap, replace=False)
    idx.sort()
    return [seqs[int(i)] for i in idx], np.asarray(ys)[idx]


def precache_regression_tasks(jobs: list[dict], cache_dir: Path, cfg: dict) -> None:
    """Download and subsample HF regression splits once in the parent process."""
    import numpy as np
    from datasets import load_dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = sorted({
        j["task"]
        for j in jobs
        if j.get("task") in REGRESSION_TASKS
        and (j["kind"] == "reg_lrgrid" or (j["kind"] == "rc_pred" and j.get("task_type") == "regression"))
    })
    if not needed:
        return
    seed = int(cfg.get("seed", 0))
    for task_key in needed:
        out = cache_dir / f"{task_key}.json"
        if out.exists():
            continue
        spec = REGRESSION_TASKS[task_key]
        log(f"Pre-caching regression task {task_key} ({spec['hf_id']}@{spec['revision'][:8]})")
        ds = load_dataset(spec["hf_id"], revision=spec["revision"])
        seq_col, tgt_col = spec["seq_col"], spec["target_col"]

        def _extract(split_name: str, cap: int, offset: int):
            split = ds[split_name]
            seqs = [str(s) for s in split[seq_col]]
            vals = np.asarray(split[tgt_col], dtype=np.float32)
            valid = np.isfinite(vals) & np.asarray([len(s.strip()) > 0 for s in seqs], dtype=bool)
            seqs = [s for s, ok in zip(seqs, valid, strict=True) if ok]
            vals = vals[valid]
            return _subsample_arrays(seqs, vals, cap, seed + offset)

        tr_s, tr_y = _extract("train", int(cfg.get("max_reg_train", 16000)), 11)
        va_s, va_y = _extract("validation", int(cfg.get("max_reg_val", 4000)), 22)
        te_s, te_y = _extract("test", int(cfg.get("max_reg_test", 4000)), 33)
        _write_json(out, {
            "task": task_key,
            "modality": spec["modality"],
            "hf_id": spec["hf_id"],
            "revision": spec["revision"],
            "train_seqs": tr_s,
            "train_y": tr_y.tolist(),
            "val_seqs": va_s,
            "val_y": va_y.tolist(),
            "test_seqs": te_s,
            "test_y": te_y.tolist(),
        })


def prewarm_external_models(jobs: list[dict]) -> None:
    """Download external model weights and remote-code modules once sequentially in parent."""
    import gc

    from helix.baselines import hf
    from helix.baselines.registry import MODELS

    keys = sorted({
        j["model_key"]
        for j in jobs
        if j.get("model_key") in MODELS and MODELS[j["model_key"]].kind in ("hf", "ldarnet")
    })
    for key in keys:
        spec = MODELS[key]
        log(f"Pre-warming external model cache: {key} ({spec.hf_id})")
        try:
            if spec.kind == "ldarnet":
                from helix.baselines.ldarnet import load_ldarnet

                loaded, _ = load_ldarnet(spec)
            else:
                loaded = hf.load_encoder(spec)
            del loaded
            gc.collect()
        except Exception as exc:
            log(f"Pre-warm warning for {key} (will retry in worker): {exc}")


def _build_reg_adapter(job: dict, modality: str, device):
    """Instantiate a fresh encoder + collator for regression fine-tuning."""
    import torch

    from helix.baselines import hf
    from helix.baselines.cnn import CnnCollator, build_cnn
    from helix.baselines.helix_ckpt import HelixCollator, HelixEncoder, find_checkpoint, sha256_file
    from helix.baselines.registry import MODELS
    from helix.build import build_model
    from helix.config.schema import HelixConfig
    from helix.eval.diagnostics import SequenceRegressor
    from helix.utils.env import has_mamba_ssm
    from helix.vocab import Modality, Strand

    mkey = job["model_key"]
    if mkey == "cnn":
        max_nt = int(job.get("max_nt", 4096))
        col = CnnCollator(max_nt)
        reg_model = build_cnn(1, dropout=float(job.get("dropout", 0.1))).to(device)
        return {
            "reg_model": reg_model,
            "collate": col,
            "eff_max_nt": max_nt,
            "amp": not LOCAL,
            "default_lr": 1e-3,
            "kind": "cnn",
            "family": "scratch",
            "helix_encoder": None,
            "meta": {"kind": "cnn", "max_nt": max_nt},
        }

    if mkey.startswith("helix") or job.get("checkpoint_run") or job.get("checkpoint_path"):
        ckpt_path = (
            Path(job["checkpoint_path"])
            if job.get("checkpoint_path")
            else find_checkpoint(
                job.get("checkpoint_run", "helix-final-v2c-jepa-seed0"),
                job.get("checkpoint_tag", "final"),
            )
        )
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hcfg = HelixConfig.from_dict(payload["config"])
        if hcfg.model.backbone.ssm_backend == "mamba" and not (
            torch.cuda.is_available() and has_mamba_ssm()
        ):
            hcfg.model.backbone.ssm_backend = "portable"
        raw_model = build_model(hcfg, initialize_motifs=False)
        raw_model.load_state_dict(payload["model"], strict=True)
        if job.get("ratio") is not None:
            raw_model.tokenizer.target_ratio_override = float(job["ratio"])
        if job.get("gradient_checkpointing"):
            raw_model.set_gradient_checkpointing(True)
        alphabet = "RNA" if modality.upper() == "RNA" else "DNA"
        req_nt = int(job.get("max_nt", 1022))
        eff_nt = req_nt if job.get("allow_length_extrapolation") else min(req_nt, hcfg.data.max_length - 2)
        enc = HelixEncoder(raw_model, Modality.from_str(modality), Strand.UNKNOWN)
        col = HelixCollator(eff_nt, alphabet, hcfg.data.pad_to_multiple)
        reg_model = SequenceRegressor(
            enc, int(hcfg.model.backbone.hidden_size),
            kind="helix", rcps=False, dropout=0.1, encoder_grad=True,
        ).to(device)
        return {
            "reg_model": reg_model,
            "collate": col,
            "eff_max_nt": eff_nt,
            "amp": not LOCAL,
            "default_lr": 1e-4,
            "kind": "helix",
            "family": "joint",
            "helix_encoder": enc,
            "meta": {
                "checkpoint": ckpt_path.name,
                "sha256": sha256_file(ckpt_path),
                "step": (payload.get("train_state") or {}).get("step"),
                "eff_max_nt": eff_nt,
                "ratio": job.get("ratio"),
            },
        }

    spec = MODELS[mkey]
    if spec.kind == "ldarnet":
        from helix.baselines.ldarnet import load_ldarnet

        loaded, col = load_ldarnet(spec)
    else:
        loaded = hf.load_encoder(spec)
        alphabet = "RNA" if spec.family == "rna" else "DNA"
        col = hf.HFCollator(loaded.tokenizer, spec, alphabet)
    loaded.encoder.to(device).eval()
    hidden = hf.probe_hidden_size(loaded, col, device)
    reg_model = SequenceRegressor(
        loaded.encoder, hidden,
        kind=loaded.kind, rcps=loaded.rcps, dropout=0.1, encoder_grad=True,
    ).to(device)
    return {
        "reg_model": reg_model,
        "collate": col,
        "eff_max_nt": int(spec.max_nt),
        "amp": bool(spec.amp and not LOCAL),
        "default_lr": float(spec.lr_full),
        "kind": loaded.kind,
        "family": spec.family,
        "helix_encoder": None,
        "meta": {"registry_key": mkey, "hf_id": spec.hf_id, "revision": spec.revision, "max_nt": spec.max_nt},
    }


def _fit_reg_with_oom_guard(job: dict, rdata: dict, lr: float, seed: int, device):
    """Fit one (model, task, lr, seed) regression trial with OOM step-down and NaN capture."""
    import gc
    import math

    import numpy as np
    import torch

    from helix.eval.diagnostics import fit_regression_model

    cur_bs = 4 if LOCAL else int(job.get("batch_size", 16))
    cur_ga = 1 if LOCAL else int(job.get("grad_accum", 2))
    max_steps = int(CONFIG["reg_max_steps"]) if LOCAL else int(job.get("max_steps", CONFIG["reg_max_steps"]))
    eval_every = int(CONFIG["reg_eval_every"]) if LOCAL else int(job.get("eval_every", CONFIG["reg_eval_every"]))
    patience = int(CONFIG["reg_patience"]) if LOCAL else int(job.get("patience", CONFIG["reg_patience"]))

    while True:
        ad = None
        try:
            ad = _build_reg_adapter(job, rdata["modality"], device)
            head_lr = lr if ad["kind"] == "cnn" else max(1e-3, lr)
            ft = fit_regression_model(
                ad["reg_model"], ad["collate"],
                rdata["train_seqs"], np.asarray(rdata["train_y"], dtype=np.float32),
                rdata["val_seqs"], np.asarray(rdata["val_y"], dtype=np.float32),
                rdata["test_seqs"], np.asarray(rdata["test_y"], dtype=np.float32),
                device,
                max_steps=max_steps,
                batch_size=cur_bs,
                grad_accum=cur_ga,
                lr=lr,
                head_lr=head_lr,
                eval_every=eval_every,
                patience=patience,
                amp=ad["amp"],
                seed=seed,
            )
            val_sp = float((ft.get("val") or {}).get("spearman", float("-inf")))
            if not math.isfinite(val_sp):
                val_sp = float("-inf")
            return ad, ft, {
                "lr": lr,
                "head_lr": head_lr,
                "batch_size": cur_bs,
                "grad_accum": cur_ga,
                "best_val_spearman": val_sp,
                "best_step": ft.get("best_step"),
                "steps_run": ft.get("steps_run"),
                "val": ft.get("val", {}),
                "test": ft.get("test", {}),
                "diverged": not math.isfinite(val_sp),
            }
        except BaseException as exc:
            if ad is not None:
                del ad
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            is_oom = exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()
            if is_oom and cur_bs >= 2 and not LOCAL:
                cur_bs, cur_ga = cur_bs // 2, cur_ga * 2
                log(f"[{job['job_id']}] CUDA OOM at lr={lr:g}; stepping down to batch={cur_bs}x{cur_ga}")
                continue
            msg = str(exc)
            if isinstance(exc, (RuntimeError, ValueError)) and (
                "NaN" in msg or "infinity" in msg or "non-finite" in msg.lower() or "diverged" in msg.lower()
            ):
                log(f"[{job['job_id']}] lr={lr:g} diverged: {msg[:240]}")
                return None, None, {
                    "lr": lr,
                    "batch_size": cur_bs,
                    "grad_accum": cur_ga,
                    "best_val_spearman": float("-inf"),
                    "best_step": 0,
                    "steps_run": 0,
                    "val": {},
                    "test": {},
                    "diverged": True,
                    "error": msg[:400],
                }
            raise


def _pick_best_reg_trial(trials: list[dict], allowed_lrs: list[float] | None = None) -> dict:
    import math

    pool = trials
    if allowed_lrs is not None:
        sub = [t for t in trials if any(abs(float(t["lr"]) - float(a)) < 1e-11 for a in allowed_lrs)]
        if sub:
            pool = sub
    best = None
    best_score = float("-inf")
    for t in pool:
        sp = float(t.get("best_val_spearman", float("-inf")))
        score = sp if math.isfinite(sp) else float("-inf")
        if best is None or score > best_score:
            best = t
            best_score = score
    assert best is not None
    return best


def _prob_rc_consistency(p_fwd, p_rc) -> dict[str, float]:
    """Compare forward vs reverse-complement class probability predictions (N, K)."""
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    pf = np.clip(np.asarray(p_fwd, dtype=np.float64), 1e-12, 1.0)
    pf /= pf.sum(axis=-1, keepdims=True)
    pr = np.clip(np.asarray(p_rc, dtype=np.float64), 1e-12, 1.0)
    pr /= pr.sum(axis=-1, keepdims=True)
    pm = 0.5 * (pf + pr)

    kl_f = np.sum(pf * np.log(pf / pm), axis=-1)
    kl_r = np.sum(pr * np.log(pr / pm), axis=-1)
    js_nats = 0.5 * (kl_f + kl_r)
    js_bits = js_nats / np.log(2.0)

    agree = float(np.mean(pf.argmax(axis=-1) == pr.argmax(axis=-1)))
    tv = float(0.5 * np.mean(np.sum(np.abs(pf - pr), axis=-1)))
    mae = float(np.mean(np.abs(pf - pr)))

    k = pf.shape[1]
    pearsons, spearmans = [], []
    cols = [1] if k == 2 else list(range(k))
    for c in cols:
        a, b = pf[:, c], pr[:, c]
        if a.size > 1 and np.std(a) > 1e-12 and np.std(b) > 1e-12:
            pearsons.append(float(pearsonr(a, b)[0]))
            spearmans.append(float(spearmanr(a, b).correlation))
    return {
        "n_test": int(pf.shape[0]),
        "n_classes": int(k),
        "label_agreement": agree,
        "label_flip_rate": float(1.0 - agree),
        "prob_mae": mae,
        "prob_total_variation": tv,
        "prob_js_nats": float(np.mean(js_nats)),
        "prob_js_bits": float(np.mean(js_bits)),
        "prob_pearson": float(np.mean(pearsons)) if pearsons else 0.0,
        "prob_spearman": float(np.mean(spearmans)) if spearmans else 0.0,
    }


def _flip_helix_strand(strand_id: int) -> int:
    from helix.vocab import Strand

    if strand_id == int(Strand.FORWARD):
        return int(Strand.REVERSE)
    if strand_id == int(Strand.REVERSE):
        return int(Strand.FORWARD)
    return strand_id


def run_single_job(job: dict, eval_dir: Path | None, reg_cache: Path, out_root: Path) -> None:
    """Execute one reg_lrgrid or rc_pred job in an isolated worker subprocess."""
    import gc
    import math

    import numpy as np
    import torch

    jid = job["job_id"]
    out_file = out_root / "jobs" / f"{jid}.json"
    if out_file.exists():
        log(f"[{jid}] already done, skipping")
        return

    seed = int(job.get("seed", CONFIG.get("seed", 0)))
    device_str = "cuda:0" if (torch.cuda.is_available() and not LOCAL) else "cpu"
    device = torch.device(device_str)
    t_start = time.time()

    # ------------------------------------------------------------------ 1. reg_lrgrid
    if job["kind"] == "reg_lrgrid":
        rdata = json.loads((reg_cache / f"{job['task']}.json").read_text(encoding="utf-8"))
        lrs = [float(x) for x in job["lrs"]]
        parity_lrs = [float(x) for x in job.get("parity_2rate_lrs", [1e-4, 3e-4])]
        trials = []
        meta_saved = {}
        default_lr = None
        for lr in lrs:
            log(f"[{jid}] reg_lrgrid model={job['model_key']} task={job['task']} seed={seed} lr={lr:g}")
            ad, _ft, trial = _fit_reg_with_oom_guard(job, rdata, lr, seed, device)
            if ad is not None:
                meta_saved = ad["meta"]
                default_lr = ad["default_lr"]
                del ad
            trials.append(trial)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        best_3rate = _pick_best_reg_trial(trials, None)
        best_2rate = _pick_best_reg_trial(trials, parity_lrs)
        single_rate = (
            _pick_best_reg_trial(trials, [default_lr])
            if default_lr is not None and any(abs(t["lr"] - default_lr) < 1e-11 for t in trials)
            else None
        )
        _write_json(out_file, {
            "job_id": jid,
            "kind": "reg_lrgrid",
            "model_key": job["model_key"],
            "task": job["task"],
            "modality": rdata["modality"],
            "hf_id": rdata.get("hf_id"),
            "revision": rdata.get("revision"),
            "seed": seed,
            "lrs": lrs,
            "parity_2rate_lrs": parity_lrs,
            "selected_3rate": {
                "lr": best_3rate["lr"],
                "best_val_spearman": best_3rate["best_val_spearman"],
                "val": best_3rate["val"],
                "test": best_3rate["test"],
            },
            "selected_2rate": {
                "lr": best_2rate["lr"],
                "best_val_spearman": best_2rate["best_val_spearman"],
                "val": best_2rate["val"],
                "test": best_2rate["test"],
            },
            "default_single_rate": (
                {
                    "lr": single_rate["lr"],
                    "best_val_spearman": single_rate["best_val_spearman"],
                    "val": single_rate["val"],
                    "test": single_rate["test"],
                }
                if single_rate is not None
                else None
            ),
            "model_meta": meta_saved,
            "trials": trials,
            "wall_seconds": round(time.time() - t_start, 1),
        })
        return

    # ------------------------------------------------------------------ 2. rc_pred
    if job["kind"] == "rc_pred":
        task_type = job.get("task_type", "classification")
        if task_type == "regression":
            from helix.baselines.data import prep_sequence
            from helix.eval.diagnostics import predict_regression
            from helix.eval.metrics import regression_metrics

            rdata = json.loads((reg_cache / f"{job['task']}.json").read_text(encoding="utf-8"))
            lrs = [float(x) for x in job["lrs"]]
            best_bundle = None
            trials = []
            for lr in lrs:
                log(f"[{jid}] rc_pred(reg) model={job['model_key']} task={job['task']} seed={seed} lr={lr:g}")
                ad, ft, trial = _fit_reg_with_oom_guard(job, rdata, lr, seed, device)
                trials.append(trial)
                if ad is not None and ft is not None:
                    score = trial["best_val_spearman"]
                    if best_bundle is None or score > best_bundle[2]["best_val_spearman"]:
                        if best_bundle is not None:
                            del best_bundle
                        best_bundle = (ad, ft, trial)
                    else:
                        del ad, ft
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if best_bundle is None:
                raise RuntimeError(f"[{jid}] all regression LRs diverged: {lrs}")
            ad, ft, best_trial = best_bundle
            mu = float(ft["train_target_mean"])
            sigma = float(ft["train_target_std"])
            eval_bs = 16 if LOCAL else 64
            eff_nt = int(ad["eff_max_nt"])
            fwd_seqs = [prep_sequence(s, "DNA", eff_nt) for s in rdata["test_seqs"]]
            rc_seqs = [rc_dna_string(s) for s in fwd_seqs]

            y_te = np.asarray(rdata["test_y"], dtype=np.float32)
            y_fwd = predict_regression(
                ad["reg_model"], ad["collate"], fwd_seqs, device, batch_size=eval_bs, amp=ad["amp"]
            ) * sigma + mu
            if ad["helix_encoder"] is not None:
                orig_strand = ad["helix_encoder"].strand
                ad["helix_encoder"].strand = _flip_helix_strand(orig_strand)
                try:
                    y_rc = predict_regression(
                        ad["reg_model"], ad["collate"], rc_seqs, device, batch_size=eval_bs, amp=ad["amp"]
                    ) * sigma + mu
                finally:
                    ad["helix_encoder"].strand = orig_strand
            else:
                y_rc = predict_regression(
                    ad["reg_model"], ad["collate"], rc_seqs, device, batch_size=eval_bs, amp=ad["amp"]
                ) * sigma + mu
            y_avg = 0.5 * (y_fwd + y_rc)

            m_fwd = regression_metrics(y_te, y_fwd)
            m_rc = regression_metrics(y_te, y_rc)
            m_avg = regression_metrics(y_te, y_avg)
            pair_m = regression_metrics(y_fwd, y_rc)
            mae_diff = float(np.mean(np.abs(y_fwd - y_rc)))
            rmse_diff = float(np.sqrt(np.mean((y_fwd - y_rc) ** 2)))
            target_sd = float(max(np.std(y_te), 1e-8))
            meta_saved = ad["meta"]
            del ad, ft, best_bundle
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _write_json(out_file, {
                "job_id": jid,
                "kind": "rc_pred",
                "task_type": "regression",
                "model_key": job["model_key"],
                "task": job["task"],
                "seed": seed,
                "selected_lr": best_trial["lr"],
                "best_val_spearman": best_trial["best_val_spearman"],
                "test_fwd": m_fwd,
                "test_rc": m_rc,
                "test_rc_avg": m_avg,
                "rc_consistency": {
                    "n_test": int(len(y_te)),
                    "pred_pearson": pair_m["pearson"],
                    "pred_spearman": pair_m["spearman"],
                    "pred_r2_mutual": pair_m["r2"],
                    "pred_mae": mae_diff,
                    "pred_rmse": rmse_diff,
                    "pred_mae_over_target_sd": float(mae_diff / target_sd),
                    "delta_r2_rc_avg_vs_fwd": float(m_avg["r2"] - m_fwd["r2"]),
                    "delta_spearman_rc_avg_vs_fwd": float(m_avg["spearman"] - m_fwd["spearman"]),
                },
                "model_meta": meta_saved,
                "trials": trials,
                "wall_seconds": round(time.time() - t_start, 1),
            })
            return

        if task_type == "classification":
            from dataclasses import replace

            from helix.baselines.data import load_task, prep_sequence
            from helix.baselines.registry import MODELS, ModelSpec
            from helix.baselines.runner import Overrides, _prediction_rows, fit_one_seed
            from helix.baselines.train import predict_proba
            from helix.eval.dedup import apply_test_protocol
            from helix.eval.metrics import classification_metrics

            if eval_dir is None:
                raise FileNotFoundError("Classification eval_dir not found")
            data_path = eval_dir / f"{job['task']}.jsonl"
            if not data_path.exists():
                raise FileNotFoundError(f"Task file missing: {data_path}")
            task = load_task(data_path, split_seed=0)
            mkey = job["model_key"]

            if mkey.startswith("helix") or job.get("checkpoint_run") or job.get("checkpoint_path"):
                max_nt = int(job.get("max_nt", 1022))
                batch_size = int(job.get("batch_size", 4 if (LOCAL or max_nt > 1024) else 16))
                grad_accum = int(job.get("grad_accum", 1 if LOCAL else (8 if max_nt > 1024 else 2)))
                extra = {
                    "checkpoint_run": job.get("checkpoint_run", "helix-final-v2c-jepa-seed0"),
                    "checkpoint_tag": job.get("checkpoint_tag", "final"),
                    "target_ratio_override": job.get("ratio"),
                    "gradient_checkpointing": bool(job.get("gradient_checkpointing", max_nt > 1024)),
                    "allow_length_extrapolation": bool(job.get("allow_length_extrapolation", max_nt > 1022)),
                }
                if job.get("checkpoint_path"):
                    extra["checkpoint_path"] = job["checkpoint_path"]
                spec = ModelSpec(
                    key=f"{mkey}_nt{max_nt}",
                    kind="helix",
                    family="joint",
                    loader="helix",
                    stack="torch",
                    max_tokens=max_nt + 2,
                    max_nt=max_nt,
                    lr_full=1e-4,
                    batch_size=batch_size,
                    grad_accum=grad_accum,
                    amp=not LOCAL,
                    needs_mamba=not LOCAL,
                    pip_requires=("mamba_ssm",) if not LOCAL else (),
                    extra=extra,
                )
            else:
                base_spec = MODELS[mkey]
                max_nt = int(job.get("max_nt") or base_spec.max_nt)
                batch_size = int(job.get("batch_size", 4 if LOCAL else base_spec.batch_size))
                grad_accum = int(job.get("grad_accum", 1 if LOCAL else base_spec.grad_accum))
                spec = replace(base_spec, max_nt=max_nt, batch_size=batch_size, grad_accum=grad_accum)

            cls_steps = int(CONFIG["cls_max_steps"]) if LOCAL else int(job.get("max_steps", CONFIG["cls_max_steps"]))
            cls_eval = int(CONFIG["cls_eval_every"]) if LOCAL else int(job.get("eval_every", CONFIG["cls_eval_every"]))
            cls_pat = int(CONFIG["cls_patience"]) if LOCAL else int(job.get("patience", CONFIG["cls_patience"]))

            lrs = [None] if spec.kind == "cnn" else [float(x) for x in (job.get("lrs") or [spec.lr_full])]
            trials = []
            best_bundle = None

            for lr in lrs:
                cur_bs, cur_ga = spec.batch_size, spec.grad_accum
                while True:
                    over = Overrides(
                        lr=lr,
                        max_nt=spec.max_nt,
                        batch_size=cur_bs,
                        grad_accum=cur_ga,
                        max_steps=cls_steps,
                        eval_every=cls_eval,
                        patience=cls_pat,
                        amp=False if LOCAL else spec.amp,
                    )
                    built = None
                    try:
                        log(f"[{jid}] rc_pred(cls) model={mkey} task={job['task']} seed={seed} lr={lr}")
                        built, result, cfg, selection = fit_one_seed(
                            spec, task, "full", seed, device, over,
                            log=lambda m, j=jid: log(f"[{j}] {m}"),
                        )
                        val_mcc = float(selection.get("best_val_mcc", float("-inf")))
                        score = val_mcc if math.isfinite(val_mcc) else float("-inf")
                        trial_info = {
                            "lr": cfg.lr,
                            "best_val_mcc": val_mcc,
                            "best_step": selection.get("best_step"),
                            "stopped_early": selection.get("stopped_early"),
                            "diverged_at_step": selection.get("diverged_at_step"),
                            "selection": selection,
                        }
                        trials.append(trial_info)
                        if best_bundle is None or score > best_bundle[3]:
                            if best_bundle is not None:
                                del best_bundle
                            best_bundle = (built, cfg, trial_info, score)
                        else:
                            del built
                        break
                    except BaseException as exc:
                        if built is not None:
                            del built
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        is_oom = exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()
                        if is_oom and cur_bs >= 2 and not LOCAL:
                            cur_bs, cur_ga = cur_bs // 2, cur_ga * 2
                            log(f"[{jid}] CUDA OOM at lr={lr}; stepping down to batch={cur_bs}x{cur_ga}")
                            continue
                        msg = str(exc)
                        if isinstance(exc, (RuntimeError, ValueError)) and (
                            "diverged before any validation check" in msg
                            or "Input contains NaN" in msg
                            or "Input contains infinity" in msg
                        ):
                            log(f"[{jid}] lr={lr} diverged: {msg[:240]}")
                            trials.append({
                                "lr": lr,
                                "best_val_mcc": float("-inf"),
                                "diverged_at_step": 1,
                                "error": msg[:400],
                            })
                            break
                        raise
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if best_bundle is None:
                raise RuntimeError(f"[{jid}] all classification LRs diverged: {lrs}")
            built, cfg, best_trial, _ = best_bundle
            helix_enc = getattr(built.model, "encoder", None) if spec.kind == "helix" else None
            eff_nt = int(
                (getattr(helix_enc, "checkpoint_info", None) or {}).get("effective_max_nt")
                or spec.max_nt
            )
            fwd_seqs = [prep_sequence(s, "DNA", eff_nt) for s in task.sequences("test")]
            rc_seqs = [rc_dna_string(s) for s in fwd_seqs]

            p_fwd = predict_proba(
                built.model, built.collate, fwd_seqs, device,
                batch_size=cfg.eval_batch_size, amp=cfg.amp, length=built.length,
            ).astype(np.float64)
            p_fwd /= p_fwd.sum(axis=-1, keepdims=True)

            if helix_enc is not None and hasattr(helix_enc, "strand"):
                orig_strand = helix_enc.strand
                helix_enc.strand = _flip_helix_strand(orig_strand)
                try:
                    p_rc = predict_proba(
                        built.model, built.collate, rc_seqs, device,
                        batch_size=cfg.eval_batch_size, amp=cfg.amp, length=built.length,
                    ).astype(np.float64)
                finally:
                    helix_enc.strand = orig_strand
            else:
                p_rc = predict_proba(
                    built.model, built.collate, rc_seqs, device,
                    batch_size=cfg.eval_batch_size, amp=cfg.amp, length=built.length,
                ).astype(np.float64)
            p_rc /= p_rc.sum(axis=-1, keepdims=True)
            p_avg = 0.5 * (p_fwd + p_rc)
            p_avg /= p_avg.sum(axis=-1, keepdims=True)

            def _score_both_splits(probs: np.ndarray) -> tuple[dict, dict]:
                m_test = classification_metrics(task.y_test, probs.argmax(axis=-1), probs)
                rows = _prediction_rows(task, probs)
                variants = apply_test_protocol(
                    "both", "test", task.official_train, task.test, m_test, rows,
                    task=task.name, log=lambda *_a: None,
                )
                by_sp = {v.split: v.metrics for v in variants}
                return by_sp.get("test", m_test), by_sp.get("test_dedup", {})

            test_fwd, dedup_fwd = _score_both_splits(p_fwd)
            test_rc, dedup_rc = _score_both_splits(p_rc)
            test_avg, dedup_avg = _score_both_splits(p_avg)
            rc_cons = _prob_rc_consistency(p_fwd, p_rc)
            rc_cons["delta_mcc_rc_avg_vs_fwd"] = float(test_avg.get("mcc", 0.0) - test_fwd.get("mcc", 0.0))
            rc_cons["delta_dedup_mcc_rc_avg_vs_fwd"] = (
                float(dedup_avg["mcc"] - dedup_fwd["mcc"])
                if ("mcc" in dedup_avg and "mcc" in dedup_fwd)
                else None
            )
            ckpt_info = dict(getattr(helix_enc, "checkpoint_info", None) or {})
            del built, best_bundle
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _write_json(out_file, {
                "job_id": jid,
                "kind": "rc_pred",
                "task_type": "classification",
                "model_key": mkey,
                "task": job["task"],
                "strand_orientation": job.get("strand_orientation", "unknown"),
                "max_nt": eff_nt,
                "seed": seed,
                "selected_lr": best_trial["lr"],
                "best_val_mcc": best_trial["best_val_mcc"],
                "test_fwd": test_fwd,
                "test_rc": test_rc,
                "test_rc_avg": test_avg,
                "test_dedup_fwd": dedup_fwd,
                "test_dedup_rc": dedup_rc,
                "test_dedup_rc_avg": dedup_avg,
                "rc_consistency": rc_cons,
                "helix_checkpoint": ckpt_info,
                "trials": trials,
                "wall_seconds": round(time.time() - t_start, 1),
            })
            return

        raise ValueError(f"Unknown rc_pred task_type: {task_type!r}")

    raise ValueError(f"Unknown job kind: {job['kind']!r}")


def _make_local_test_sandbox() -> tuple[list[dict], Path, Path]:
    """Build synthetic DNA classification + DNA/RNA regression + tiny HELIX checkpoint for CPU smoke test."""
    import numpy as np
    import torch

    from helix.build import build_model
    from helix.config.loader import load_config

    sb = TMP / "eval_suite_synth"
    eval_dir = sb / "eval"
    reg_cache = sb / "reg_cache"
    eval_dir.mkdir(parents=True, exist_ok=True)
    reg_cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # Synthetic odd-length long DNA enhancer classification task (exercises crop + RC alignment)
    rows = []
    for i in range(48):
        lbl = i % 2
        motif = "ACGTACGTACGT" if lbl else "GGGGCCCCGGGG"
        body = "".join(rng.choice(list("ACGT"), size=81))  # odd length 81 > max_nt 62
        seq = body[:34] + motif + body[46:]
        split = "train" if i < 32 else ("validation" if i < 40 else "test")
        rows.append(json.dumps({
            "sequence": seq, "modality": "DNA", "function_label": str(lbl),
            "record_id": f"c_{i}", "meta": {"source_split": split},
        }))
    (eval_dir / "synth__dna_enhancer.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Synthetic DNA continuous regression task
    def _mk_reg(n):
        seqs, ys = [], []
        for _ in range(n):
            s = "".join(rng.choice(list("ACGT"), size=55))
            gc = (s.count("G") + s.count("C")) / len(s)
            ys.append(float(3.0 * gc + rng.normal(0, 0.05)))
            seqs.append(s)
        return seqs, ys

    tr_s, tr_y = _mk_reg(32)
    va_s, va_y = _mk_reg(12)
    te_s, te_y = _mk_reg(12)
    _write_json(reg_cache / "synth_deepstarr.json", {
        "task": "synth_deepstarr", "modality": "DNA", "hf_id": "synthetic", "revision": "local",
        "train_seqs": tr_s, "train_y": tr_y,
        "val_seqs": va_s, "val_y": va_y,
        "test_seqs": te_s, "test_y": te_y,
    })

    cfg = load_config(CODE_DIR / "configs" / "tiny.yaml", overrides={
        "data": {"max_length": 64},
        "model": {
            "tokenizer": {"rc_symmetric_dna_only": True, "target_compression": 4.0},
            "backbone": {"ssm_backend": "portable", "norm_type": "rmsnorm", "qk_norm": True, "layer_scale_init": 0.1},
            "heads": {"latent_predictor": True},
        },
        "loss": {"per_modality_ratio_loss": True, "lambda_jepa": 0.1},
    })
    model = build_model(cfg, initialize_motifs=False)
    ckpt_p = sb / "helix_tiny__final.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "train_state": {"step": 10}}, ckpt_p)

    jobs = [
        {
            "job_id": "reg_lrgrid__cnn__synth_deepstarr__s0",
            "kind": "reg_lrgrid",
            "model_key": "cnn",
            "task": "synth_deepstarr",
            "seed": 0,
            "lrs": [1e-4, 3e-4, 1e-3],
            "parity_2rate_lrs": [1e-4, 3e-4],
        },
        {
            "job_id": "reg_lrgrid__helix_final__synth_deepstarr__s0",
            "kind": "reg_lrgrid",
            "model_key": "helix_final",
            "checkpoint_path": str(ckpt_p),
            "task": "synth_deepstarr",
            "max_nt": 62,
            "seed": 0,
            "lrs": [1e-4, 3e-4],
            "parity_2rate_lrs": [1e-4, 3e-4],
        },
        {
            "job_id": "rc_pred_reg__helix_final__synth_deepstarr__s0",
            "kind": "rc_pred",
            "task_type": "regression",
            "model_key": "helix_final",
            "checkpoint_path": str(ckpt_p),
            "task": "synth_deepstarr",
            "max_nt": 62,
            "seed": 0,
            "lrs": [1e-4, 3e-4],
        },
        {
            "job_id": "rc_pred_cls__helix_final__synth__dna_enhancer__s0",
            "kind": "rc_pred",
            "task_type": "classification",
            "model_key": "helix_final",
            "checkpoint_path": str(ckpt_p),
            "task": "synth__dna_enhancer",
            "strand_orientation": "symmetric",
            "max_nt": 62,
            "seed": 0,
            "lrs": [1e-4, 3e-4],
        },
        {
            "job_id": "rc_pred_cls__cnn__synth__dna_enhancer__s0",
            "kind": "rc_pred",
            "task_type": "classification",
            "model_key": "cnn",
            "task": "synth__dna_enhancer",
            "strand_orientation": "symmetric",
            "max_nt": 62,
            "seed": 0,
        },
    ]
    return jobs, eval_dir, reg_cache


def summarize_eval_suite(out_root: Path) -> None:
    import numpy as np

    jobs_dir = out_root / "jobs"
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(jobs_dir.glob("*.json"))
    ] if jobs_dir.exists() else []
    reg_grid = [r for r in records if r.get("kind") == "reg_lrgrid"]
    rc_recs = [r for r in records if r.get("kind") == "rc_pred"]

    lines = [f"# HELIX Extended Evaluation Suite (`{KERNEL}`)", ""]

    agg_reg: dict[str, dict] = {}
    if reg_grid:
        lines.append("## 1. Matched Validation-Selected LR Search on Continuous Regression")
        lines.append("| Model | Task | Seeds | 2-Rate R2 (mean±sd) | 3-Rate R2 (mean±sd) | 3-Rate Spearman (mean±sd) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        grouped: dict[tuple[str, str], list[dict]] = {}
        for r in reg_grid:
            grouped.setdefault((r["model_key"], r["task"]), []).append(r)
        for (mkey, task), items in sorted(grouped.items()):
            r2_2 = [float((it["selected_2rate"].get("test") or {}).get("r2", float("nan"))) for it in items]
            r2_3 = [float((it["selected_3rate"].get("test") or {}).get("r2", float("nan"))) for it in items]
            sp_3 = [float((it["selected_3rate"].get("test") or {}).get("spearman", float("nan"))) for it in items]
            agg_reg[f"{mkey}__{task}"] = {
                "n_seeds": len(items),
                "r2_2rate_mean": float(np.nanmean(r2_2)),
                "r2_2rate_sd": float(np.nanstd(r2_2)),
                "r2_3rate_mean": float(np.nanmean(r2_3)),
                "r2_3rate_sd": float(np.nanstd(r2_3)),
                "spearman_3rate_mean": float(np.nanmean(sp_3)),
                "spearman_3rate_sd": float(np.nanstd(sp_3)),
            }
            lines.append(
                f"| `{mkey}` | `{task}` | {len(items)} "
                f"| {np.nanmean(r2_2):.4f} ± {np.nanstd(r2_2):.4f} "
                f"| {np.nanmean(r2_3):.4f} ± {np.nanstd(r2_3):.4f} "
                f"| {np.nanmean(sp_3):.4f} ± {np.nanstd(sp_3):.4f} |"
            )
        lines.append("")

    if rc_recs:
        lines.append("## 2. Post-Fine-Tuning Reverse-Complement Prediction Consistency")
        rc_cls = [r for r in rc_recs if r.get("task_type") == "classification"]
        rc_reg = [r for r in rc_recs if r.get("task_type") == "regression"]
        if rc_reg:
            lines.append("### 2a. DNA Regression")
            lines.append("| Model | Task | Seed | Fwd R2 | RC R2 | RC-Avg R2 | Pred Pearson(Fwd,RC) | Pred MAE/SD |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for r in sorted(rc_reg, key=lambda x: (x["task"], x["model_key"], x["seed"])):
                c = r["rc_consistency"]
                lines.append(
                    f"| `{r['model_key']}` | `{r['task']}` | {r['seed']} "
                    f"| {r['test_fwd'].get('r2', float('nan')):.4f} "
                    f"| {r['test_rc'].get('r2', float('nan')):.4f} "
                    f"| {r['test_rc_avg'].get('r2', float('nan')):.4f} "
                    f"| {c.get('pred_pearson', float('nan')):.4f} "
                    f"| {c.get('pred_mae_over_target_sd', float('nan')):.4f} |"
                )
            lines.append("")
        if rc_cls:
            lines.append("### 2b. DNA Classification")
            lines.append("| Model | Task | Seed | Fwd MCC | RC MCC | RC-Avg MCC | Flip Rate | Prob Pearson |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for r in sorted(rc_cls, key=lambda x: (x["task"], x["model_key"], x["seed"])):
                c = r["rc_consistency"]
                lines.append(
                    f"| `{r['model_key']}` | `{r['task']}` | {r['seed']} "
                    f"| {r['test_fwd'].get('mcc', float('nan')):.4f} "
                    f"| {r['test_rc'].get('mcc', float('nan')):.4f} "
                    f"| {r['test_rc_avg'].get('mcc', float('nan')):.4f} "
                    f"| {c.get('label_flip_rate', float('nan')):.4f} "
                    f"| {c.get('prob_pearson', float('nan')):.4f} |"
                )
            lines.append("")

    _write_json(out_root / "summary.json", {
        "kernel": KERNEL,
        "n_jobs_completed": len(records),
        "reg_lrgrid_aggregates": agg_reg,
        "reg_lrgrid": reg_grid,
        "rc_pred": rc_recs,
    })
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = base_parser("HELIX Extended Evaluation Suite (matched regression LR search & RC prediction checks)")
    ap.add_argument("--job-idx", type=int, default=None, help="internal: execute one job index")
    ap.add_argument("--jobs-file", default=None, help="internal: path to jobs JSON")
    ap.add_argument("--eval-dir", default=None, help="internal: path to processed JSONLs")
    ap.add_argument("--reg-cache", default=None, help="internal: path to pre-cached regression JSONs")
    args = ap.parse_args()

    if args.job_idx is not None:
        init_env(args, f"{KERNEL_SLUG}_j{args.job_idx}")
        code = find_code()
        sys.path.insert(0, str(code / "src"))
        jobs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
        eval_dir = Path(args.eval_dir) if args.eval_dir else find_eval_dir()
        reg_cache = Path(args.reg_cache)
        run_single_job(jobs[args.job_idx], eval_dir, reg_cache, WORK / "eval_suite")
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
        stage("install_deps", lambda: sh(
            [sys.executable, "-m", "pip", "install", "-q", "datasets", "scikit-learn", "einops", "optree"],
            check=False,
        ))
        stage("install_mamba", lambda: REPORT.update(mamba=install_mamba(allow_build=True, build_budget_s=2400)))

    out_root = WORK / "eval_suite"
    out_root.mkdir(parents=True, exist_ok=True)

    if LOCAL:
        CONFIG.update({
            "cls_max_steps": 6,
            "cls_eval_every": 3,
            "cls_patience": 2,
            "reg_max_steps": 6,
            "reg_eval_every": 3,
            "reg_patience": 2,
        })
        jobs, eval_dir, reg_cache = _make_local_test_sandbox()
        for job in jobs:
            run_single_job(job, eval_dir, reg_cache, out_root)
    else:
        import torch

        os.environ["HF_HOME"] = str(TMP / "hf_home")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        jobs = list(JOBS_SPEC)
        needs_cls = any(
            j["kind"] == "rc_pred" and j.get("task_type", "classification") == "classification"
            for j in jobs
        )
        eval_dir = find_eval_dir()
        if needs_cls and eval_dir is None:
            raise FileNotFoundError("Could not locate processed evaluation JSONLs under /kaggle/input")

        reg_cache = TMP / "eval_reg_cache"
        stage("precache_regression", lambda: precache_regression_tasks(jobs, reg_cache, CONFIG))
        stage("prewarm_models", lambda: prewarm_external_models(jobs))

        jobs_file = TMP / "eval_jobs.json"
        jobs_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

        n_gpus = max(1, torch.cuda.device_count())
        queue = list(enumerate(jobs))
        active: list[tuple[int, dict, subprocess.Popen]] = []
        failed: list[str] = []
        deadline = T0 + float(CONFIG.get("stop_after_s", 11 * 3600))

        while queue or active:
            while queue and len(active) < n_gpus:
                if time.time() > deadline - 300:
                    log(f"Approaching stop_after_s deadline; deferring remaining {len(queue)} jobs")
                    queue.clear()
                    break
                idx, job = queue.pop(0)
                if (out_root / "jobs" / f"{job['job_id']}.json").exists():
                    log(f"[{job['job_id']}] already complete, skipping")
                    continue
                busy = {g for g, _, _ in active}
                gpu = next(g for g in range(n_gpus) if g not in busy)
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env["HELIX_CODE"] = str(CODE_DIR)
                env["HF_HOME"] = str(TMP / "hf_home")
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--job-idx", str(idx),
                    "--jobs-file", str(jobs_file),
                    "--reg-cache", str(reg_cache),
                ]
                if eval_dir is not None:
                    cmd += ["--eval-dir", str(eval_dir)]
                log(f"Launching [{idx + 1}/{len(jobs)}] {job['job_id']} on GPU {gpu}")
                active.append((gpu, job, subprocess.Popen(cmd, env=env)))
            time.sleep(3)
            still = []
            for gpu, job, proc in active:
                rc = proc.poll()
                if rc is None:
                    still.append((gpu, job, proc))
                elif rc != 0:
                    log(f"FAILED {job['job_id']} (rc={rc})")
                    failed.append(job["job_id"])
                else:
                    log(f"OK {job['job_id']}")
            active = still

        if failed:
            REPORT["failed_jobs"] = failed

    summarize_eval_suite(out_root)
    REPORT["n_jobs_total"] = len(jobs)
    REPORT["n_jobs_completed"] = len(list((out_root / "jobs").glob("*.json")))
    if REPORT.get("failed_jobs"):
        log(f"WARNING: eval suite had failed jobs: {REPORT['failed_jobs']}")
        if LOCAL:
            raise RuntimeError(f"eval suite failed jobs: {REPORT['failed_jobs']}")


if __name__ == "__main__":
    run_main(main)
