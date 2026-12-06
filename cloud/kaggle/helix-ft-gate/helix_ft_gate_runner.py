#!/usr/bin/env python3
"""HELIX Wave 2C Matched Fine-Tuning Gate & Resolution-Adaptive Fine-Tuning Runner (T4x2).

Evaluates:
  1. Head-to-head full fine-tuning gate comparing v2c_hybrid_cr4 vs v2c_hybrid_jepa_cr4
     under the canonical external-baseline protocol (LR grid {1e-4, 3e-4, 1e-3}, val-MCC selection,
     official test + test_dedup, plus fp16 divergence audit at lr=1e-3).
  2. Resolution-Adaptive Fine-Tuning: unconstrained router (natural cr~4) vs quantile-locked r=4.0
     vs high-resolution r=1.5 across fine-grained classification (splice sites, TATA promoters,
     ncRNA families, human/mouse enhancers) and continuous regression (BEACON MRL, DeepSTARR Dev).
  3. Long-context enhancer fine-tuning (max_nt=4094 vs max_nt=1022 on dummy_mouse_enhancers_ensembl).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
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
KERNEL_SLUG = "helix-ft-gate-b01"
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
    """Download and subsample HF regression splits once in the parent process (no worker race)."""
    import numpy as np
    from datasets import load_dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = sorted({j["task"] for j in jobs if j["kind"] == "regression" and j["task"] in REGRESSION_TASKS})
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


def run_single_job(job: dict, eval_dir: Path | None, reg_cache: Path, out_root: Path) -> None:
    """Execute one (model, task, ratio_mode, max_nt) LR-grid job in a fresh subprocess."""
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
    ratio = job.get("ratio")  # None (natural) or float (e.g. 4.0, 1.5)
    ratio_mode = job["ratio_mode"]
    max_nt = int(job.get("max_nt", 1022))
    lrs = [float(x) for x in job["lrs"]]
    t_start = time.time()

    if job["kind"] == "classification":
        from helix.baselines.registry import ModelSpec
        from helix.baselines.runner import Overrides, condition_name, result_name, run_dir_for, run_task

        if eval_dir is None:
            raise FileNotFoundError("Classification eval directory not found")
        data_path = eval_dir / f"{job['task']}.jsonl"
        if not data_path.exists():
            raise FileNotFoundError(f"Task file missing: {data_path}")

        batch_size = int(job.get("batch_size", 4 if (LOCAL or max_nt > 1024) else 16))
        grad_accum = int(job.get("grad_accum", 1 if LOCAL else (8 if max_nt > 1024 else 2)))
        grad_ckpt = bool(job.get("gradient_checkpointing", max_nt > 1024))
        extra = {
            "checkpoint_run": job["checkpoint_run"],
            "checkpoint_tag": job.get("checkpoint_tag", "best"),
            "target_ratio_override": ratio,
            "freeze_router": bool(job.get("freeze_router", False)),
            "gradient_checkpointing": grad_ckpt,
            "allow_length_extrapolation": bool(job.get("allow_length_extrapolation", max_nt > 1022)),
        }
        if job.get("checkpoint_path"):
            extra["checkpoint_path"] = job["checkpoint_path"]

        spec_key = f"{job['model_key']}_{ratio_mode}_nt{max_nt}"
        cls_steps = int(CONFIG["cls_max_steps"]) if LOCAL else int(job.get("max_steps", CONFIG["cls_max_steps"]))
        cls_eval = int(CONFIG["cls_eval_every"]) if LOCAL else int(job.get("eval_every", CONFIG["cls_eval_every"]))
        cls_pat = int(CONFIG["cls_patience"]) if LOCAL else int(job.get("patience", CONFIG["cls_patience"]))
        spec = ModelSpec(
            key=spec_key,
            kind="helix",
            family="joint",
            loader="helix",
            stack="torch",
            max_tokens=max_nt + 2,
            max_nt=max_nt,
            lr_full=1e-4,
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_steps=cls_steps,
            eval_every=cls_eval,
            patience=cls_pat,
            amp=not LOCAL,
            needs_mamba=not LOCAL,
            pip_requires=("mamba_ssm",) if not LOCAL else (),
            extra=extra,
        )

        run_name = f"ft_gate_{spec_key}"
        base_dir = out_root / "runs_cls"
        rdir = run_dir_for(base_dir, run_name)
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        trials = []
        best_trial = None
        for lr in lrs:
            cur_bs, cur_ga = batch_size, grad_accum
            diverged_msg = None
            while True:
                over = Overrides(
                    lr=lr,
                    max_nt=max_nt,
                    batch_size=cur_bs,
                    grad_accum=cur_ga,
                    max_steps=cls_steps,
                    eval_every=cls_eval,
                    patience=cls_pat,
                    amp=not LOCAL,
                )
                try:
                    run_task(
                        spec,
                        data_path,
                        run_name=run_name,
                        base_dir=base_dir,
                        seeds=[seed],
                        mode="full",
                        over=over,
                        device=device_str,
                        skip_existing=True,
                        log=lambda m, j=jid: log(f"[{j}] {m}"),
                    )
                    break
                except BaseException as exc:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    is_oom = exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()
                    if is_oom and cur_bs >= 4 and not LOCAL:
                        cur_bs, cur_ga = cur_bs // 2, cur_ga * 2
                        log(f"[{jid}] CUDA OOM at lr={lr:g}; stepping down to batch={cur_bs}x{cur_ga}")
                        continue
                    msg = str(exc)
                    if isinstance(exc, (RuntimeError, ValueError)) and (
                        "diverged before any validation check" in msg
                        or "Input contains NaN" in msg
                        or "Input contains infinity" in msg
                    ):
                        diverged_msg = msg
                        break
                    raise
            if diverged_msg is not None:
                log(f"[{jid}] lr={lr:g} diverged without finite checkpoint: {diverged_msg}")
                trials.append({
                    "lr": lr,
                    "best_val_mcc": float("-inf"),
                    "best_step": 0,
                    "stopped_early": True,
                    "diverged_at_step": 1,
                    "test_metrics": {},
                    "test_dedup_metrics": {},
                    "error": diverged_msg,
                })
                continue
            cond = condition_name(spec, "full", lr)
            test_json = rdir / "canonical" / f"{result_name(job['task'], f'ext_{cond}_test_seed{seed}')}.json"
            dedup_json = rdir / "canonical" / f"{result_name(job['task'], f'ext_{cond}_test_dedup_seed{seed}')}.json"
            rec_test = json.loads(test_json.read_text(encoding="utf-8"))
            rec_dedup = json.loads(dedup_json.read_text(encoding="utf-8")) if dedup_json.exists() else {}
            sel = rec_test["provenance"]["selection"]
            val_mcc = float(sel.get("best_val_mcc", float("-inf")))
            trial = {
                "lr": lr,
                "best_val_mcc": val_mcc,
                "best_step": sel.get("best_step"),
                "stopped_early": sel.get("stopped_early"),
                "diverged_at_step": sel.get("diverged_at_step"),
                "test_metrics": rec_test["metrics"],
                "test_dedup_metrics": rec_dedup.get("metrics", {}),
                "checkpoint_info": rec_test["resolved_config"]["ext_baseline"].get("helix_checkpoint", {}),
            }
            trials.append(trial)
            score = val_mcc if math.isfinite(val_mcc) else float("-inf")
            if best_trial is None or score > (
                best_trial["best_val_mcc"] if math.isfinite(best_trial["best_val_mcc"]) else float("-inf")
            ):
                best_trial = trial
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert best_trial is not None
        _write_json(out_file, {
            "job_id": jid,
            "kind": "classification",
            "model_key": job["model_key"],
            "checkpoint_run": job["checkpoint_run"],
            "task": job["task"],
            "ratio_mode": ratio_mode,
            "ratio": ratio,
            "max_nt": max_nt,
            "seed": seed,
            "selected_lr": best_trial["lr"],
            "best_val_mcc": best_trial["best_val_mcc"],
            "test": best_trial["test_metrics"],
            "test_dedup": best_trial["test_dedup_metrics"],
            "any_diverged": any(t.get("diverged_at_step") is not None for t in trials),
            "lr_1e3_diverged": any(
                t.get("diverged_at_step") is not None for t in trials if abs(t["lr"] - 1e-3) < 1e-9
            ),
            "trials": trials,
            "wall_seconds": round(time.time() - t_start, 1),
        })
        return

    if job["kind"] == "regression":
        from helix.baselines.helix_ckpt import HelixCollator, HelixEncoder, find_checkpoint, sha256_file
        from helix.build import build_model
        from helix.config.schema import HelixConfig
        from helix.eval.diagnostics import SequenceRegressor, fit_regression_model
        from helix.utils.env import has_mamba_ssm
        from helix.vocab import Modality, Strand

        rdata = json.loads((reg_cache / f"{job['task']}.json").read_text(encoding="utf-8"))
        ckpt_path = (
            Path(job["checkpoint_path"])
            if job.get("checkpoint_path")
            else find_checkpoint(job["checkpoint_run"], job.get("checkpoint_tag", "best"))
        )
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_sha = sha256_file(ckpt_path)

        batch_size = 4 if LOCAL else int(job.get("batch_size", 16))
        grad_accum = 1 if LOCAL else int(job.get("grad_accum", 2))
        grad_ckpt = bool(job.get("gradient_checkpointing", False))
        trials = []
        best_trial = None
        for lr in lrs:
            hcfg = HelixConfig.from_dict(payload["config"])
            if hcfg.model.backbone.ssm_backend == "mamba" and not (
                torch.cuda.is_available() and has_mamba_ssm()
            ):
                hcfg.model.backbone.ssm_backend = "portable"
            raw_model = build_model(hcfg, initialize_motifs=False)
            raw_model.load_state_dict(payload["model"], strict=True)
            if ratio is not None:
                raw_model.tokenizer.target_ratio_override = float(ratio)
            if grad_ckpt:
                raw_model.set_gradient_checkpointing(True)
            if job.get("freeze_router"):
                for p in (*raw_model.tokenizer.w_q.parameters(), *raw_model.tokenizer.w_k.parameters()):
                    p.requires_grad_(False)

            mod = rdata["modality"]
            alphabet = "RNA" if mod.upper() == "RNA" else "DNA"
            eff_nt = min(max_nt, hcfg.data.max_length - 2)
            enc = HelixEncoder(raw_model, Modality.from_str(mod), Strand.UNKNOWN)
            col = HelixCollator(eff_nt, alphabet, hcfg.data.pad_to_multiple)
            reg_model = SequenceRegressor(
                enc, int(hcfg.model.backbone.hidden_size),
                kind="helix", rcps=False, dropout=0.1, encoder_grad=True,
            ).to(device)
            ft = fit_regression_model(
                reg_model, col,
                rdata["train_seqs"], np.asarray(rdata["train_y"], dtype=np.float32),
                rdata["val_seqs"], np.asarray(rdata["val_y"], dtype=np.float32),
                rdata["test_seqs"], np.asarray(rdata["test_y"], dtype=np.float32),
                device,
                max_steps=int(CONFIG["reg_max_steps"]),
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=lr,
                head_lr=max(1e-3, lr),
                eval_every=int(CONFIG["reg_eval_every"]),
                patience=int(CONFIG["reg_patience"]),
                amp=not LOCAL,
                seed=seed,
            )
            val_sp = float((ft.get("val") or {}).get("spearman", float("-inf")))
            trial = {
                "lr": lr,
                "best_val_spearman": val_sp,
                "best_step": ft.get("best_step"),
                "steps_run": ft.get("steps_run"),
                "val": ft.get("val", {}),
                "test": ft.get("test", {}),
            }
            trials.append(trial)
            score = val_sp if math.isfinite(val_sp) else float("-inf")
            if best_trial is None or score > (
                best_trial["best_val_spearman"] if math.isfinite(best_trial["best_val_spearman"]) else float("-inf")
            ):
                best_trial = trial
            del reg_model, enc, raw_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert best_trial is not None
        _write_json(out_file, {
            "job_id": jid,
            "kind": "regression",
            "model_key": job["model_key"],
            "checkpoint_run": job["checkpoint_run"],
            "checkpoint_sha256": ckpt_sha,
            "task": job["task"],
            "modality": rdata["modality"],
            "hf_id": rdata.get("hf_id"),
            "revision": rdata.get("revision"),
            "ratio_mode": ratio_mode,
            "ratio": ratio,
            "max_nt": max_nt,
            "seed": seed,
            "selected_lr": best_trial["lr"],
            "best_val_spearman": best_trial["best_val_spearman"],
            "val": best_trial["val"],
            "test": best_trial["test"],
            "trials": trials,
            "wall_seconds": round(time.time() - t_start, 1),
        })
        return

    raise ValueError(f"Unknown job kind: {job['kind']!r}")


def _make_local_test_sandbox() -> tuple[list[dict], Path, Path]:
    """Build tiny synthetic classification + regression + HELIX checkpoints for CPU smoke test."""
    import numpy as np
    import torch

    from helix.build import build_model
    from helix.config.loader import load_config

    sb = TMP / "ft_gate_synth"
    eval_dir = sb / "eval"
    reg_cache = sb / "reg_cache"
    eval_dir.mkdir(parents=True, exist_ok=True)
    reg_cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # Synthetic classification task with long sequences (>128 bp) so length extrapolation is exercised too
    rows = []
    for i in range(48):
        lbl = i % 2
        motif = "GATTACAGATTACA" if lbl else "CCCCGGGGCCCCGG"
        body = "".join(rng.choice(list("ACGT"), size=96))
        seq = body[:30] + motif + body[44:]
        split = "train" if i < 32 else ("validation" if i < 40 else "test")
        rows.append(json.dumps({
            "sequence": seq, "modality": "DNA", "function_label": str(lbl),
            "record_id": f"c_{i}", "meta": {"source_split": split},
        }))
    (eval_dir / "synth__enhancer.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Synthetic continuous regression task
    def _mk_reg(n):
        seqs, ys = [], []
        for _ in range(n):
            s = "".join(rng.choice(list("ACGU"), size=48))
            gc = (s.count("G") + s.count("C")) / len(s)
            ys.append(float(2.0 * gc + rng.normal(0, 0.05)))
            seqs.append(s)
        return seqs, ys

    tr_s, tr_y = _mk_reg(32)
    va_s, va_y = _mk_reg(12)
    te_s, te_y = _mk_reg(12)
    _write_json(reg_cache / "synth_mrl.json", {
        "task": "synth_mrl", "modality": "RNA", "hf_id": "synthetic", "revision": "local",
        "train_seqs": tr_s, "train_y": tr_y,
        "val_seqs": va_s, "val_y": va_y,
        "test_seqs": te_s, "test_y": te_y,
    })

    # Two tiny checkpoints: hybrid (MLM) and hybrid_jepa
    ckpts = {}
    for mkey, jepa in (("v2c_hybrid", False), ("v2c_jepa", True)):
        cfg = load_config(CODE_DIR / "configs" / "tiny.yaml", overrides={
            "data": {"max_length": 64},
            "model": {
                "tokenizer": {"rc_symmetric_dna_only": True, "target_compression": 4.0},
                "backbone": {"ssm_backend": "portable", "norm_type": "rmsnorm", "qk_norm": True, "layer_scale_init": 0.1},
                "heads": {"latent_predictor": jepa},
            },
            "loss": {"per_modality_ratio_loss": True, "lambda_jepa": 0.1 if jepa else 0.0},
        })
        model = build_model(cfg, initialize_motifs=False)
        p = sb / f"{mkey}__best.pt"
        torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "train_state": {"step": 12}}, p)
        ckpts[mkey] = str(p)

    jobs = [
        {
            "job_id": "cls_hybrid_nat",
            "kind": "classification",
            "model_key": "v2c_hybrid",
            "checkpoint_run": "v2c_hybrid",
            "checkpoint_path": ckpts["v2c_hybrid"],
            "task": "synth__enhancer",
            "ratio_mode": "natural",
            "ratio": None,
            "max_nt": 62,
            "lrs": [1e-4, 1e-3],
        },
        {
            "job_id": "cls_jepa_r1p5_long",
            "kind": "classification",
            "model_key": "v2c_jepa",
            "checkpoint_run": "v2c_jepa",
            "checkpoint_path": ckpts["v2c_jepa"],
            "task": "synth__enhancer",
            "ratio_mode": "r1p5",
            "ratio": 1.5,
            "max_nt": 120,
            "lrs": [1e-4, 3e-4],
        },
        {
            "job_id": "reg_hybrid_r1p5",
            "kind": "regression",
            "model_key": "v2c_hybrid",
            "checkpoint_run": "v2c_hybrid",
            "checkpoint_path": ckpts["v2c_hybrid"],
            "task": "synth_mrl",
            "ratio_mode": "r1p5",
            "ratio": 1.5,
            "max_nt": 62,
            "lrs": [1e-4, 3e-4],
        },
    ]
    return jobs, eval_dir, reg_cache


def summarize_ft_gate(out_root: Path) -> None:
    jobs_dir = out_root / "jobs"
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(jobs_dir.glob("*.json"))
    ] if jobs_dir.exists() else []
    cls_recs = [r for r in records if r.get("kind") == "classification"]
    reg_recs = [r for r in records if r.get("kind") == "regression"]

    lines = [f"# HELIX Matched Fine-Tuning Gate & Resolution-Adaptive FT (`{KERNEL}`)", ""]
    if cls_recs:
        lines.append("## 1. Classification Full Fine-Tuning (Val-Selected LR)")
        lines.append("| Model | Task | Mode | max_nt | Sel LR | Val MCC | Test MCC | Dedup MCC | 1e-3 Div? |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|:---:|")
        for r in sorted(cls_recs, key=lambda x: (x["task"], x["max_nt"], x["ratio_mode"], x["model_key"])):
            tm = r.get("test") or {}
            dm = r.get("test_dedup") or {}
            lines.append(
                f"| `{r['model_key']}` | `{r['task']}` | `{r['ratio_mode']}` | {r['max_nt']} "
                f"| {r['selected_lr']:g} | {r.get('best_val_mcc', float('nan')):.4f} "
                f"| {tm.get('mcc', float('nan')):.4f} | {dm.get('mcc', float('nan')):.4f} "
                f"| {'YES' if r.get('lr_1e3_diverged') else 'no'} |"
            )
        lines.append("")

    if reg_recs:
        lines.append("## 2. Continuous Regression Full Fine-Tuning (Val-Selected LR)")
        lines.append("| Model | Task | Mode | Sel LR | Val Spearman | Test Spearman | Test Pearson | Test R2 | Test RMSE |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in sorted(reg_recs, key=lambda x: (x["task"], x["ratio_mode"], x["model_key"])):
            te = r.get("test") or {}
            lines.append(
                f"| `{r['model_key']}` | `{r['task']}` | `{r['ratio_mode']}` "
                f"| {r['selected_lr']:g} | {r.get('best_val_spearman', float('nan')):.4f} "
                f"| {te.get('spearman', float('nan')):.4f} | {te.get('pearson', float('nan')):.4f} "
                f"| {te.get('r2', float('nan')):.4f} | {te.get('rmse', float('nan')):.4f} |"
            )
        lines.append("")

    # Aggregate head-to-head mean MCC per (model_key, ratio_mode, max_nt)
    agg: dict = {"classification_means": {}, "regression_means": {}}
    by_group: dict[str, list[float]] = {}
    for r in cls_recs:
        g = f"{r['model_key']}__{r['ratio_mode']}__nt{r['max_nt']}"
        mcc = (r.get("test") or {}).get("mcc")
        if mcc is not None:
            by_group.setdefault(g, []).append(float(mcc))
    for g, vals in sorted(by_group.items()):
        agg["classification_means"][g] = {"n_tasks": len(vals), "mean_test_mcc": round(sum(vals) / len(vals), 4)}

    by_rgroup: dict[str, list[float]] = {}
    for r in reg_recs:
        g = f"{r['model_key']}__{r['ratio_mode']}"
        sp = (r.get("test") or {}).get("spearman")
        if sp is not None:
            by_rgroup.setdefault(g, []).append(float(sp))
    for g, vals in sorted(by_rgroup.items()):
        agg["regression_means"][g] = {"n_tasks": len(vals), "mean_test_spearman": round(sum(vals) / len(vals), 4)}

    summary = {
        "kernel": KERNEL,
        "n_jobs_completed": len(records),
        "any_fp16_divergence": any(r.get("any_diverged") for r in cls_recs),
        "aggregates": agg,
        "classification": cls_recs,
        "regression": reg_recs,
    }
    _write_json(out_root / "summary.json", summary)
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = base_parser("HELIX Wave 2C matched fine-tuning gate & resolution-adaptive fine-tuning")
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
        run_single_job(jobs[args.job_idx], eval_dir, reg_cache, WORK / "ft_gate")
        return

    init_env(args, KERNEL_SLUG)
    code = find_code()
    stage(
        "install_helix",
        lambda: install_package(code),
        done_check=lambda: (TMP / "helix-code" / "src" / "helix").exists(),
    )
    global CODE_DIR
    if CODE_DIR is None:
        CODE_DIR = TMP / "helix-code"
        sys.path.insert(0, str(CODE_DIR / "src"))

    if not LOCAL:
        stage("install_deps", lambda: sh(
            [sys.executable, "-m", "pip", "install", "-q", "datasets", "scikit-learn", "einops"],
            check=False,
        ))
        stage("install_mamba", lambda: REPORT.update(mamba=install_mamba(allow_build=True, build_budget_s=2400)))

    out_root = WORK / "ft_gate"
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

        jobs = list(JOBS_SPEC)
        eval_dir = find_eval_dir()
        if eval_dir is None:
            raise FileNotFoundError("Could not locate processed evaluation JSONLs under /kaggle/input")
        reg_cache = TMP / "ft_gate_reg_cache"
        stage("precache_regression", lambda: precache_regression_tasks(jobs, reg_cache, CONFIG))

        jobs_file = TMP / "ft_gate_jobs.json"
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
                    "--eval-dir", str(eval_dir),
                    "--reg-cache", str(reg_cache),
                ]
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

    summarize_ft_gate(out_root)
    REPORT["n_jobs_total"] = len(jobs)
    REPORT["n_jobs_completed"] = len(list((out_root / "jobs").glob("*.json")))
    if REPORT.get("failed_jobs"):
        log(f"WARNING: ft-gate had failed jobs: {REPORT['failed_jobs']}")
        if LOCAL:
            raise RuntimeError(f"ft-gate failed jobs: {REPORT['failed_jobs']}")


if __name__ == "__main__":
    run_main(main)
