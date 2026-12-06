#!/usr/bin/env python3
"""Kaggle GPU (T4 x2) comprehensive diagnostics runner for HELIX and external baselines.

Evaluates both strengths and honest drawbacks across seven scientific suites:
  1. clustering           Unsupervised K-Means/Agglomerative ARI, NMI, V-measure, purity,
                          Silhouette, Davies-Bouldin, Calinski-Harabasz, 1/5-NN cosine retrieval,
                          effective rank, anisotropy, within/between cosine margin, and 2D PCA.
  2. regression_probe     Frozen Ridge regression (val-Spearman alpha selection, test scored once)
                          on RNA (BEACON MRL, BEACON APA) and DNA (DeepSTARR Dev & Hk).
  3. regression_finetune  End-to-end neural regression (standardized MSE, val-Spearman early stop)
                          comparing HELIX, external FMs, and scratch One-Hot CNN.
  4. secondary_structure  Per-base 3-state RNA secondary structure linear probe (HELIX checkpoints)
                          across natural and knob-swept compression ratios.
  5. rc_symmetry          DNA vs RNA reverse-complement invariance & router boundary mirror F1.
  6. snp_sensitivity      1-bp mutation hidden delta & dynamic boundary flip jitter across ratios.
  7. compression_sweep    Inference-time compression-knob Pareto sweep on regression & clustering.

Runs up to 2 models in parallel (one subprocess per T4 GPU) so CUDA memory and optional
`transformers<5` vs `multimolecule` environments stay strictly isolated. Use `--local-test`
for a fast, network-free CPU smoke test covering all 7 suites on synthetic data.
"""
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
KERNEL_SLUG = "helix-diag-b01"
MODELS_SPEC = json.loads("[]")
SUITES = [
    "clustering",
    "regression_probe",
    "regression_finetune",
    "secondary_structure",
    "rc_symmetry",
    "snp_sensitivity",
    "compression_sweep",
]
CONFIG = {
    "seed": 0,
    "max_cluster_train": 3000,
    "max_cluster_eval": 2000,
    "max_reg_train": 16000,
    "max_reg_val": 4000,
    "max_reg_test": 4000,
    "finetune_steps": 1200,
    "finetune_eval_every": 200,
    "finetune_patience": 4,
    "sweep_ratios": [1.5, 2.0, 4.0, 6.0, 8.0],
    "snp_ratios": [1.5, 2.0, 4.0, 6.0, 8.0, 12.0],
    "rc_n_seqs": 256,
    "snp_n_seqs": 256,
    "struct_max_tokens": 60000,
    "stop_after_s": 11 * 3600,
}
# ==== SPEC END ====

CLUSTERING_TASKS = [
    ("beacon__noncoding_rna_family", "RNA"),
    ("rfam__multi-ff977de00bca", "RNA"),
    ("gue__virus_covid", "DNA"),
    ("genomic_benchmarks__human_ensembl_regulatory", "DNA"),
    ("nt__enhancers_types", "DNA"),
]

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


def _subsample_arrays(seqs, ys, cap: int, seed: int):
    import numpy as np

    if cap <= 0 or len(seqs) <= cap:
        return list(seqs), np.asarray(ys)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seqs), size=cap, replace=False)
    idx.sort()
    return [seqs[int(i)] for i in idx], np.asarray(ys)[idx]


def _load_regression_task(task_key: str, cfg: dict, synth_dir: Path | None = None) -> dict:
    import numpy as np

    if synth_dir is not None:
        raw = json.loads((synth_dir / f"{task_key}.json").read_text(encoding="utf-8"))
        return raw

    spec = REGRESSION_TASKS[task_key]
    from datasets import load_dataset

    ds = load_dataset(spec["hf_id"], revision=spec["revision"])
    seq_col, tgt_col = spec["seq_col"], spec["target_col"]
    seed = int(cfg.get("seed", 0))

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
    return {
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
    }


def _load_helix_model_direct(mspec: dict, device):
    import torch

    from helix.baselines.helix_ckpt import find_checkpoint, sha256_file
    from helix.build import build_model
    from helix.config.schema import HelixConfig
    from helix.utils.env import has_mamba_ssm

    if mspec.get("checkpoint_path"):
        ckpt_path = Path(mspec["checkpoint_path"])
    else:
        ckpt_path = find_checkpoint(
            mspec["checkpoint_run"], mspec.get("checkpoint_tag", "best")
        )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hcfg = HelixConfig.from_dict(payload["config"])
    if hcfg.model.backbone.ssm_backend == "mamba" and not (
        torch.cuda.is_available() and has_mamba_ssm()
    ):
        hcfg.model.backbone.ssm_backend = "portable"
    model = build_model(hcfg, initialize_motifs=False)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    meta = {
        "checkpoint": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "step": (payload.get("train_state") or {}).get("step"),
        "max_length": hcfg.data.max_length,
        "target_compression": hcfg.model.tokenizer.target_compression,
        "rc_symmetric_dna_only": hcfg.model.tokenizer.rc_symmetric_dna_only,
        "per_modality_ratio_loss": hcfg.loss.per_modality_ratio_loss,
    }
    return model, hcfg, meta


def _build_model_adapter(mspec: dict, modality: str, device):
    """Return (encoder, collate, hidden_size, kind, rcps, lr_full, amp, family, raw_helix, hcfg)."""
    import torch

    from helix.baselines import hf
    from helix.baselines.cnn import CnnCollator, build_cnn
    from helix.baselines.helix_ckpt import HelixCollator, HelixEncoder
    from helix.baselines.registry import MODELS
    from helix.vocab import Modality, Strand

    kind = mspec["kind"]
    if kind == "helix":
        raw_model, hcfg, meta = _load_helix_model_direct(mspec, device)
        alphabet = "RNA" if modality.upper() == "RNA" else "DNA"
        max_nt = int(mspec.get("max_nt") or (hcfg.data.max_length - 2))
        max_nt = min(max_nt, hcfg.data.max_length - 2)
        encoder = HelixEncoder(raw_model, Modality.from_str(modality), Strand.UNKNOWN).to(device)
        collate = HelixCollator(max_nt, alphabet, hcfg.data.pad_to_multiple)
        hidden = int(hcfg.model.backbone.hidden_size)
        return {
            "encoder": encoder,
            "collate": collate,
            "hidden": hidden,
            "kind": "helix",
            "rcps": False,
            "lr_full": float(mspec.get("lr_full", 5e-5)),
            "amp": bool(mspec.get("amp", True)),
            "family": "joint",
            "raw_helix": raw_model,
            "hcfg": hcfg,
            "meta": meta,
        }
    if kind == "cnn":
        collate = CnnCollator(4096)
        return {
            "encoder": build_cnn(1, dropout=0.1).to(device),
            "collate": collate,
            "hidden": 512,
            "kind": "cnn",
            "rcps": False,
            "lr_full": 1e-3,
            "amp": True,
            "family": "scratch",
            "raw_helix": None,
            "hcfg": None,
            "meta": {"kind": "cnn"},
        }
    if kind == "registry":
        reg_key = mspec.get("registry_key", mspec["key"])
        spec = MODELS[reg_key]
        if spec.kind == "ldarnet":
            from helix.baselines.ldarnet import load_ldarnet

            loaded, collate = load_ldarnet(spec)
        else:
            loaded = hf.load_encoder(spec)
            alphabet = "RNA" if spec.family == "rna" else "DNA"
            collate = hf.HFCollator(loaded.tokenizer, spec, alphabet)
        loaded.encoder.to(device).eval()
        hidden = hf.probe_hidden_size(loaded, collate, device)
        return {
            "encoder": loaded.encoder,
            "collate": collate,
            "hidden": hidden,
            "kind": loaded.kind,
            "rcps": loaded.rcps,
            "lr_full": spec.lr_full,
            "amp": spec.amp,
            "family": spec.family,
            "raw_helix": None,
            "hcfg": None,
            "meta": {"registry_key": reg_key, "hf_id": spec.hf_id, "revision": spec.revision},
        }
    raise ValueError(f"Unknown model spec kind: {kind!r}")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_worker_for_model(mspec: dict, eval_dir: Path | None, synth_dir: Path | None, out_root: Path) -> None:
    """Execute all requested diagnostic suites for a single model on its assigned device."""
    import gc

    import numpy as np
    import torch

    from helix.baselines.cnn import build_cnn
    from helix.baselines.data import load_task
    from helix.data.dataset import HelixDataset
    from helix.data.pipeline import load_records
    from helix.eval.compression import compression_knob
    from helix.eval.diagnostics import (
        SequenceRegressor,
        evaluate_clustering,
        evaluate_rc_symmetry,
        evaluate_regression_probe,
        evaluate_snp_sensitivity,
        evaluate_token_structure_probe,
        extract_encoder_embeddings,
        fit_regression_model,
    )

    key = mspec["key"]
    kind = mspec["kind"]
    is_hf5 = mspec.get("stack") == "hf5"
    emb_bs = int(mspec.get("emb_batch_size", 8 if is_hf5 else 32))
    ft_bs = 4 if LOCAL else int(mspec.get("ft_batch_size", 4 if is_hf5 else 16))
    ft_accum = 1 if LOCAL else int(mspec.get("ft_grad_accum", 8 if is_hf5 else 2))
    model_out = out_root / key
    model_out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() and not LOCAL else "cpu")
    seed = int(CONFIG.get("seed", 0))
    log(f"[{key}] worker start on {device} (kind={kind}, hf5={is_hf5})")

    # ---- 1. CLUSTERING & GEOMETRY ----
    if "clustering" in SUITES and kind != "cnn":
        out_path = model_out / "clustering.json"
        if not out_path.exists():
            res: dict = {"model": key, "tasks": {}}
            dna_mix_emb, rna_mix_emb = None, None
            tasks_list = (
                [("synth_dna_cluster", "DNA"), ("synth_rna_cluster", "RNA")]
                if synth_dir is not None
                else CLUSTERING_TASKS
            )
            for task_stem, modality in tasks_list:
                base_dir = synth_dir if synth_dir is not None else eval_dir
                if base_dir is None:
                    continue
                jsonl = base_dir / f"{task_stem}.jsonl"
                if not jsonl.exists():
                    log(f"[{key}] clustering skip missing {jsonl.name}")
                    continue
                try:
                    task = load_task(jsonl, split_seed=seed)
                    ad = _build_model_adapter(mspec, modality, device)
                    tr_s, tr_y = _subsample_arrays(
                        task.sequences("train"),
                        task.y_train,
                        int(CONFIG["max_cluster_train"]),
                        seed + 1,
                    )
                    te_s, te_y = _subsample_arrays(
                        task.sequences("test"),
                        task.y_test,
                        int(CONFIG["max_cluster_eval"]),
                        seed + 2,
                    )
                    x_tr = extract_encoder_embeddings(
                        ad["encoder"], ad["collate"], tr_s, device,
                        kind=ad["kind"], rcps=ad["rcps"], batch_size=emb_bs, amp=ad["amp"],
                    )
                    x_te = extract_encoder_embeddings(
                        ad["encoder"], ad["collate"], te_s, device,
                        kind=ad["kind"], rcps=ad["rcps"], batch_size=emb_bs, amp=ad["amp"],
                    )
                    clust = evaluate_clustering(
                        x_te, te_y,
                        train_embeddings=x_tr, train_labels=tr_y,
                        seed=seed, include_pca2d=True,
                    )
                    clust["modality"] = modality
                    clust["domain_match"] = ad["family"] in ("joint", modality.lower())
                    res["tasks"][task_stem] = clust
                    if modality == "DNA" and dna_mix_emb is None:
                        dna_mix_emb = x_te[: min(500, len(x_te))]
                    if modality == "RNA" and rna_mix_emb is None:
                        rna_mix_emb = x_te[: min(500, len(x_te))]
                    del ad
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception as exc:
                    log(f"[{key}] clustering error on {task_stem}: {exc}")
                    res["tasks"][task_stem] = {"error": str(exc)}
            if dna_mix_emb is not None and rna_mix_emb is not None and dna_mix_emb.shape[1] == rna_mix_emb.shape[1]:
                x_joint = np.concatenate([dna_mix_emb, rna_mix_emb], axis=0)
                y_joint = np.concatenate([
                    np.zeros(len(dna_mix_emb), dtype=np.int64),
                    np.ones(len(rna_mix_emb), dtype=np.int64),
                ])
                res["tasks"]["joint_dna_vs_rna_modality"] = evaluate_clustering(
                    x_joint, y_joint, seed=seed, include_pca2d=True
                )
            _write_json(out_path, res)

    # ---- 2. CONTINUOUS REGRESSION: FROZEN RIDGE PROBE ----
    reg_keys = ["synth_reg_dna", "synth_reg_rna"] if synth_dir is not None else list(REGRESSION_TASKS)
    if "regression_probe" in SUITES and kind != "cnn":
        out_path = model_out / "regression_probe.json"
        if not out_path.exists():
            res = {"model": key, "tasks": {}}
            for rkey in reg_keys:
                try:
                    rdata = _load_regression_task(rkey, CONFIG, synth_dir)
                    ad = _build_model_adapter(mspec, rdata["modality"], device)
                    x_tr = extract_encoder_embeddings(
                        ad["encoder"], ad["collate"], rdata["train_seqs"], device,
                        kind=ad["kind"], rcps=ad["rcps"], batch_size=emb_bs, amp=ad["amp"],
                    )
                    x_va = extract_encoder_embeddings(
                        ad["encoder"], ad["collate"], rdata["val_seqs"], device,
                        kind=ad["kind"], rcps=ad["rcps"], batch_size=emb_bs, amp=ad["amp"],
                    )
                    x_te = extract_encoder_embeddings(
                        ad["encoder"], ad["collate"], rdata["test_seqs"], device,
                        kind=ad["kind"], rcps=ad["rcps"], batch_size=emb_bs, amp=ad["amp"],
                    )
                    probe = evaluate_regression_probe(
                        x_tr, np.asarray(rdata["train_y"]),
                        x_va, np.asarray(rdata["val_y"]),
                        x_te, np.asarray(rdata["test_y"]),
                    )
                    probe["modality"] = rdata["modality"]
                    probe["domain_match"] = ad["family"] in ("joint", rdata["modality"].lower())
                    probe["hf_id"] = rdata.get("hf_id")
                    probe["revision"] = rdata.get("revision")
                    res["tasks"][rkey] = probe
                    del ad
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception as exc:
                    log(f"[{key}] regression_probe error on {rkey}: {exc}")
                    res["tasks"][rkey] = {"error": str(exc)}
            _write_json(out_path, res)

    # ---- 3. CONTINUOUS REGRESSION: NEURAL FINE-TUNING ----
    if "regression_finetune" in SUITES:
        out_path = model_out / "regression_finetune.json"
        if not out_path.exists():
            res = {"model": key, "tasks": {}}
            for rkey in reg_keys:
                try:
                    rdata = _load_regression_task(rkey, CONFIG, synth_dir)
                    ad = _build_model_adapter(mspec, rdata["modality"], device)
                    if kind == "cnn":
                        reg_model = build_cnn(1, dropout=0.1).to(device)
                        head_lr = ad["lr_full"]
                    else:
                        reg_model = SequenceRegressor(
                            ad["encoder"], ad["hidden"],
                            kind=ad["kind"], rcps=ad["rcps"], dropout=0.1, encoder_grad=True,
                        ).to(device)
                        head_lr = max(1e-3, ad["lr_full"])
                    ft = fit_regression_model(
                        reg_model, ad["collate"],
                        rdata["train_seqs"], np.asarray(rdata["train_y"]),
                        rdata["val_seqs"], np.asarray(rdata["val_y"]),
                        rdata["test_seqs"], np.asarray(rdata["test_y"]),
                        device,
                        max_steps=int(CONFIG["finetune_steps"]),
                        batch_size=ft_bs,
                        grad_accum=ft_accum,
                        lr=ad["lr_full"],
                        head_lr=head_lr,
                        eval_every=int(CONFIG["finetune_eval_every"]),
                        patience=int(CONFIG["finetune_patience"]),
                        amp=ad["amp"],
                        seed=seed,
                    )
                    ft["modality"] = rdata["modality"]
                    ft["domain_match"] = ad["family"] in ("joint", "scratch", rdata["modality"].lower())
                    ft["hf_id"] = rdata.get("hf_id")
                    ft["revision"] = rdata.get("revision")
                    res["tasks"][rkey] = ft
                    del reg_model, ad
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception as exc:
                    log(f"[{key}] regression_finetune error on {rkey}: {exc}")
                    res["tasks"][rkey] = {"error": str(exc)}
            _write_json(out_path, res)

    # ---- HELIX-SPECIFIC STRUCTURAL, SYMMETRY, SNP, AND COMPRESSION-KNOB SUITES ----
    if kind != "helix":
        log(f"[{key}] worker finished (non-HELIX)")
        return

    import copy

    raw_model, hcfg, meta = _load_helix_model_direct(mspec, device)
    eval_data_cfg = copy.deepcopy(hcfg.data)
    if mspec.get("max_length"):
        eval_data_cfg.max_length = min(int(eval_data_cfg.max_length), int(mspec["max_length"]))
    elif mspec.get("max_nt"):
        eval_data_cfg.max_length = min(int(eval_data_cfg.max_length), int(mspec["max_nt"]) + 2)
    eval_max_nt = eval_data_cfg.max_length - 2
    meta["eval_max_length"] = eval_data_cfg.max_length

    # ---- 4. PER-BASE RNA SECONDARY STRUCTURE ----
    is_dynamic = hcfg.model.tokenizer.mode == "dynamic"
    if "secondary_structure" in SUITES:
        out_path = model_out / "secondary_structure.json"
        if not out_path.exists():
            res = {"model": key, "meta": meta, "ratios": {}}
            struct_path = (
                (synth_dir / "synth_secondary_structure.jsonl")
                if synth_dir is not None
                else (eval_dir / "beacon__secondary_structure.jsonl" if eval_dir else None)
            )
            if struct_path is not None and struct_path.exists():
                records = load_records(struct_path)
                tr_recs = [r for r in records if (r.meta or {}).get("source_split") == "train"]
                te_recs = [r for r in records if (r.meta or {}).get("source_split") == "test"]
                if not tr_recs or not te_recs:
                    cut = max(1, int(0.8 * len(records)))
                    tr_recs, te_recs = records[:cut], records[cut:]
                tr_ds = HelixDataset(tr_recs, eval_data_cfg, training=False)
                te_ds = HelixDataset(te_recs, eval_data_cfg, training=False)
                ratios_to_run = [None, *CONFIG["sweep_ratios"]] if is_dynamic else [None]
                for ratio in ratios_to_run:
                    label = "natural" if ratio is None else f"r{ratio:g}"
                    try:
                        with compression_knob(raw_model, ratio=ratio):
                            res["ratios"][label] = evaluate_token_structure_probe(
                                raw_model, tr_ds, te_ds, eval_data_cfg, device,
                                batch_size=8 if not LOCAL else 4,
                                max_tokens=int(CONFIG["struct_max_tokens"]),
                                seed=seed,
                            )
                    except Exception as exc:
                        res["ratios"][label] = {"error": str(exc)}
            else:
                res["error"] = "secondary structure JSONL not found"
            _write_json(out_path, res)

    # Helper to gather raw sequences for RC & SNP stress tests
    def _sample_seqs(jsonl_name: str, limit: int) -> list[str]:
        base = synth_dir if synth_dir is not None else eval_dir
        if base is None:
            return []
        p = base / jsonl_name
        if not p.exists():
            return []
        recs = load_records(p)
        te = [r.sequence for r in recs if (r.meta or {}).get("source_split") == "test"]
        pool = te if te else [r.sequence for r in recs]
        return pool[:limit]

    dna_seqs = _sample_seqs(
        "synth_dna_cluster.jsonl" if synth_dir is not None else "genomic_benchmarks__human_ensembl_regulatory.jsonl",
        int(CONFIG["rc_n_seqs"]),
    )
    rna_seqs = _sample_seqs(
        "synth_rna_cluster.jsonl" if synth_dir is not None else "beacon__noncoding_rna_family.jsonl",
        int(CONFIG["rc_n_seqs"]),
    )

    # ---- 5. RC SYMMETRY AUDIT (DNA vs RNA) ----
    if "rc_symmetry" in SUITES:
        out_path = model_out / "rc_symmetry.json"
        if not out_path.exists():
            res = {"model": key, "meta": meta}
            if dna_seqs:
                res["dna"] = evaluate_rc_symmetry(raw_model, dna_seqs, "DNA", eval_data_cfg, device)
            if rna_seqs:
                res["rna"] = evaluate_rc_symmetry(raw_model, rna_seqs, "RNA", eval_data_cfg, device)
            _write_json(out_path, res)

    # ---- 6. 1-BP SNP SENSITIVITY & DYNAMIC BOUNDARY STABILITY ----
    if "snp_sensitivity" in SUITES:
        out_path = model_out / "snp_sensitivity.json"
        if not out_path.exists():
            res = {"model": key, "meta": meta, "dna": {}, "rna": {}}
            snp_ratios_to_run = [None, *CONFIG["snp_ratios"]] if is_dynamic else [None]
            for ratio in snp_ratios_to_run:
                label = "natural" if ratio is None else f"r{ratio:g}"
                with compression_knob(raw_model, ratio=ratio):
                    if dna_seqs:
                        res["dna"][label] = evaluate_snp_sensitivity(
                            raw_model, dna_seqs[: int(CONFIG["snp_n_seqs"])], "DNA", eval_data_cfg, device, seed=seed
                        )
                    if rna_seqs:
                        res["rna"][label] = evaluate_snp_sensitivity(
                            raw_model, rna_seqs[: int(CONFIG["snp_n_seqs"])], "RNA", eval_data_cfg, device, seed=seed
                        )
            _write_json(out_path, res)

    # ---- 7. INFERENCE-TIME COMPRESSION KNOB SWEEP ON REGRESSION & CLUSTERING ----
    if "compression_sweep" in SUITES and is_dynamic:
        out_path = model_out / "compression_sweep.json"
        if not out_path.exists():
            from helix.baselines.helix_ckpt import HelixCollator, HelixEncoder
            from helix.vocab import Modality, Strand

            res = {"model": key, "meta": meta, "regression": {}, "clustering": {}}
            sweep_reg = ["synth_reg_dna", "synth_reg_rna"] if synth_dir is not None else ["beacon_mrl", "deepstarr_dev"]
            for rkey in sweep_reg:
                try:
                    rdata = _load_regression_task(rkey, CONFIG, synth_dir)
                    mod = rdata["modality"]
                    enc = HelixEncoder(raw_model, Modality.from_str(mod), Strand.UNKNOWN).to(device)
                    col = HelixCollator(eval_max_nt, "RNA" if mod == "RNA" else "DNA", eval_data_cfg.pad_to_multiple)
                    res["regression"][rkey] = {}
                    for ratio in [None, *CONFIG["sweep_ratios"]]:
                        label = "natural" if ratio is None else f"r{ratio:g}"
                        with compression_knob(raw_model, ratio=ratio):
                            x_tr = extract_encoder_embeddings(enc, col, rdata["train_seqs"], device, batch_size=emb_bs)
                            x_va = extract_encoder_embeddings(enc, col, rdata["val_seqs"], device, batch_size=emb_bs)
                            x_te = extract_encoder_embeddings(enc, col, rdata["test_seqs"], device, batch_size=emb_bs)
                        res["regression"][rkey][label] = evaluate_regression_probe(
                            x_tr, np.asarray(rdata["train_y"]),
                            x_va, np.asarray(rdata["val_y"]),
                            x_te, np.asarray(rdata["test_y"]),
                        )
                except Exception as exc:
                    res["regression"][rkey] = {"error": str(exc)}

            sweep_clust = (
                [("synth_dna_cluster", "DNA"), ("synth_rna_cluster", "RNA")]
                if synth_dir is not None
                else [("beacon__noncoding_rna_family", "RNA"), ("genomic_benchmarks__human_ensembl_regulatory", "DNA")]
            )
            for stem, mod in sweep_clust:
                base = synth_dir if synth_dir is not None else eval_dir
                if base is None or not (base / f"{stem}.jsonl").exists():
                    continue
                try:
                    task = load_task(base / f"{stem}.jsonl", split_seed=seed)
                    te_s, te_y = _subsample_arrays(
                        task.sequences("test"), task.y_test, int(CONFIG["max_cluster_eval"]), seed + 2
                    )
                    enc = HelixEncoder(raw_model, Modality.from_str(mod), Strand.UNKNOWN).to(device)
                    col = HelixCollator(eval_max_nt, "RNA" if mod == "RNA" else "DNA", eval_data_cfg.pad_to_multiple)
                    res["clustering"][stem] = {}
                    for ratio in [None, *CONFIG["sweep_ratios"]]:
                        label = "natural" if ratio is None else f"r{ratio:g}"
                        with compression_knob(raw_model, ratio=ratio):
                            x_te = extract_encoder_embeddings(enc, col, te_s, device, batch_size=emb_bs)
                        res["clustering"][stem][label] = evaluate_clustering(x_te, te_y, seed=seed, include_pca2d=False)
                except Exception as exc:
                    res["clustering"][stem] = {"error": str(exc)}
            _write_json(out_path, res)

    log(f"[{key}] worker finished (HELIX)")


def _make_local_test_sandbox() -> tuple[list[dict], Path]:
    """Build tiny synthetic checkpoint + clustering/regression/structure datasets for CPU smoke test."""
    import numpy as np
    import torch

    from helix.build import build_model
    from helix.config.loader import load_config

    synth_dir = TMP / "diag_synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    def _write_cls(name: str, mod: str, alphabet: str, n: int = 36):
        motifs = ["ACGTACGT", "GGGGCCCC", "ATATATAT"] if mod == "DNA" else ["ACGUACGU", "GGGGCCCC", "AUAUAUAU"]
        rows = []
        for i in range(n):
            lbl = i % 3
            body = "".join(rng.choice(list(alphabet), size=40))
            seq = body[:16] + motifs[lbl] + body[24:]
            split = "train" if i < 24 else "test"
            rows.append(json.dumps({
                "sequence": seq, "modality": mod, "function_label": lbl,
                "record_id": f"{name}_{i}", "meta": {"source_split": split},
            }))
        (synth_dir / f"{name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    _write_cls("synth_dna_cluster", "DNA", "ACGT")
    _write_cls("synth_rna_cluster", "RNA", "ACGU")

    # Synthetic secondary structure JSONL
    srows = []
    for i in range(20):
        seq = "".join(rng.choice(list("ACGU"), size=40))
        struct = [1 if b in "GC" else (2 if b == "A" else 0) for b in seq]
        srows.append(json.dumps({
            "sequence": seq, "modality": "RNA", "structure": struct,
            "record_id": f"struct_{i}", "meta": {"source_split": "train" if i < 14 else "test"},
        }))
    (synth_dir / "synth_secondary_structure.jsonl").write_text("\n".join(srows) + "\n", encoding="utf-8")

    # Synthetic regression JSONs (GC content + motif signal)
    for rname, mod, alpha in (("synth_reg_dna", "DNA", "ACGT"), ("synth_reg_rna", "RNA", "ACGU")):
        def _mk(n):
            seqs, ys = [], []
            for _ in range(n):
                s = "".join(rng.choice(list(alpha), size=48))
                gc = (s.count("G") + s.count("C")) / len(s)
                ys.append(float(2.0 * gc + rng.normal(0, 0.05)))
                seqs.append(s)
            return seqs, ys

        tr_s, tr_y = _mk(32)
        va_s, va_y = _mk(16)
        te_s, te_y = _mk(16)
        (synth_dir / f"{rname}.json").write_text(json.dumps({
            "task": rname, "modality": mod, "hf_id": "synthetic", "revision": "local",
            "train_seqs": tr_s, "train_y": tr_y,
            "val_seqs": va_s, "val_y": va_y,
            "test_seqs": te_s, "test_y": te_y,
        }), encoding="utf-8")

    # Tiny HELIX checkpoint
    cfg = load_config(CODE_DIR / "configs" / "tiny.yaml", overrides={
        "model": {"tokenizer": {"rc_symmetric_dna_only": True, "target_compression": 4.0}},
        "loss": {"per_modality_ratio_loss": True},
    })
    model = build_model(cfg, initialize_motifs=False)
    ckpt = synth_dir / "synth_helix_best.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "train_state": {"step": 10}}, ckpt)

    specs = [
        {"key": "helix_synth", "kind": "helix", "checkpoint_path": str(ckpt)},
        {"key": "cnn", "kind": "cnn"},
    ]
    return specs, synth_dir


def summarize_diagnostics(out_root: Path) -> None:
    summary: dict = {"kernel": KERNEL, "models": {}}
    lines = [f"# HELIX Diagnostics Summary (`{KERNEL}`)", ""]
    for mdir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        mkey = mdir.name
        mdata: dict = {}
        for jpath in sorted(mdir.glob("*.json")):
            mdata[jpath.stem] = json.loads(jpath.read_text(encoding="utf-8"))
        summary["models"][mkey] = mdata
        lines.append(f"## {mkey}")
        if "clustering" in mdata:
            lines.append("| Clustering Task | KMeans ARI | NMI | Sil(cos) | 1-NN Acc | eRank |")
            lines.append("|---|---|---|---|---|---|")
            for t, d in mdata["clustering"].get("tasks", {}).items():
                if "error" in d:
                    continue
                km = d.get("kmeans", {})
                geom = d.get("geometry", {})
                nn1 = d.get("knn1_accuracy", d.get("loo_1nn_accuracy", float("nan")))
                lines.append(
                    f"| {t} | {km.get('ari', float('nan')):.3f} | {km.get('nmi', float('nan')):.3f} "
                    f"| {d.get('silhouette_cosine', float('nan')):.3f} | {nn1:.3f} "
                    f"| {geom.get('effective_rank', float('nan')):.1f} |"
                )
            lines.append("")
        for rsuite in ("regression_probe", "regression_finetune"):
            if rsuite in mdata:
                lines.append(f"| {rsuite} | Spearman | Pearson | R2 | RMSE |")
                lines.append("|---|---|---|---|---|")
                for t, d in mdata[rsuite].get("tasks", {}).items():
                    te = d.get("test") or {}
                    if not te:
                        continue
                    lines.append(
                        f"| {t} | {te.get('spearman', float('nan')):.3f} | {te.get('pearson', float('nan')):.3f} "
                        f"| {te.get('r2', float('nan')):.3f} | {te.get('rmse', float('nan')):.3f} |"
                    )
                lines.append("")
    _write_json(out_root / "summary.json", summary)
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


HF5_SPECS = ["multimolecule>=0.2", "transformers>=5", "peft>=0.10"]
TORCH_STACK = re.compile(r"^(torch|torchvision|torchaudio|triton|pytorch-triton.*|nvidia-.*|cuda-.*)$")
HF5_KEEP = {"multimolecule", "transformers", "tokenizers", "huggingface-hub", "safetensors", "peft", "accelerate"}


def install_hf5_site(site: Path, specs=HF5_SPECS) -> dict:
    """Install transformers>=5 + multimolecule into a target dir without shadowing system torch."""
    from importlib import metadata
    from packaging.requirements import Requirement
    from packaging.version import Version

    canon = lambda name: re.sub(r"[-_.]+", "-", name).lower()  # noqa: E731
    report = site.parent / "hf5_resolve.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "--dry-run", "--ignore-installed",
        "--report", str(report), *specs], timeout=900)
    items = json.loads(report.read_text(encoding="utf-8"))["install"]
    resolved = {canon(i["metadata"]["name"]): i["metadata"]["version"] for i in items}
    needs: dict = {}
    for text in [r for i in items for r in (i["metadata"].get("requires_dist") or [])] + list(specs):
        req = Requirement(text)
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            needs.setdefault(canon(req.name), []).append(req.specifier)

    install = []
    for name, version in sorted(resolved.items()):
        if TORCH_STACK.match(name):
            continue
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = None
        ok = have is not None and all(s.contains(Version(have), prereleases=True) for s in needs.get(name, []))
        if ok and name not in HF5_KEEP:
            continue
        install.append(f"{name}=={version}")
    site.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(site), *install], timeout=1800)
    log(f"hf5 site: installed {len(install)} packages into {site}")
    return {"target": install}


def main() -> None:
    ap = base_parser("HELIX comprehensive clustering, regression, and drawback diagnostics")
    ap.add_argument("--worker-idx", type=int, default=None, help="internal: run one model spec index")
    ap.add_argument("--worker-specs", default=None, help="internal: path to JSON specs file")
    ap.add_argument("--synth-dir", default=None, help="internal: synthetic sandbox dir for local test")
    args = ap.parse_args()
    if args.worker_idx is not None:
        init_env(args, f"{KERNEL_SLUG}_w{args.worker_idx}")
        code = find_code()
        sys.path.insert(0, str(code / "src"))
        specs = json.loads(Path(args.worker_specs).read_text(encoding="utf-8"))
        eval_dir = find_eval_dir()
        synth_dir = Path(args.synth_dir) if args.synth_dir else None
        run_worker_for_model(specs[args.worker_idx], eval_dir, synth_dir, WORK / "diagnostics")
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
        # Install lightweight baseline & HF datasets deps on Kaggle.
        stage("install_deps", lambda: sh(
            [sys.executable, "-m", "pip", "install", "-q", "datasets", "scikit-learn", "transformers<5", "peft", "einops"],
            check=False,
        ))
        needs_mamba = any(m.get("needs_mamba", True) for m in MODELS_SPEC if m.get("kind") in ("helix", "registry"))
        if needs_mamba:
            stage("install_mamba", lambda: REPORT.update(mamba=install_mamba(allow_build=True, build_budget_s=2400)))

    if LOCAL:
        CONFIG.update({
            "finetune_steps": 6,
            "finetune_eval_every": 3,
            "finetune_patience": 2,
            "sweep_ratios": [2.0, 4.0],
            "snp_ratios": [2.0, 4.0],
            "rc_n_seqs": 8,
            "snp_n_seqs": 8,
            "struct_max_tokens": 500,
        })
        specs, synth_dir = _make_local_test_sandbox()
    else:
        specs, synth_dir = list(MODELS_SPEC), None

    out_root = WORK / "diagnostics"
    out_root.mkdir(parents=True, exist_ok=True)
    specs_file = TMP / "diag_specs.json"
    specs_file.write_text(json.dumps(specs, indent=2), encoding="utf-8")

    # Separate hf5 (multimolecule) pip dir if any RNA-FM / RiNALMo model is requested on Kaggle.
    hf5_dir = TMP / "hf5_site"
    if not LOCAL and any(m.get("stack") == "hf5" for m in specs):
        stage("install_hf5", lambda: REPORT.update(hf5=install_hf5_site(hf5_dir)))

    if LOCAL:
        for idx, sp in enumerate(specs):
            run_worker_for_model(sp, None, synth_dir, out_root)
    else:
        import torch

        n_gpus = max(1, torch.cuda.device_count())
        queue = list(enumerate(specs))
        active: list[tuple[int, dict, subprocess.Popen]] = []
        failed = []
        while queue or active:
            while queue and len(active) < n_gpus:
                idx, sp = queue.pop(0)
                busy = {g for g, _, _ in active}
                gpu = next(g for g in range(n_gpus) if g not in busy)
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["HELIX_CODE"] = str(CODE_DIR)
                env["HELIX_BASELINE_CACHE"] = str(TMP / "helix_baselines")
                env["HF_HOME"] = str(TMP / "hf_home")
                env["TOKENIZERS_PARALLELISM"] = "false"
                if sp.get("stack") == "hf5" and hf5_dir.exists():
                    env["PYTHONPATH"] = str(hf5_dir) + os.pathsep + env.get("PYTHONPATH", "")
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker-idx", str(idx), "--worker-specs", str(specs_file),
                ]
                log(f"Launching {sp['key']} on GPU {gpu}")
                active.append((gpu, sp, subprocess.Popen(cmd, env=env)))
            time.sleep(5)
            still = []
            for gpu, sp, proc in active:
                rc = proc.poll()
                if rc is None:
                    still.append((gpu, sp, proc))
                elif rc != 0:
                    log(f"FAILED {sp['key']} (rc={rc})")
                    failed.append(sp["key"])
                else:
                    log(f"OK {sp['key']}")
            active = still
        if failed:
            REPORT["failed_models"] = failed

    summarize_diagnostics(out_root)
    REPORT["models_evaluated"] = [s["key"] for s in specs]
    if REPORT.get("failed_models"):
        log(f"WARNING: diagnostics failed for: {REPORT['failed_models']}")
        if LOCAL:
            raise RuntimeError(f"Diagnostics failed for: {REPORT['failed_models']}")


if __name__ == "__main__":
    run_main(main)
