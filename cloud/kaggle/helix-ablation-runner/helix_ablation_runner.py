#!/usr/bin/env python3
"""Kaggle GPU (T4 x2) ablation runner: 2 trainings concurrently, one per GPU.

Template: cloud/make_ablation_runs.py embeds RUNS (a list of {run_id, config, config_yaml,...}, the
content of runs.json) between the RUNS markers, because Kaggle script kernels upload only this file.

Per run: train in chunks (`train --until-step N [--resume]`) so the session stops cleanly at
11h15; checkpoints go to /kaggle/working/checkpoints. When a previous version of this kernel is
attached (kernel_sources contains itself) its checkpoints/ and results/ are copied back first
and training resumes. mamba-ssm comes from the cached wheels of the helix-mamba-wheel kernel
(kernel_sources) when their tags match, else a release wheel, else a source build (<= 100 min, the
built wheels are kept in /kaggle/working/wheels); the log says whether the fused scan is active and
every train log row records `ssm_fused`. After training finishes: validate; benchmark (probe mode, seed 0) on the
EVAL_TASKS panel of the eval-data kernel (validation split if the task has one, else test);
compression-sweep (thresholds 0.3-0.7) on 4 tasks for full / no_rc_sym_router only;
motif-export. Results stay in /kaggle/working/results/runs/<run_id>/ (canonical/, predictions/, ...).
Exit code is non-zero if any run failed; a clean pause at the deadline exits 0.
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
import threading

# ==== RUNS BEGIN ====
KERNEL_SLUG = "helix-abl-template"
RUNS = []  # [{"run_id": ..., "config": "<file>.yaml", "config_yaml": "<yaml text>", ...}]
# ==== RUNS END ====

CORPUS = "joint_dna_rna_pretrain_v1_decontam_abl1g"
BEACON_TASKS = ["noncoding_rna_family"]  # secondary_structure has no scorer in `helix benchmark`
# Probe-benchmark panel per run (stems of data/processed/<stem>.jsonl). All 38 scorable sets are
# ~650 M tokens per run, i.e. ~1.8 h on a T4 at an assumed ~100 k tokens/s forward (not measured; the
# probe kernel's `benchmarks` timings give the real number), far above the ~30 min target. This panel is
# ~134 M tokens (~32 min incl. ~30 s process start per task): the 4 sweep tasks' neighbours, every GUE
# family (histone, TF, mouse, promoter, splice), 3 Genomic Benchmarks, BEACON ncRNA family, Rfam and 4 NT tasks.
# Left out: virus_covid (91 M tokens), the large Genomic Benchmarks sets, near-duplicate prom_300_*,
# prom_core_notata, 8 of 10 histone marks, 3 of 5 human_tf and 3 of 5 mouse tasks. EVAL_TASKS = None
# runs everything present.
EVAL_TASKS = [
    "gue__emp_H3", "gue__emp_H4", "gue__human_tf_0", "gue__human_tf_4", "gue__mouse_0", "gue__mouse_3",
    "gue__prom_core_all", "gue__prom_core_tata", "gue__splice_reconstructed",
    "genomic_benchmarks__human_nontata_promoters", "genomic_benchmarks__human_enhancers_cohn",
    "genomic_benchmarks__dummy_mouse_enhancers_ensembl", "beacon__noncoding_rna_family", "rfam__multi-",
    "nt__promoter_all", "nt__enhancers", "nt__splice_sites_all", "nt__H3K4me3",
]  # "rfam__multi-" is a prefix (the stem carries a content hash)
# The last four are one Nucleotide Transformer task per family (promoter, enhancer, splice, histone;
# 61 M tokens more: 31.6 k x 300, 33 k x 400, 33 k x 600 and 18.2 k x 1000 bases, the smallest histone set).
# NT has no validation split, so like the Genomic Benchmarks sets they are scored on the official test split.
# Compression-sweep tasks and conditions (everything else skips the sweep).
SWEEP_TASKS = ["gue__prom_core_all", "gue__splice_reconstructed",
               "genomic_benchmarks__human_nontata_promoters", "beacon__noncoding_rna_family"]
SWEEP_THRESHOLDS = ["0.3", "0.4", "0.5", "0.6", "0.7"]
SWEEP_CONDITIONS = {"full", "no_rc_sym_router"}  # keep in sync with make_ablation_runs.py
S = {}
STATUS = {}
LOCK = threading.Lock()


def locate_inputs():
    abl = find_dirs(f"data/processed/{CORPUS}.jsonl")
    if not abl:
        raise FileNotFoundError("helix-corpus kernel output not attached")
    S["abl"] = abl[0] / "data" / "processed" / f"{CORPUS}.jsonl"
    ev = [d for d in find_dirs("data/processed") if list((d / "data" / "processed").glob("gue__*.jsonl"))]
    if not ev:
        raise FileNotFoundError("helix-eval-data kernel output not attached")
    S["eval"] = ev[0] / "data"


def restore_previous():
    """Copy checkpoints/ and results/ of a previous version of this kernel back into /kaggle/working."""
    n = 0
    for d in find_dirs("checkpoints"):
        if d == WORK or str(d).startswith(str(WORK)):
            continue
        for sub in ("checkpoints", "results", "status"):
            src = d / sub
            if src.is_dir():
                log(f"restoring {src} -> {WORK / sub}")
                shutil.copytree(src, WORK / sub, dirs_exist_ok=True)
                n += 1
    REPORT["restored_from_previous"] = bool(n)


def cfg_value(path, *keys, default=None):
    import yaml

    d = yaml.safe_load(Path(path).read_text())
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return default if d is None else d


def ckpt_step(run_id):
    latest = WORK / "checkpoints" / run_id / "latest.pt"
    if not latest.exists():
        return 0
    code = ("import sys,torch;p=torch.load(sys.argv[1],map_location='cpu',weights_only=False);"
            "print('STEP',p['train_state']['step'])")
    _, out = sh([sys.executable, "-c", code, str(latest)], tail=3)
    return int(next(l for l in out if l.startswith("STEP")).split()[1])


def set_status(run_id, **kw):
    with LOCK:
        STATUS.setdefault(run_id, {}).update(kw)
        (WORK / "status").mkdir(exist_ok=True)
        (WORK / "status" / f"{run_id}.json").write_text(json.dumps(STATUS[run_id], indent=2) + "\n")
        REPORT["runs"] = STATUS
        save_report()


def gpu_env(slot):
    return {} if LOCAL or ARGS.no_gpu_pin else {"CUDA_VISIBLE_DEVICES": str(slot)}


def train_run(run, slot, cfg_path):
    rid = run["run_id"]
    total = int(cfg_value(cfg_path, "train", "max_steps"))
    ck_every = int(cfg_value(cfg_path, "train", "ckpt_every", default=500))
    deadline = T0 + ARGS.stop_after_s
    step = ckpt_step(rid)
    set_status(rid, state="training", step=step, total_steps=total, gpu=slot)
    sps = None  # measured seconds per step
    while step < total:
        remaining_s = deadline - time.time() - 90
        if sps is None:
            n = min(total - step, ARGS.calibration_steps)
        else:
            fit = int(remaining_s / (sps * 1.1))
            n = min(total - step, ARGS.chunk_steps, fit)
            if n < total - step:  # not the final chunk: land on a checkpoint boundary
                n = n // ck_every * ck_every
        if remaining_s <= 0 or (sps is not None and n < min(ck_every, total - step)):
            log(f"[{rid}] deadline reached at step {step}/{total}: pausing cleanly")
            set_status(rid, state="paused", step=step)
            return False
        target = step + n
        t0 = time.time()
        args = ["train", "--config", str(cfg_path), "--data", str(S["abl"]), "--run-name", rid,
                "--until-step", str(target)]
        if (WORK / "checkpoints" / rid / "latest.pt").exists():
            args.append("--resume")
        _, out = helix(*args, env=gpu_env(slot), tag=rid)
        step = ckpt_step(rid)
        if step < target and step < total:
            raise RuntimeError(f"{rid}: training stopped early at step {step} (target {target}); "
                               "early stopping or a crash? see log")
        dt = time.time() - t0
        sps = dt / max(1, n)  # includes process start-up; conservative
        set_status(rid, state="training", step=step, last_chunk_s=round(dt), s_per_step_incl_startup=round(sps, 3))
    set_status(rid, state="trained", step=step)
    return True


def eval_tasks():
    """(dataset, task, file, split) for every eval set present, validation split if it exists."""
    files = sorted((S["eval"] / "processed").glob("*.jsonl"))
    out = []
    for f in files:
        stem = f.stem
        ds = stem.split("__")[0]
        if ds == "beacon" and stem.split("__", 1)[1] not in BEACON_TASKS:
            continue
        if ds not in ("gue", "genomic_benchmarks", "beacon", "rfam", "nt"):
            continue
        if EVAL_TASKS is not None and not LOCAL and not any(stem == t or (t.endswith("-") and stem.startswith(t))
                                                           for t in EVAL_TASKS):
            continue
        man = S["eval"] / "manifests" / f"{stem}.json"
        parts = (json.loads(man.read_text()).get("split_stats") or {}).get("source_partitions") or {}
        split = "validation" if ("validation" in parts or "dev" in parts) else "test"
        out.append((ds, stem, f, split))
    return out


def eval_run(run, slot, cfg_path):
    rid = run["run_id"]
    canon = WORK / "results" / "runs" / rid / "canonical"
    env = gpu_env(slot)
    eval_deadline = T0 + ARGS.eval_deadline_s
    set_status(rid, state="evaluating")
    if not (canon / "validation.json").exists():
        helix("validate", "--config", str(cfg_path), "--run-name", rid, "--data", str(S["abl"]), env=env, tag=rid)
    done = failed = 0
    tasks = eval_tasks()
    for ds, stem, f, split in tasks:
        name = f"benchmark_full_probe_{split}_seed0"
        # The CLI prefixes result names with the task (<stem>__benchmark_full_probe_<split>_seed0.json),
        # so tasks no longer overwrite each other. The marker keeps the eval phase resumable.
        marker = WORK / "results" / "runs" / rid / "bench_done" / f"{stem}.json"
        if marker.exists():
            done += 1
            continue
        if time.time() > eval_deadline:
            log(f"[{rid}] eval deadline reached; remaining tasks run in the next version")
            set_status(rid, state="eval_paused", tasks_done=done)
            return False
        t0 = time.time()
        try:
            # --test-protocol both: the official split plus <split>_dedup (rows whose sequence is in train
            # removed), scored from one probe fit. The dedup result is skipped when no row survives.
            helix("benchmark", "--config", str(cfg_path), "--run-name", rid, "--data", str(f), "--mode", "probe",
                  "--split", split, "--seeds", "0", "--task", stem, "--test-protocol", "both",
                  env=env, tag=rid)
            res = WORK / "results" / "runs" / rid / "canonical" / f"{stem}__{name}.json"
            if not res.exists():
                raise FileNotFoundError(f"expected canonical result {res.name} is missing")
        except Exception as e:  # noqa: BLE001
            failed += 1
            log(f"[{rid}] benchmark {stem} FAILED: {str(e)[-300:]}")
            set_status(rid, state="evaluating", last_error=f"{stem}: {str(e)[-200:]}", tasks_failed=failed)
            continue
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(json.dumps({"split": split, "seconds": round(time.time() - t0, 1)}))
        done += 1
        set_status(rid, state="evaluating", tasks_done=done, tasks_failed=failed)
    # compression sweep (only the conditions listed in SWEEP_CONDITIONS)
    if run["condition"] in SWEEP_CONDITIONS:
        by_stem = {stem: (f, split) for _, stem, f, split in tasks}
        sweep = [t for t in SWEEP_TASKS if t in by_stem]
        if LOCAL and not sweep:
            sweep = list(by_stem)[:1]
        for stem in sweep:
            f, split = by_stem[stem]
            marker = WORK / "results" / "runs" / rid / "bench_done" / f"sweep__{stem}.json"
            if marker.exists():
                continue
            if time.time() > eval_deadline:
                log(f"[{rid}] eval deadline reached; remaining sweep tasks run in the next version")
                set_status(rid, state="eval_paused", tasks_done=done)
                return False
            t0 = time.time()
            ths = ["0.4", "0.6"] if LOCAL else SWEEP_THRESHOLDS
            try:
                helix("compression-sweep", "--config", str(cfg_path), "--run-name", rid, "--data", str(f),
                      "--task", stem, "--mode", "probe", "--split", split, "--seeds", "0",
                      "--test-protocol", "both", "--thresholds", *ths, env=env, tag=rid)
            except Exception as e:  # noqa: BLE001
                failed += 1
                log(f"[{rid}] compression-sweep {stem} FAILED: {str(e)[-300:]}")
                set_status(rid, state="evaluating", last_error=f"sweep {stem}: {str(e)[-200:]}", tasks_failed=failed)
                continue
            marker.write_text(json.dumps({"split": split, "seconds": round(time.time() - t0, 1)}))
            set_status(rid, state="evaluating", tasks_done=done, tasks_failed=failed)
    # motif export (PWM bank, seqlets, MEME) from the best checkpoint
    if not (WORK / "results" / "runs" / rid / "bench_done" / "motif_export.json").exists():
        (WORK / "results" / "runs" / rid / "bench_done").mkdir(parents=True, exist_ok=True)
        try:
            helix("motif-export", "--config", str(cfg_path), "--run-name", rid, "--data", str(S["abl"]),
                  env=env, tag=rid)
            (WORK / "results" / "runs" / rid / "bench_done" / "motif_export.json").write_text("{}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            log(f"[{rid}] motif-export FAILED: {str(e)[-300:]}")
            set_status(rid, state="evaluating", last_error=f"motif-export: {str(e)[-200:]}", tasks_failed=failed)
    set_status(rid, state="complete" if not failed else "complete_with_failures", tasks_done=done,
               tasks_failed=failed)
    if failed:
        raise RuntimeError(f"{rid}: {failed} evaluation step(s) failed")
    return True


def prune_checkpoints(rid):
    d = WORK / "checkpoints" / rid
    for f in d.glob("step_*.pt"):
        f.unlink()


def worker(slot, runs, errors):
    for run in runs:
        rid = run["run_id"]
        try:
            cfg_path = WORK / "configs" / (Path(run["config"]).name)
            if run.get("config_yaml"):
                cfg_path.parent.mkdir(exist_ok=True)
                cfg_path.write_text(run["config_yaml"])
            elif not cfg_path.exists():
                raise FileNotFoundError(f"{cfg_path}: runs entry has no config_yaml")
            if train_run(run, slot, cfg_path):
                if eval_run(run, slot, cfg_path):
                    prune_checkpoints(rid)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rid}: {e}")
            log(f"[{rid}] FAILED: {e}")
            set_status(rid, state="failed", error=str(e)[-500:])


def local_inputs():
    """Local test: stage earlier --local-test outputs as the kernel inputs."""
    for src, name in ((ARGS.local_corpus, "helix-corpus"), (ARGS.local_eval, "helix-eval-data")):
        if not src:
            raise SystemExit("--local-test needs --local-corpus and --local-eval")
        shutil.copytree(Path(src) / "working" / "data", INPUT / name / "data", dirs_exist_ok=True)
    if ARGS.local_prev:  # simulate "previous version of this kernel attached as input"
        shutil.copytree(Path(ARGS.local_prev) / "working", INPUT / KERNEL_SLUG, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".stages", "*.json.tmp"))


def main():
    runs = RUNS
    if LOCAL:
        local_inputs()
    if ARGS.runs:
        runs = json.loads(Path(ARGS.runs).read_text())
    if not runs:
        raise RuntimeError("no runs embedded (use cloud/make_ablation_runs.py) and no --runs given")
    code = find_code()
    stage("install", lambda: install_package(code), done_check=lambda: False)
    stage("mamba", lambda: REPORT.update(mamba=install_mamba(
        allow_build=True, build_budget_s=ARGS.mamba_build_min * 60, keep_wheels=WORK / "wheels")),
        done_check=lambda: False)
    REPORT["fused_path_active"] = bool(REPORT.get("mamba", {}).get("ok"))
    locate_inputs()
    restore_previous()
    n_slots = 1 if LOCAL else max(1, int(ARGS.gpus or 2))
    if LOCAL:
        n_slots = 2
    else:
        _, out = sh("nvidia-smi -L", check=False)
        n_gpu = sum(1 for l in out if l.startswith("GPU "))
        REPORT["gpus_visible"] = n_gpu
        if n_gpu < 1:
            raise RuntimeError("no GPU visible: set enable_gpu / --accelerator NvidiaTeslaT4")
        n_slots = min(n_slots, n_gpu)
    REPORT["n_runs"] = len(runs)
    REPORT["stop_after_s"] = ARGS.stop_after_s
    assign = [[] for _ in range(n_slots)]
    for i, r in enumerate(runs):
        assign[i % n_slots].append(r)
    errors = []
    ths = [threading.Thread(target=worker, args=(slot, rs, errors)) for slot, rs in enumerate(assign) if rs]
    [t.start() for t in ths]
    [t.join() for t in ths]
    states = {k: v.get("state") for k, v in STATUS.items()}
    REPORT["final_states"] = states
    REPORT["incomplete"] = any(s in ("paused", "eval_paused", "training", "evaluating") for s in states.values())
    log(f"final states: {states}")
    if REPORT["incomplete"]:
        log("INCOMPLETE: push another version of this kernel (it resumes from its own output)")
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--runs", default=None, help="runs.json (local test); normally embedded")
    ap.add_argument("--stop-after-s", type=float, default=11.25 * 3600)
    ap.add_argument("--eval-deadline-s", type=float, default=11.65 * 3600)
    ap.add_argument("--chunk-steps", type=int, default=2500)
    ap.add_argument("--calibration-steps", type=int, default=500)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--no-gpu-pin", action="store_true")
    ap.add_argument("--mamba-build-min", type=float, default=100,
                    help="source-build budget when no cached or release mamba-ssm wheel matches")
    ap.add_argument("--local-corpus", default=None)
    ap.add_argument("--local-eval", default=None)
    ap.add_argument("--local-prev", default=None, help="local test: sandbox root of a previous run (resume)")
    ARGS = ap.parse_args()
    init_env(ARGS, "helix_ablation_runner")
    run_main(main)
