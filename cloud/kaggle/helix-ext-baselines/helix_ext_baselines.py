#!/usr/bin/env python3
"""Kaggle GPU (T4 x2) external-baseline runner: 2 jobs concurrently, one per GPU.

Template: cloud/make_ext_baseline_jobs.py embeds JOBS (a list of {job_id, model, task, seeds, mode,
est_h, stack, needs_mamba, ...}) between the JOBS markers, because Kaggle script kernels upload only
this file. One job = one (model, task) with all its seeds; it runs
`python -m helix.baselines --model M --data <task>.jsonl --run-name ext_M --seeds ... --skip-existing`
and writes canonical `test` and `test_dedup` records to /kaggle/working/results/runs/ext_<model>/.

Budget guard: a job is started only when its estimate (x1.25) still fits before --stop-after-s
(default STOP_AFTER_S from the JOBS block: 11h15, or less when the generator was given
--stop-after-h) and is killed at that deadline, so the session ends cleanly. When a previous version of this
kernel is attached (kernel_sources contains itself) its results/ and status/ are copied back first;
finished jobs are skipped and finished seeds of a killed job are skipped by --skip-existing.
Install: the [baselines] extras (transformers<5, peft, ...); mamba-ssm only if a caduceus / LDARNet
job is present (cached wheels of the helix-mamba-wheel kernel first, then a release wheel, then a
source build of <= 60 min); the RNA models (multimolecule needs transformers>=5) get a separate pip --target
directory that is put first on PYTHONPATH for those jobs only. A job whose dependency failed to
install is recorded as `skipped` (not an error). Exit code is non-zero if any job failed; a clean
pause at the deadline exits 0 with REPORT["incomplete"] = true (push another version).
`--local-test` (CNN only, tiny scale, no network) runs the same code in a sandbox.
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

# ==== JOBS BEGIN ====
KERNEL_SLUG = "helix-ext-template"
JOBS = []  # [{"job_id", "model", "task", "seeds", "mode", "est_h", "stack", "needs_mamba", ...}]
STOP_AFTER_S = 11.25 * 3600  # default of --stop-after-s; the generator lowers it to fit a GPU quota
# ==== JOBS END ====

S = {}
STATUS = {}
LOCK = threading.Lock()
QUEUE = []
ERRORS = []
DEPS = {"mamba": None, "hf5_site": None}  # filled by install_deps


def locate_inputs():
    ev = [d for d in find_dirs("data/processed") if list((d / "data" / "processed").glob("*.jsonl"))]
    if not ev:
        raise FileNotFoundError("helix-eval-data kernel output not attached")
    S["eval"] = ev[0] / "data" / "processed"


def resolve_task(task):
    """A job's task is a file stem, or a prefix ending in '-' (the Rfam stem carries a content hash)."""
    if task.endswith("-"):
        hits = sorted(S["eval"].glob(f"{task}*.jsonl"))
        hits = [h for h in hits if not h.name.endswith(".removed.jsonl")]
    else:
        hits = [S["eval"] / f"{task}.jsonl"] if (S["eval"] / f"{task}.jsonl").exists() else []
    if not hits:
        raise FileNotFoundError(f"task {task!r} not found under {S['eval']}")
    return hits[0]


def restore_previous():
    """Copy results/ and status/ of a previous version of this kernel back into /kaggle/working."""
    n = 0
    for d in find_dirs("results/runs"):
        if d == WORK or str(d).startswith(str(WORK)):
            continue
        for sub in ("results", "status"):
            src = d / sub
            if src.is_dir():
                log(f"restoring {src} -> {WORK / sub}")
                shutil.copytree(src, WORK / sub, dirs_exist_ok=True)
                n += 1
    REPORT["restored_from_previous"] = bool(n)


def set_status(job_id, **kw):
    with LOCK:
        STATUS.setdefault(job_id, {}).update(kw)
        (WORK / "status").mkdir(exist_ok=True)
        (WORK / "status" / f"{job_id}.json").write_text(json.dumps(STATUS[job_id], indent=2) + "\n")
        REPORT["jobs"] = STATUS
        save_report()


def install_deps(jobs):
    """Optional heavy dependencies, only for the jobs that need them. Failures are recorded, not raised."""
    if LOCAL:
        return
    if any(j.get("needs_mamba") for j in jobs):
        try:
            # Cached helix-mamba-wheel wheels, else a release wheel, else a source build (<= 60 min).
            info = install_mamba(allow_build=True, build_budget_s=3600, keep_wheels=WORK / "wheels")
            REPORT["mamba"] = info
            DEPS["mamba"] = bool(info["ok"])
        except Exception as e:  # noqa: BLE001
            DEPS["mamba"] = False
            REPORT["mamba"] = {"ok": False, "error": str(e)[-300:]}
        if not DEPS["mamba"]:
            log("mamba-ssm install FAILED, mamba jobs will be skipped")
    if any(j.get("stack") == "hf5" for j in jobs):
        site = TMP / "hf5_site"
        try:
            REPORT["hf5_install"] = install_hf5_site(site, HF5_SPECS)
            DEPS["hf5_site"] = str(site)
        except Exception as e:  # noqa: BLE001
            DEPS["hf5_site"] = False
            log(f"multimolecule install FAILED, RNA jobs will be skipped: {str(e)[-300:]}")
    REPORT["deps"] = DEPS
    save_report()


HF5_SPECS = ["multimolecule>=0.2", "transformers>=5", "peft>=0.10"]
# Always taken from the system: the CUDA build of torch and everything compiled against it.
TORCH_STACK = re.compile(r"^(torch|torchvision|torchaudio|triton|pytorch-triton.*|nvidia-.*|cuda-.*)$")
# The Hugging Face stack resolved with transformers>=5 always goes into the target directory.
HF5_KEEP = {"multimolecule", "transformers", "tokenizers", "huggingface-hub", "safetensors", "peft",
            "accelerate"}


def install_hf5_site(site, specs, python=None):
    """Install the transformers>=5 stack into a pip --target directory without shadowing torch.

    `pip install --target` ignores installed packages, so a plain install also puts the newest torch
    (and its CUDA wheels) into the target. On PYTHONPATH that torch shadows the system one, whose
    torchvision then fails to load ("operator torchvision::nms does not exist", ext b04 v1). So:
    resolve the whole set with --dry-run --report, then install with --no-deps only the packages the
    system lacks or cannot satisfy (plus HF5_KEEP). The torch stack always comes from the system.
    """
    from importlib import metadata

    from packaging.requirements import Requirement
    from packaging.version import Version

    python = python or sys.executable
    canon = lambda name: re.sub(r"[-_.]+", "-", name).lower()  # noqa: E731
    report = Path(site).parent / "hf5_resolve.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    sh([python, "-m", "pip", "install", "-q", "--dry-run", "--ignore-installed", "--report", str(report),
        *specs], timeout=900)
    items = json.loads(report.read_text(encoding="utf-8"))["install"]
    resolved = {canon(i["metadata"]["name"]): i["metadata"]["version"] for i in items}
    needs = {}
    for text in [r for i in items for r in (i["metadata"].get("requires_dist") or [])] + list(specs):
        req = Requirement(text)
        if req.marker is None or req.marker.evaluate({"extra": ""}):
            needs.setdefault(canon(req.name), []).append(req.specifier)

    def system_version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    install, system, unsatisfied = [], {}, {}
    for name, version in sorted(resolved.items()):
        have = system_version(name)
        ok = have is not None and all(s.contains(Version(have), prereleases=True) for s in needs.get(name, []))
        if TORCH_STACK.match(name):
            system[name] = have
            if have is not None and not ok:
                unsatisfied[name] = {"system": have, "needs": [str(s) for s in needs.get(name, [])]}
            continue
        if ok and name not in HF5_KEEP:
            system[name] = have
            continue
        install.append(f"{name}=={version}")
    if unsatisfied:
        log(f"WARNING: the system torch stack does not meet the resolved requirements: {unsatisfied}")
    sh([python, "-m", "pip", "install", "-q", "--no-deps", "--target", str(site), *install], timeout=1800)
    leaked = sorted(p.name for p in Path(site).iterdir() if TORCH_STACK.match(canon(p.name.split("-")[0])))
    if leaked:
        raise RuntimeError(f"torch stack leaked into {site}: {leaked}")
    log(f"hf5 site: {len(install)} packages into {site}; {len(system)} taken from the system")
    return {"target": install, "system": system, "unsatisfied": unsatisfied}


def job_env(job, slot):
    env = {"HELIX_BASELINE_CACHE": str(TMP / "helix_baselines"), "HF_HOME": str(TMP / "hf_home"),
           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
    if not LOCAL and not ARGS.no_gpu_pin:
        env["CUDA_VISIBLE_DEVICES"] = str(slot)
    if job.get("stack") == "hf5" and DEPS["hf5_site"]:
        env["PYTHONPATH"] = DEPS["hf5_site"] + os.pathsep + os.environ.get("PYTHONPATH", "")
    return env


def run_job(job, slot):
    jid = job["job_id"]
    if job.get("needs_mamba") and not LOCAL and not DEPS["mamba"]:
        set_status(jid, state="skipped", reason="mamba-ssm not installed")
        return
    if job.get("stack") == "hf5" and not LOCAL and not DEPS["hf5_site"]:
        set_status(jid, state="skipped", reason="multimolecule not installed")
        return
    deadline = T0 + ARGS.stop_after_s
    left = deadline - time.time()
    if left < 1.25 * job["est_h"] * 3600:
        set_status(jid, state="deferred", reason=f"{left / 3600:.2f} h left < 1.25 x {job['est_h']:.2f} h estimate")
        log(f"[{jid}] deferred to the next kernel version")
        return
    path = resolve_task(job["task"])
    set_status(jid, state="running", gpu=slot, started_s=round(elapsed()))
    cmd = [sys.executable, "-m", "helix.baselines", "--model", job["model"], "--data", str(path),
           "--run-name", f"ext_{job['model']}", "--mode", job.get("mode", "full"),
           "--seeds", *map(str, job["seeds"]), "--base-dir", str(BASE_DIR), "--skip-existing",
           *map(str, job.get("extra_args", []))]
    t0 = time.time()
    rc, tail = sh(cmd, cwd=CODE_DIR, env=job_env(job, slot), check=False, timeout=max(60, left - 60), tag=jid)
    timed_out = any("TIMEOUT after" in line for line in tail)
    secs = round(time.time() - t0)
    if rc == 0 and not timed_out:
        set_status(jid, state="done", seconds=secs, gpu=slot, tail=tail[-2:])
    elif timed_out:
        set_status(jid, state="paused", seconds=secs, reason="deadline; finished seeds are kept")
    else:
        set_status(jid, state="failed", seconds=secs, rc=rc, tail=tail[-6:])
        ERRORS.append(f"{jid}: rc={rc}")


def worker(slot):
    while True:
        with LOCK:
            if not QUEUE:
                return
            job = QUEUE.pop(0)
        try:
            run_job(job, slot)
        except Exception as e:  # noqa: BLE001
            ERRORS.append(f"{job['job_id']}: {e}")
            log(f"[{job['job_id']}] FAILED: {e}")
            set_status(job["job_id"], state="failed", error=str(e)[-500:])


def local_jobs():
    """Local test: CNN only, two tiny tasks from already-prepared local jsonl files, tiny scale."""
    src = Path(ARGS.local_data or Path(sys.argv[0]).resolve().parents[3] / "helix_model" / "data" / "processed")
    dst = INPUT / "helix-eval-data" / "data" / "processed"
    dst.mkdir(parents=True, exist_ok=True)
    jobs = []
    for stem in ("gue__mouse_3", "genomic_benchmarks__dummy_mouse_enhancers_ensembl"):
        lines = (src / f"{stem}.jsonl").read_text(encoding="utf-8").splitlines()
        step = max(1, len(lines) // 400)  # every k-th row keeps every split and class (files are ordered)
        (dst / f"{stem}.jsonl").write_text("\n".join(lines[::step]) + "\n", encoding="utf-8")
        jobs.append({"job_id": f"cnn__{stem}", "model": "cnn", "task": stem, "seeds": [0, 1], "mode": "full",
                     "est_h": 0.01, "stack": "torch", "needs_mamba": False,
                     "extra_args": ["--max-steps", "6", "--eval-every", "3", "--patience", "2", "--batch-size", "16",
                                    "--grid-lr", "1e-3", "--grid-dropout", "0.1", "0.3", "--device", "cpu"]})
    if ARGS.local_prev:  # simulate "previous version of this kernel attached as input"
        shutil.copytree(Path(ARGS.local_prev) / "working", INPUT / KERNEL_SLUG, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".stages", "*.json.tmp"))
    return jobs


def read_status(job_id):
    path = WORK / "status" / f"{job_id}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    jobs = local_jobs() if LOCAL else JOBS
    if ARGS.jobs:
        jobs = json.loads(Path(ARGS.jobs).read_text())
    if not jobs:
        raise RuntimeError("no jobs embedded (use cloud/make_ext_baseline_jobs.py) and no --jobs given")
    code = find_code()
    stage("install", lambda: install_package(code, extras="" if LOCAL else "[baselines]"), done_check=lambda: False)
    install_deps(jobs)
    locate_inputs()
    restore_previous()
    n_slots = 2
    if not LOCAL:
        _, out = sh("nvidia-smi -L", check=False)
        n_gpu = sum(1 for line in out if line.startswith("GPU "))
        REPORT["gpus_visible"] = n_gpu
        if n_gpu < 1:
            raise RuntimeError("no GPU visible: set enable_gpu / --accelerator NvidiaTeslaT4")
        n_slots = min(int(ARGS.gpus), n_gpu)
    REPORT["n_jobs"] = len(jobs)
    REPORT["stop_after_s"] = ARGS.stop_after_s
    for job in jobs:
        prior = read_status(job["job_id"])
        if prior.get("state") == "done":
            STATUS[job["job_id"]] = prior
            log(f"[{job['job_id']}] already done in a previous version, skipping")
            continue
        QUEUE.append(job)
    threads = [threading.Thread(target=worker, args=(slot,)) for slot in range(n_slots)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    states = {k: v.get("state") for k, v in STATUS.items()}
    REPORT["final_states"] = states
    REPORT["incomplete"] = any(s in ("paused", "deferred", "running") for s in states.values())
    counts = {s: list(states.values()).count(s) for s in set(states.values())}
    log(f"final states: {counts}")
    if REPORT["incomplete"]:
        log("INCOMPLETE: push another version of this kernel (it resumes from its own output)")
    if ERRORS:
        raise RuntimeError("; ".join(ERRORS))


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--jobs", default=None, help="jobs.json (override the embedded list)")
    ap.add_argument("--stop-after-s", type=float, default=STOP_AFTER_S)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--no-gpu-pin", action="store_true")
    ap.add_argument("--local-data", default=None, help="local test: directory of prepared jsonl tasks")
    ap.add_argument("--local-prev", default=None, help="local test: sandbox root of a previous run (resume)")
    ARGS = ap.parse_args()
    init_env(ARGS, "helix_ext_baselines")
    run_main(main)
