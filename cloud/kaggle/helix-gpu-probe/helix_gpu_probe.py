#!/usr/bin/env python3
"""Kaggle GPU (T4 x2) kernel: P2 probe, version 2.

install package -> mamba-ssm/causal-conv1d from the cached wheels of the helix-mamba-wheel kernel
(dataset helix-mamba-wheels; else a matching GitHub release wheel; never a source build) ->
`helix env` -> `dtype: auto` resolution -> THROUGHPUT FIRST: t4_ablation with the new
defaults (batch 32 x 1, no activation checkpointing, fused views, 4 workers) at L=1024 for 40 steps,
fused route then portable scan, with per-phase timing (data / forward main+views / loss / backward /
optimizer, from metrics.jsonl) -> tok_single_base at L=1024, 20 steps (no compression, the most
expensive ablation) -> a100_final shapes at L=4096, batch 2, 10 steps -> recommendation -> fused vs
portable mixer agreement -> one-scan micro-benchmark (fused vs portable chunked vs SSD) ->
RC-symmetric-router on/off (20 steps each) -> both GPUs concurrently (30 steps) -> 200-step real-data
run + validate -> quick benchmark probes -> compression-sweep smoke.

The probe ran once (Oct 2026) to size t4_ablation. "a100_final" in its report names the final-run
shape, now the g4_final config (A100 dropped; the L=4096 probe forces checkpointing on as before).

probe_report.json is rewritten after every stage and every sub-probe, so a kernel killed by the time
limit still leaves its results. A probe that fails (e.g. CUDA OOM without checkpointing) is recorded
and retried once with activation checkpointing (key + "_ckpt"). No pytest on the GPU (it runs locally).

GPU-time budget: <= 60 min (BUDGET_MIN); optional stages are skipped when too little is left (listed in
budget_skipped). Push with a hard cap: `kaggle kernels push -p ... --accelerator NvidiaTeslaT4 -t 4200`.

Inputs: datasets <user>/helix-code + <user>/helix-mamba-wheels, kernels <user>/helix-corpus and
<user>/helix-eval-data. `--local-test`: tiny profile on CPU, no network/GPU steps, tiny inputs.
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
import statistics
import threading

CORPUS = "joint_dna_rna_pretrain_v1_decontam_abl1g"
GUE_PROBE = ["prom_core_all", "splice_reconstructed", "emp_H3"]
GB_PROBE = ["human_nontata_promoters"]
BUDGET_MIN = 60  # GPU-time budget of the whole kernel (minutes)
SOFT = []  # failures that do not stop the probe but make the kernel exit non-zero
PR = {"version": 2, "probes": {}}  # probe_report.json content
S = {}  # run state: data paths


def budget_left_min():
    return BUDGET_MIN - elapsed() / 60


def affordable(name, need_min):
    """True when `need_min` fits in the remaining budget; otherwise record the skip."""
    if LOCAL or budget_left_min() >= need_min:
        return True
    PR.setdefault("budget_skipped", []).append({"stage": name, "need_min": need_min,
                                                "left_min": round(budget_left_min(), 1)})
    SOFT.append(f"stage {name} skipped: {budget_left_min():.0f} min of budget left, needs ~{need_min}")
    return False


def cfgname(name):
    return "tiny" if LOCAL else name


def write_probe_report():
    """probe_report.json, rewritten atomically after every stage (and every sub-probe)."""
    PR["soft_failures"] = SOFT
    PR["bundle_sha256"] = REPORT.get("bundle_sha256")
    PR["elapsed_min"] = round(elapsed() / 60, 1)
    PR["budget_left_min"] = round(budget_left_min(), 1)
    PR["stages"] = REPORT.get("stages", {})
    path = WORK / "probe_report.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(PR, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def pstage(name, fn, need_min=None, essential=False):
    """stage() + probe_report.json after it. Optional stages are skipped when `need_min` does not
    fit the budget, and their failures are recorded instead of stopping the probe."""
    if need_min is not None and not affordable(name, need_min):
        write_probe_report()
        return
    try:
        stage(name, fn, done_check=lambda: False)
    except Exception as e:  # noqa: BLE001
        if essential:
            raise
        SOFT.append(f"stage {name} failed: {type(e).__name__}: {str(e)[-300:]}")
    finally:
        write_probe_report()


# ------------------------------------------------------------------------- mamba
def setup_mamba():
    """Cached wheel (dataset helix-mamba-wheels) first, then a release wheel; no source build."""
    # No source build here: v2 spent 53 of its 60 min building (the build timeout is only checked
    # between output lines) and measured nothing. Wheels come from the helix-mamba-wheels dataset.
    info = install_mamba(allow_build=False, keep_wheels=WORK / "wheels")
    PR["mamba"] = info
    PR["fused_path_active"] = bool(info.get("ok"))
    if not LOCAL and not info.get("ok"):
        SOFT.append("fused selective scan unavailable: probes ran the portable scan only "
                    f"(tags {info.get('tags')}; attach the helix-mamba-wheels dataset)")


def run_agreement():
    if LOCAL or not PR.get("mamba", {}).get("ok"):
        PR["agreement"] = {"status": "skipped", "reason": "local test" if LOCAL else "mamba-ssm unavailable"}
        return
    PR["agreement"] = mixer_agreement("t4_ablation")
    if not PR["agreement"].get("pass"):
        SOFT.append(f"fused vs portable mixer mismatch: {PR['agreement']}")


SCAN_BENCH = r'''
import json, sys, time
import torch
import torch.nn.functional as F
from helix.model.ssm import selective_scan
dev = "cuda" if torch.cuda.is_available() else "cpu"
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    selective_scan_fn = None
D, N = 512, 16
shapes = [(64, 176), (64, 1024)] if dev == "cuda" else [(2, 64)]  # 32 rows x 2 BiMamba directions
res = {}
for rows, length in shapes:
    g = torch.Generator(device=dev).manual_seed(0)
    u = torch.randn(rows, length, D, device=dev, generator=g)
    delta = F.softplus(torch.randn(rows, length, D, device=dev, generator=g) - 3)
    A = -torch.arange(1, N + 1.0, device=dev).repeat(D, 1)
    Bm, Cm = (torch.randn(rows, length, N, device=dev, generator=g) for _ in range(2))
    Dv = torch.ones(D, device=dev)
    routes = {"portable_chunked": ("chunked", True), "portable_ssd": ("ssd", True),
              "portable_chunked_autograd": ("chunked", False)}
    out = {}
    for name in ([*routes, "fused_fp16"] if selective_scan_fn else list(routes)):
        try:
            x = u.clone().requires_grad_(True)
            def call():
                if name == "fused_fp16":
                    h = x.half().transpose(1, 2).contiguous()
                    y = selective_scan_fn(h, delta.half().transpose(1, 2).contiguous(), A,
                                          Bm.half().transpose(1, 2).contiguous(),
                                          Cm.half().transpose(1, 2).contiguous(), Dv)
                    return y.transpose(1, 2)
                method, bounded = routes[name]
                return selective_scan(x, delta, A, Bm, Cm, Dv, method=method, memory_bounded=bounded)
            call().float().sum().backward()  # warm-up
            if dev == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated() if dev == "cuda" else 0
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                call().float().sum().backward()
                if dev == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            peak = (torch.cuda.max_memory_allocated() - base) / 2**20 if dev == "cuda" else None
            out[name] = {"fwd_bwd_ms": round(min(times) * 1e3, 2), "peak_mb": peak}
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"[-300:]}
            if dev == "cuda":
                torch.cuda.empty_cache()
    res[f"rows{rows}_M{length}"] = out
print("SCANBENCH_JSON " + json.dumps(res))
'''


def run_scan_bench():
    """One SSM scan call, forward + backward, per route: the fused kernel (fp16), the portable
    chunked and SSD scans (memory-bounded, as trained without checkpointing) and the chunked scan
    with plain autograd. Picks the portable default for the T4 from data."""
    path = TMP / "scan_bench.py"
    path.write_text(SCAN_BENCH)
    rc, out = sh([sys.executable, str(path)], cwd=CODE_DIR, check=False, tail=6, timeout=900)
    line = next((l for l in out if l.startswith("SCANBENCH_JSON ")), None)
    PR["scan_bench"] = json.loads(line[len("SCANBENCH_JSON "):]) if line else {"error": out[-5:]}


DTYPE_SNIPPET = r'''
import json, sys, torch
from helix.config.loader import load_config
from helix.utils.env import resolve_dtype, autocast_dtype
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = {"device": str(dev), "capability": list(torch.cuda.get_device_capability(0)) if dev.type == "cuda" else None,
       "auto_resolves_to": str(resolve_dtype(dev, "auto")), "auto_autocast": str(autocast_dtype(dev, "auto")),
       "configs": {}}
for name in sys.argv[1:]:
    c = load_config(name)
    out["configs"][name] = {"dtype": c.dtype, "resolved": str(resolve_dtype(dev, c.dtype)),
                            "autocast": str(autocast_dtype(dev, c.dtype))}
print("DTYPE_JSON " + json.dumps(out))
'''


def record_dtype():
    path = TMP / "dtype_res.py"
    path.write_text(DTYPE_SNIPPET)
    names = ["tiny"] if LOCAL else ["t4_ablation", "g4_final"]
    rc, out = sh([sys.executable, str(path), *names], cwd=CODE_DIR, check=False, tail=10)
    line = next((l for l in out if l.startswith("DTYPE_JSON ")), None)
    PR["dtype_resolution"] = json.loads(line[len("DTYPE_JSON "):]) if line else {"error": out[-5:]}
    log("dtype resolution: " + json.dumps(PR["dtype_resolution"]))
    d = PR["dtype_resolution"]
    if not LOCAL and d.get("auto_resolves_to") != "torch.float16":
        SOFT.append(f"dtype auto resolved to {d.get('auto_resolves_to')} on the T4 (expected torch.float16)")


# ------------------------------------------------------------------------ probes
def write_cfg(tag, base, body):
    """Derived profile `tag` next to the shipped profiles in the writable bundle copy."""
    import yaml

    spec = {"extends": base, "profile": tag, **body}
    (CODE_DIR / "configs" / f"{tag}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return tag


def read_metrics(run_name):
    path = BASE_DIR / "results" / "runs" / run_name / "metrics.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("phase") == "train"]


def summarize(run_name):
    rows = read_metrics(run_name)
    sps = []
    for a, b in zip(rows[1:], rows[2:]):  # drop the first interval (cuda/mamba warm-up)
        if b["step"] > a["step"]:
            sps.append((b["time"] - a["time"]) / (b["step"] - a["step"]))
    if not sps and len(rows) >= 2:
        a, b = rows[0], rows[-1]
        sps = [(b["time"] - a["time"]) / max(1, b["step"] - a["step"])]
    if not sps:
        raise RuntimeError(f"{run_name}: too few log rows ({len(rows)}) to time")
    tps = [r["tokens_per_s"] for r in rows[1:] if "tokens_per_s" in r] or [0.0]
    timed = rows[1:] or rows  # per-phase times of the log steps (synchronised), warm-up dropped
    phases = sorted({k for r in timed for k in r if k.startswith("time_")})
    return {
        "s_per_step": statistics.median(sps), "tokens_per_s": statistics.median(tps),
        "peak_vram_gb": max([r.get("vram_gb", 0.0) for r in rows] or [0.0]), "n_log_rows": len(rows),
        "phase_s_median": {k[5:-2]: statistics.median(r[k] for r in timed if k in r) for k in phases},
        "ssm_fused": rows[-1].get("ssm_fused"),
        "compression_ratio": [round(r.get("compression_ratio", 0.0), 2) for r in rows],
        "s_per_step_by_interval": [round(x, 3) for x in sps],
    }


def train_cmd(tag, steps, data, extra=()):
    return ["train", "--config", tag, "--data", str(data), "--run-name", tag, "--steps", str(steps), *extra]


def probe(tag, base, steps, body, data, gpu=None, timeout_min=15):
    # ~8 log rows per probe; log steps are the timed (synchronised) ones.
    body = {**body, "train": {"log_every": max(2, steps // 8), "eval_every": 10_000_000,
                              "ckpt_every": 10_000_000, **body.get("train", {})}}
    write_cfg(tag, base, body)
    env = {"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else None
    t0 = time.time()
    rc, out = helix(*train_cmd(tag, steps, data), env=env, check=False,
                    timeout=None if LOCAL else timeout_min * 60)
    if rc != 0:
        oom = any("OutOfMemoryError" in l or "CUDA out of memory" in l for l in out)
        raise RuntimeError(("CUDA OOM: " if oom else f"train rc={rc}: ") + " | ".join(out[-3:])[-400:])
    stats = summarize(tag)
    stats.update(steps=steps, wall_s=round(time.time() - t0, 1))
    log(f"probe {tag}: s/step {stats['s_per_step']:.3f} tokens/s {stats['tokens_per_s']:.0f} "
        f"vram {stats['peak_vram_gb']:.2f} GB fused={stats['ssm_fused']} phases={stats['phase_s_median']}")
    return stats


def timed_probe(key, tag, base, steps, body, need_min, timeout_min=15):
    """One probe into PR["probes"][key]; on failure (e.g. OOM without activation checkpointing)
    the error is recorded and the probe is retried once with checkpointing on (key + "_ckpt")."""
    P = PR["probes"]
    if not affordable(key, need_min):
        return None
    try:
        P[key] = probe(tag, base, steps, body, S["slice"], gpu=None if LOCAL else 0, timeout_min=timeout_min)
    except Exception as e:  # noqa: BLE001
        P[key] = {"error": str(e)[-500:]}
        SOFT.append(f"probe {key} failed: {str(e)[-200:]}")
        if affordable(f"{key}_ckpt", need_min):
            ck = {**body, "train": {**body.get("train", {}), "activation_checkpointing": True}}
            try:
                P[f"{key}_ckpt"] = probe(f"{tag}_ckpt", base, steps, ck, S["slice"],
                                         gpu=None if LOCAL else 0, timeout_min=timeout_min)
            except Exception as e2:  # noqa: BLE001
                P[f"{key}_ckpt"] = {"error": str(e2)[-500:]}
    write_probe_report()
    return P.get(key)


def make_probe_slice():
    """Every n-th record of the abl1g subset (+ manifest) so probes load in seconds."""
    from helix.data.manifest import Manifest, sha256_file

    src = S["abl"]
    out_dir = TMP / "probe_data"
    (out_dir / "processed").mkdir(parents=True, exist_ok=True)
    (out_dir / "manifests").mkdir(parents=True, exist_ok=True)
    dst = out_dir / "processed" / "probe_slice.jsonl"
    stride = 1 if LOCAL else 25
    n = 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8", newline="\n") as fout:
        for i, line in enumerate(fin):
            if i % stride == 0:
                fout.write(line)
                n += 1
    m = Manifest.read(S["abl_manifest"])
    m.name, m.n_records, m.content_sha256 = "probe_slice", n, sha256_file(dst)
    m.write(out_dir / "manifests" / "probe_slice.json")
    S["slice"] = dst
    log(f"probe slice: {n} records")


PORTABLE = {"model": {"backbone": {"ssm_backend": "portable"}}}


def run_throughput_t4():
    """t4_ablation with the new defaults (batch 32 x 1, no checkpointing, fused views, 4 workers),
    L=1024, 40 steps: fused route (when installed), then the portable scan. These first steps are
    the router's low-compression phase (~1.2-2x), i.e. the profile's worst case for memory."""
    steps = 12 if LOCAL else 40
    base = cfgname("t4_ablation")
    timed_probe("t4_1024", "probe_t4_1024", base, steps, {}, need_min=8)
    if PR.get("mamba", {}).get("ok") or LOCAL:
        timed_probe("t4_1024_portable", "probe_t4_1024_portable", base, steps, PORTABLE, need_min=10)


def run_throughput_single_base():
    """tok_single_base (no compression, M = L = 1024): the most expensive ablation, 20 steps."""
    steps = 6 if LOCAL else 20
    body = {"model": {"tokenizer": {"mode": "single_base"}}}
    timed_probe("tok_single_base_1024", "probe_single_base", cfgname("t4_ablation"), steps, body, need_min=8)


def run_throughput_a100_shape():
    """a100_final shapes (width 384, 10 blocks, checkpointing) at L=4096, batch 2, fp16, 10 steps."""
    if LOCAL:
        body = {"data": {"max_length": 128}, "train": {"batch_size": 2, "grad_accum_steps": 1}}
        st = timed_probe("l4096_b2", "probe_l4096", "tiny", 6, body, need_min=0)
        if st and "error" not in st:
            st.update(batch_size=2, seq_len=128)
        return
    body = {"dtype": "fp16", "data": {"max_length": 4096, "length_buckets": [4096]},
            "train": {"batch_size": 2, "grad_accum_steps": 1, "activation_checkpointing": True}}
    st = timed_probe("l4096_b2", "probe_l4096_b2", "g4_final", 10, body, need_min=8)
    if st and "error" not in st:
        st.update(batch_size=2, seq_len=4096)


def run_rc_timing():
    """t4_ablation with rc_symmetric_router on vs off, 20 steps each (new defaults)."""
    steps = 6 if LOCAL else 20
    out = {}
    PR["probes"]["rc_router_timing"] = out
    for flag in (False, True):
        key = "rc_on" if flag else "rc_off"
        body = {"model": {"tokenizer": {"rc_symmetric_router": flag}}}
        if LOCAL:
            body["train"] = {"log_every": 2}
        if not affordable(f"rc_timing_{key}", 5):
            return
        try:
            out[key] = probe(f"probe_{key}", cfgname("t4_ablation"), steps, body, S["slice"],
                             gpu=None if LOCAL else 0)
        except Exception as e:  # noqa: BLE001
            out[key] = {"error": str(e)[-300:]}
            SOFT.append(f"rc timing {key} failed")
        write_probe_report()
    if "s_per_step" in out.get("rc_on", {}) and "s_per_step" in out.get("rc_off", {}):
        out["slowdown_factor"] = out["rc_on"]["s_per_step"] / out["rc_off"]["s_per_step"]
        out["peak_vram_delta_gb"] = out["rc_on"]["peak_vram_gb"] - out["rc_off"]["peak_vram_gb"]
        log(f"rc router: x{out['slowdown_factor']:.2f} s/step")


def run_concurrent():
    """Both T4s at once, 30 steps each (what the ablation runner does): CPU and data-loader
    contention between two runs with 4 workers each shows up here."""
    if LOCAL:
        PR["probes"]["t4_1024_concurrent"] = None
        return
    res, errs = {}, {}

    def side(g):
        try:
            res[g] = probe(f"probe_t4_1024_gpu{g}", "t4_ablation", 30, {}, S["slice"], gpu=g)
        except Exception as e:  # noqa: BLE001
            errs[g] = str(e)[-300:]

    ths = [threading.Thread(target=side, args=(g,)) for g in (0, 1)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    PR["probes"]["t4_1024_concurrent"] = ({"gpu0": res.get(0), "gpu1": res.get(1), "errors": errs}
                                          if res else {"errors": errs})


def run_real_train():
    steps = 12 if LOCAL else 200
    base = cfgname("t4_ablation")
    body = {"train": {"log_every": 10 if not LOCAL else 3, "eval_every": 100 if not LOCAL else 6,
                      "ckpt_every": 100 if not LOCAL else 6, "val_max_batches": 8}}
    if not LOCAL:
        body["train"]["scheduler"] = {"warmup_steps": 30}
    write_cfg("probe_real", base, body)
    t0 = time.time()
    helix(*train_cmd("probe_real", steps, S["abl"]), timeout=None if LOCAL else 20 * 60)
    PR["real_train"] = {**summarize("probe_real"), "steps": steps, "wall_s": round(time.time() - t0, 1)}
    write_probe_report()
    helix("validate", "--config", "probe_real", "--run-name", "probe_real", "--data", str(S["abl"]),
          timeout=None if LOCAL else 10 * 60)
    PR["real_train"]["validate"] = "ok"


def eval_file(dataset, task):
    return S["eval"] / "processed" / f"{dataset}__{task}.jsonl"


def run_bench():
    out = {}
    PR["benchmarks"] = out
    jobs = [("gue", t, "validation") for t in GUE_PROBE] + [("genomic_benchmarks", t, "test") for t in GB_PROBE]
    if LOCAL:
        jobs = [("gue", "mouse_3", "validation")]
    for ds, task, split in jobs:
        key = f"{ds}/{task}"
        if not affordable(f"benchmark {key}", 3):
            break
        t0 = time.time()
        try:
            helix("benchmark", "--config", "probe_real", "--run-name", "probe_real", "--data",
                  str(eval_file(ds, task)), "--mode", "probe", "--split", split, "--seeds", "0",
                  "--task", f"{ds}__{task}", timeout=None if LOCAL else 10 * 60)
            out[key] = {"status": "ok", "split": split, "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            out[key] = {"status": "failed", "error": str(e)[-300:]}
            SOFT.append(f"benchmark {key} failed")
        write_probe_report()
    if not LOCAL:
        out["note"] = "GUE on validation split; Genomic Benchmarks has no validation split (test)"


def run_compression_smoke():
    """compression-sweep on one GUE task with the real-data checkpoint (probe_real)."""
    ds, task = "gue", ("mouse_3" if LOCAL else "prom_core_all")
    thresholds = ["0.4", "0.6"] if LOCAL else ["0.3", "0.5", "0.7"]
    t0 = time.time()
    helix("compression-sweep", "--config", "probe_real", "--run-name", "probe_real", "--data",
          str(eval_file(ds, task)), "--task", f"{ds}__{task}", "--mode", "probe", "--split", "validation",
          "--seeds", "0", "--thresholds", *thresholds, timeout=None if LOCAL else 10 * 60)
    found = sorted((BASE_DIR / "results" / "runs" / "probe_real" / "canonical").glob("*compression_sweep*"))
    PR["compression_smoke"] = {"task": f"{ds}/{task}", "thresholds": thresholds,
                               "seconds": round(time.time() - t0, 1),
                               "canonical_files": [x.name for x in found]}
    if len(found) < len(thresholds):
        SOFT.append(f"compression-sweep wrote {len(found)} canonical files for {len(thresholds)} thresholds")


# ------------------------------------------------------------------ recommendation
def _ok(stats):
    return stats if stats and "s_per_step" in stats else None


def recommend():
    P = PR["probes"]
    speed_up = 6.0
    rec = {"assumption": f"A100 throughput ~= {speed_up:.0f}x T4 fp16 (same kernels, bf16 on A100); "
                         "measured on T4, extrapolated, verify with a short Colab probe"}
    t4 = _ok(P.get("t4_1024")) or _ok(P.get("t4_1024_ckpt"))
    if not t4:
        rec["error"] = "no successful t4_ablation probe"
        PR["recommendation"] = rec
        return
    conc = P.get("t4_1024_concurrent") or {}
    sides = [v for v in (conc.get("gpu0"), conc.get("gpu1")) if _ok(v)]
    base = max(v["s_per_step"] for v in sides) if sides else t4["s_per_step"]
    rec["t4_s_per_step_used"] = base
    rec["t4_s_per_step_source"] = ("concurrent 2-GPU probe (worst side)" if sides else
                                   "single-GPU probe (the first probe showed no 2-GPU contention)")
    rec["t4_activation_checkpointing"] = "t4_1024" not in P or "error" in P["t4_1024"]
    budget_s = 5.5 * 3600
    overhead = 1.05  # periodic validation (32 batches / 1000 steps) + checkpoints, assumed
    steps = int(budget_s / (base * overhead))
    rec["t4_ablation"] = {"budget_h_per_run": 5.5, "overhead_factor_assumed": overhead,
                          "max_steps_raw": steps, "recommended_max_steps": max(500, steps // 500 * 500),
                          "note": "40-step probe = the router's low-compression start; later steps are "
                                  "cheaper (more compression), so this is conservative"}
    single = _ok(P.get("tok_single_base_1024")) or _ok(P.get("tok_single_base_1024_ckpt"))
    if single:
        rec["tok_single_base_slowdown_vs_full"] = single["s_per_step"] / t4["s_per_step"]
    big = _ok(P.get("l4096_b2")) or _ok(P.get("l4096_b2_ckpt"))
    if big:
        seqs = 32  # a100_final: batch 16 x accum 2
        s1024 = t4["s_per_step"]  # 32 seqs at 1024 on one T4 (t4_ablation, smaller model)
        s4096 = big["s_per_step"] * seqs / big.get("batch_size", 2)
        cost = (0.325 * s1024 + 0.675 * s4096) / speed_up  # a100_final curriculum 5k+60k @1024, 135k @4096
        hours = 24
        steps24 = int(hours * 3600 / cost)
        rec["a100_final"] = {
            "est_a100_s_per_step_L1024": s1024 / speed_up, "est_a100_s_per_step_L4096": s4096 / speed_up,
            "note": "t4_ablation (w256, 6 blocks) timing used as proxy for L=1024 cost of the larger a100_final "
                    "model; scale up s1024 by ~(384/256)^2*10/6 ~ 3.75x for a stricter bound",
            "stricter_L1024_s": s1024 / speed_up * 3.75,
            "A100_hours_budget": hours, "recommended_max_steps": max(1000, steps24 // 1000 * 1000),
            "curriculum_split": "2.5% stabilize @1024 / 30% joint_short @1024 / 67.5% long_context @4096"}
        strict_cost = (0.325 * s1024 * 3.75 + 0.675 * s4096) / speed_up
        rec["a100_final"]["recommended_max_steps_if_strict"] = max(1000, int(hours * 3600 / strict_cost) // 1000 * 1000)
    else:
        rec["a100_final"] = {"error": "no L=4096 probe available"}
    fused = bool(PR.get("mamba", {}).get("ok")) and bool(t4.get("ssm_fused"))
    rec["ssm_backend"] = "mamba" if fused else "portable"
    if not fused:
        rec["warning"] = "fused selective scan not active: timings above are for the portable backend"
    port = _ok(P.get("t4_1024_portable")) or _ok(P.get("t4_1024_portable_ckpt"))
    if port and fused:
        rec["fused_speedup_vs_portable"] = port["s_per_step"] / t4["s_per_step"]
    bench = PR.get("scan_bench") or {}
    picks = {}
    for shape, routes in bench.items():
        if isinstance(routes, dict):
            ms = {k: v["fwd_bwd_ms"] for k, v in routes.items()
                  if isinstance(v, dict) and "fwd_bwd_ms" in v and k in ("portable_chunked", "portable_ssd")}
            if ms:
                picks[shape] = min(ms, key=ms.get).replace("portable_", "")
    if picks:
        rec["portable_scan_fastest"] = picks
    PR["recommendation"] = rec
    log("recommendation: " + json.dumps(rec, indent=1))


# --------------------------------------------------------------------------- main
def locate_inputs():
    abl = find_dirs(f"data/processed/{CORPUS}.jsonl")
    if not abl:
        raise FileNotFoundError("helix-corpus kernel output not attached (kernel_sources)")
    S["abl"] = abl[0] / "data" / "processed" / f"{CORPUS}.jsonl"
    S["abl_manifest"] = abl[0] / "data" / "manifests" / f"{CORPUS}.json"
    ev = [d for d in find_dirs("data/processed/gue__prom_core_all.jsonl" if not LOCAL else
                               "data/processed/gue__mouse_3.jsonl")]
    if not ev:
        raise FileNotFoundError("helix-eval-data kernel output not attached (kernel_sources)")
    S["eval"] = ev[0] / "data"
    log(f"corpus={S['abl']} eval={S['eval']}")


def local_inputs(args):
    """Local test: copy the outputs of earlier --local-test runs into the fake /kaggle/input."""
    for src, name in ((args.local_corpus, "helix-corpus"), (args.local_eval, "helix-eval-data")):
        if not src:
            raise SystemExit("--local-test needs --local-corpus and --local-eval (sandbox roots of the "
                             "helix_corpus / helix_eval_data local tests)")
        shutil.copytree(Path(src) / "working" / "data", INPUT / name / "data", dirs_exist_ok=True)
    # eval inputs: prefer the real small prepared files for the benchmark step
    real = Path(sys.argv[0]).resolve().parents[3] / "helix_model" / "data"
    for stem in ("gue__mouse_3",):
        (INPUT / "helix-eval-data" / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (INPUT / "helix-eval-data" / "data" / "manifests").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(real / "processed" / f"{stem}.jsonl", INPUT / "helix-eval-data" / "data" / "processed" / f"{stem}.jsonl")
        shutil.copyfile(real / "manifests" / f"{stem}.json", INPUT / "helix-eval-data" / "data" / "manifests" / f"{stem}.json")


def main():
    if LOCAL:
        local_inputs(ARGS)
    code = find_code()
    pstage("install", lambda: install_package(code), essential=True)
    locate_inputs()
    PR["system"] = REPORT["system"]
    if not LOCAL:
        pstage("gpu_env", lambda: PR.update(torch_env=torch_env()), essential=True)
        sh("nvidia-smi", check=False)
    pstage("mamba", setup_mamba)
    pstage("helix_env", lambda: PR.update(helix_env="\n".join(helix("env")[1])))
    pstage("dtype_auto", record_dtype)
    pstage("probe_slice", make_probe_slice, essential=True)
    # Throughput first (the first probe lost everything to its 20-min build and the time limit).
    pstage("throughput_t4", run_throughput_t4)
    pstage("throughput_single_base", run_throughput_single_base)
    pstage("throughput_a100_shape", run_throughput_a100_shape)
    recommend()  # a recommendation exists even if the rest is skipped
    write_probe_report()
    pstage("agreement", run_agreement, need_min=3)
    pstage("scan_bench", run_scan_bench, need_min=3)
    recommend()
    pstage("rc_timing", run_rc_timing, need_min=10)
    pstage("concurrent", run_concurrent, need_min=6)
    pstage("real_train", run_real_train, need_min=12)
    if "real_train" in PR:
        pstage("benchmarks", run_bench, need_min=4)
        pstage("compression_smoke", run_compression_smoke, need_min=5)
    recommend()
    write_probe_report()
    if SOFT:
        raise RuntimeError("probe finished with failures: " + "; ".join(SOFT))


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--local-corpus", default=None, help="local test: sandbox root of a helix_corpus local run")
    ap.add_argument("--local-eval", default=None, help="local test: sandbox root of a helix_eval_data local run")
    ARGS = ap.parse_args()
    init_env(ARGS, "helix_gpu_probe")

    def _run():
        try:
            main()
        finally:
            if "recommendation" not in PR:
                PR["aborted"] = True
            try:
                write_probe_report()
            except Exception:  # noqa: BLE001
                pass

    run_main(_run)
