#!/usr/bin/env python3
"""Kaggle CPU kernel: build the HELIX joint DNA/RNA pretraining corpus.

download (parallel) -> verify (gzip -t, Ensembl CHECKSUMS via `sum -r`, sha256) ->
prepare_joint_corpus.py -> delete raw genomes -> decontaminate against ALL eval JSONLs of the
helix-eval-data kernel (all splits) -> ~1 Gbp seeded ablation subset -> size check.

Outputs (/kaggle/working): data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl,
..._decontam_abl1g.jsonl, data/manifests/*.json, data/pretrain_sources.resolved.json,
corpus_summary.json, helix_corpus_report.json.
Inputs: dataset <user>/helix-code (needs data/pretrain_sources.json) and kernel
<user>/helix-eval-data.  `--local-test` runs everything on tiny synthetic FASTA files.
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
import concurrent.futures as cf
import hashlib
import threading
from collections import Counter, defaultdict

CORPUS_NAME = "joint_dna_rna_pretrain_v1"
MAX_WORKING_GB = 19.0
# Kaggle runs script kernels without arguments, so the refresh round is switched on here:
# True decontaminates the attached previous output against newly added eval files only.
REFRESH_DEFAULT = True
P = {}  # resolved parameters / paths


# ------------------------------------------------------------------ sources / download
def load_sources():
    src = Path(P["sources"])
    spec = json.loads(src.read_text(encoding="utf-8"))
    for s in spec["sources"]:
        if not str(s.get("path", "")).startswith("raw/pretrain/"):
            raise ValueError(f"source {s.get('name')}: path must be raw/pretrain/<file>")
        if not s.get("source_url"):
            raise ValueError(f"source {s.get('name')}: missing source_url")
    return spec


def raw_path(source):
    return TMP / source["path"]


def have_cmd(name):
    return shutil.which(name) is not None


def curl_one(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    sh(["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-sS", "-o", str(dest), url])


def download_all(sources):
    todo = [s for s in sources if not (raw_path(s).exists() and (raw_path(s).with_suffix(raw_path(s).suffix + ".ok")).exists())]
    log(f"download: {len(todo)}/{len(sources)} sources to fetch")
    if not todo:
        return
    if not LOCAL and not have_cmd("aria2c"):
        sh("apt-get install -y -qq aria2 >/dev/null 2>&1 || true", check=False, timeout=300)
    use_aria = have_cmd("aria2c") and not LOCAL
    REPORT["downloader"] = "aria2c" if use_aria else "curl"
    if use_aria:
        lst = TMP / "aria2.list"
        lst.write_text("".join(f"{s['source_url']}\n  dir={raw_path(s).parent}\n  out={raw_path(s).name}\n"
                               for s in todo))
        sh(["aria2c", "-x8", "-s8", "-j6", "-c", "--max-tries=8", "--retry-wait=10",
            "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=true",
            "--summary-interval=60", "--console-log-level=warn", "-i", str(lst)], check=False)
    # curl pass: fetches whatever aria2 missed, or everything when aria2c is unavailable
    pending = [s for s in todo if not _complete_marker(s)]
    pending = [s for s in pending if not (use_aria and raw_path(s).exists() and _probe_gz(raw_path(s)))]
    if pending:
        log(f"curl: {len(pending)} files, 6 concurrent")
        errs = {}
        with cf.ThreadPoolExecutor(6) as ex:
            futs = {ex.submit(curl_one, s["source_url"], raw_path(s)): s for s in pending}
            for fut in cf.as_completed(futs):
                s = futs[fut]
                try:
                    fut.result()
                    log(f"downloaded {s['name']} ({raw_path(s).stat().st_size / 1e6:.0f} MB)")
                except Exception as e:  # noqa: BLE001
                    errs[s["name"]] = str(e)[-300:]
        if errs:
            raise RuntimeError(f"downloads failed: {errs}")
    for s in todo:
        if not raw_path(s).exists():
            raise RuntimeError(f"missing after download: {raw_path(s)}")


def _complete_marker(s):
    p = raw_path(s)
    return p.exists() and p.with_suffix(p.suffix + ".ok").exists()


def _probe_gz(path):
    return sh(["gzip", "-t", str(path)], check=False)[0] == 0


# --------------------------------------------------------------------------- verify
_CHECKSUMS = {}


_LOCK = threading.Lock()


def ensembl_checksums(url):
    with _LOCK:
        return _ensembl_checksums(url)


def _ensembl_checksums(url):
    base = url.rsplit("/", 1)[0]
    if base not in _CHECKSUMS:
        table = {}
        if "ensembl.org" in base or P.get("checksums_everywhere"):
            rc, _ = sh(["curl", "-fsSL", "--retry", "3", "-o", str(TMP / "CHECKSUMS.tmp"), base + "/CHECKSUMS"],
                       check=False)
            if rc == 0:
                for line in (TMP / "CHECKSUMS.tmp").read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 3:
                        table[parts[2]] = (int(parts[0]), int(parts[1]))
        _CHECKSUMS[base] = table
    return _CHECKSUMS[base]


def verify_one(s):
    path = raw_path(s)
    res = {"name": s["name"], "bytes": path.stat().st_size}
    rc, out = sh(["gzip", "-t", str(path)], check=False)
    if rc != 0:
        raise RuntimeError(f"{s['name']}: gzip -t failed\n" + "\n".join(out[-3:]))
    res["gzip_ok"] = True
    table = ensembl_checksums(s["source_url"])
    fname = s["source_url"].rsplit("/", 1)[1]
    if fname in table:
        _, lines = sh(["sum", "-r", str(path)], tail=2)
        got = lines[-1].split()
        want = table[fname]
        if (int(got[0]), int(got[1])) != want:
            raise RuntimeError(f"{s['name']}: CHECKSUMS mismatch got={got[:2]} want={want}")
        res["ensembl_checksum"] = "ok"
    else:
        res["ensembl_checksum"] = "not_available"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    res["sha256"] = h.hexdigest()
    declared = (s.get("sha256") or "").lower()
    if declared and declared != res["sha256"]:
        raise RuntimeError(f"{s['name']}: sha256 mismatch declared={declared} got={res['sha256']}")
    path.with_suffix(path.suffix + ".ok").write_text(res["sha256"])
    log(f"verified {s['name']}: {res['bytes'] / 1e6:.0f} MB checksums={res['ensembl_checksum']}")
    return res


def verify_all(spec):
    with cf.ThreadPoolExecutor(4) as ex:
        results = list(ex.map(verify_one, spec["sources"]))
    by = {r["name"]: r for r in results}
    resolved = json.loads(json.dumps(spec))
    for s in resolved["sources"]:
        s["sha256"] = by[s["name"]]["sha256"]
    out = TMP / "pretrain_sources.resolved.json"  # paths stay relative to this file
    out.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    (WORK / "data").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, WORK / "data" / "pretrain_sources.resolved.json")
    REPORT["verify"] = results
    save_report()


# ------------------------------------------------------------------------- corpus
def paths():
    tmpd = TMP / "data"
    return {
        "raw_corpus": tmpd / "processed" / f"{CORPUS_NAME}.jsonl",
        "raw_manifest": tmpd / "manifests" / f"{CORPUS_NAME}.json",
        "decontam": WORK / "data" / "processed" / f"{CORPUS_NAME}_decontam.jsonl",
        "decontam_manifest": WORK / "data" / "manifests" / f"{CORPUS_NAME}_decontam.json",
        "abl": WORK / "data" / "processed" / f"{CORPUS_NAME}_decontam_abl1g.jsonl",
        "abl_manifest": WORK / "data" / "manifests" / f"{CORPUS_NAME}_decontam_abl1g.json",
    }


def build_corpus():
    p = paths()
    p["raw_corpus"].parent.mkdir(parents=True, exist_ok=True)
    script = CODE_DIR / "scripts" / "prepare_joint_corpus.py"
    sh([sys.executable, str(script), "--sources", str(TMP / "pretrain_sources.resolved.json"),
        "--out", str(p["raw_corpus"]), "--manifest-out", str(p["raw_manifest"]),
        "--window", "4094", "--stride", "4094", "--min-length", "16",
        "--max-n-fraction", "0.05", "--sample-seed", "0"])
    log(f"raw corpus: {p['raw_corpus'].stat().st_size / 1e9:.2f} GB")


def delete_raw():
    shutil.rmtree(TMP / "raw", ignore_errors=True)
    log("raw genomes deleted")


def eval_inputs():
    """Directory holding the eval-data kernel output (data/processed/*.jsonl + manifests)."""
    if P.get("eval_dir"):
        return Path(P["eval_dir"])
    cands = [d for d in find_dirs("data/processed") if list((d / "data" / "processed").glob("*__*.jsonl"))
             and (d / "data" / "manifests").is_dir()]
    if not cands:
        raise FileNotFoundError("helix-eval-data kernel output not found under /kaggle/input "
                                "(attach it via kernel_sources)")
    return cands[0] / "data"


def decontaminate():
    p = paths()
    ev = eval_inputs()
    evals = sorted(str(f) for f in (ev / "processed").glob("*.jsonl"))
    log(f"decontaminating against {len(evals)} eval files from {ev}")
    REPORT["eval_files"] = [Path(e).name for e in evals]
    p["decontam"].parent.mkdir(parents=True, exist_ok=True)
    p["decontam_manifest"].parent.mkdir(parents=True, exist_ok=True)
    removed = p["decontam_manifest"].with_name(f"{CORPUS_NAME}_decontam.removed.jsonl")
    sh([sys.executable, str(CODE_DIR / "scripts" / "decontaminate.py"), "--corpus", str(p["raw_corpus"]),
        "--eval", *evals, "--out", str(p["decontam"]), "--manifest-out", str(p["decontam_manifest"]),
        "--removed-out", str(removed),
        "--eval-splits", "train", "validation", "test", "unspecified"])


# ---------------------------------------------------------------- ablation subset
def allocate(strata_bases, target, cap_frac=0.15):
    """Proportional allocation of `target` bases over strata with a per-stratum cap of
    cap_frac*target (water-filling: capped strata keep the cap, the rest is redistributed
    proportionally over the remaining strata)."""
    total = sum(strata_bases.values())
    if total <= target:
        return dict(strata_bases)
    cap = cap_frac * target
    alloc, free, remaining = {}, set(strata_bases), float(target)
    while free:
        tot_free = sum(strata_bases[k] for k in free)
        share = {k: remaining * strata_bases[k] / tot_free for k in free}
        over = [k for k in free if share[k] > cap or share[k] > strata_bases[k]]
        if not over:
            alloc.update(share)
            break
        for k in over:
            alloc[k] = min(cap, strata_bases[k])
            remaining -= alloc[k]
            free.discard(k)
    return alloc


def _stratum(rec):
    return (rec.get("species") or "unknown", rec.get("modality") or "?",
            (rec.get("meta") or {}).get("pretraining_source") or "unknown")


def build_subset():
    from helix.data.manifest import Manifest, sha256_file

    p = paths()
    target, seed, cap = int(P["abl_target_bases"]), int(P["abl_seed"]), float(P["abl_cap_frac"])
    bases = Counter()
    n = 0
    with open(p["decontam"], encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            bases[_stratum(r)] += len(r["sequence"])
            n += 1
            if n % 500_000 == 0:
                log(f"subset pass1: {n} records")
    alloc = allocate(dict(bases), target, cap)
    prob = {k: min(1.0, alloc[k] / bases[k]) for k in alloc}
    log(f"subset: kept bases {sum(bases.values()) / 1e9:.3f} Gbp -> target {target / 1e9:.3f} Gbp; "
        f"{len(bases)} strata")
    kept_by = Counter()
    n_out = n = 0
    p["abl"].parent.mkdir(parents=True, exist_ok=True)
    with open(p["decontam"], "rb") as fin, open(p["abl"], "wb") as fout:
        for raw in fin:
            r = json.loads(raw)
            k = _stratum(r)
            rid = (r.get("record_id") or "").encode()
            u = int.from_bytes(hashlib.blake2b(rid, digest_size=8, key=str(seed).encode()).digest(), "big") / 2**64
            n += 1
            if u < prob[k]:
                fout.write(raw if raw.endswith(b"\n") else raw + b"\n")
                kept_by[k] += len(r["sequence"])
                n_out += 1
            if n % 500_000 == 0:
                log(f"subset pass2: {n} records, kept {n_out}")
    parent = Manifest.read(p["decontam_manifest"])
    tot = sum(kept_by.values())
    per_source = Counter()
    per_species = Counter()
    per_mod = Counter()
    for (sp, mod, src), b in kept_by.items():
        per_source[src] += b
        per_species[sp] += b
        per_mod[mod] += b
    rule = (f"seeded Bernoulli thinning per (species, modality, source) stratum; stratum quota "
            f"proportional to its kept bases, each source capped at {cap:.0%} of the target "
            f"({target} bases), excess redistributed proportionally; selection hash = "
            f"blake2b(record_id, key=str(seed))")
    man = Manifest(
        name=f"{CORPUS_NAME}_decontam_abl1g", source_url=parent.source_url, license=parent.license,
        version=parent.version, description=f"Ablation subset (~{target / 1e9:.2f} Gbp) of {parent.name}",
        n_records=n_out, content_sha256=sha256_file(p["abl"]),
        preprocessing={"kind": "subset", "parent_records": parent.n_records},
        split_stats={"bases": tot, "by_modality": dict(per_mod), "by_species": dict(per_species),
                     "by_source": dict(per_source),
                     "max_source_fraction": round(max(per_source.values()) / max(tot, 1), 4)},
        extra={"parent": {"name": parent.name, "content_sha256": parent.content_sha256,
                          "manifest_sha256": sha256_file(p["decontam_manifest"]),
                          "file": p["decontam"].name},
               "seed": seed, "target_bases": target, "cap_fraction": cap, "selection_rule": rule,
               "decontamination": (parent.extra or {}).get("decontamination")})
    man.write(p["abl_manifest"])
    log(f"subset: {n_out} records, {tot / 1e9:.3f} Gbp, max source fraction "
        f"{max(per_source.values()) / max(tot, 1):.3f}")


def finalize():
    from helix.data.manifest import data_provenance_hashes

    p = paths()
    hashes = {k: data_provenance_hashes(p[k], require_manifest=True) for k in ("decontam", "abl")}
    size = dir_gb(WORK)
    summary = {"output_gb": round(size, 3), "limit_gb": MAX_WORKING_GB, "hashes": hashes}
    for k in ("decontam", "abl"):
        m = json.loads(p[f"{k}_manifest"].read_text())
        summary[k] = {"n_records": m["n_records"], "file_gb": round(p[k].stat().st_size / 1e9, 3),
                      "split_stats": m.get("split_stats")}
        if k == "decontam":
            summary[k]["decontamination"] = (m.get("extra") or {}).get("decontamination")
    (WORK / "corpus_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"/kaggle/working size: {size:.2f} GB (limit {MAX_WORKING_GB})")
    if size > MAX_WORKING_GB:
        raise RuntimeError(f"output {size:.2f} GB exceeds the {MAX_WORKING_GB} GB limit")
    if P.get("expect_removed"):
        removed = (summary["decontam"].get("decontamination") or {})
        log(f"decontamination info: {removed}")


# ------------------------------------------------------------- refresh (round 2+)
def previous_output():
    """Data dir of an earlier version of this kernel attached as input, or None."""
    name = f"{CORPUS_NAME}_decontam_abl1g.jsonl"
    for d in find_dirs(f"data/processed/{name}"):
        if (d / "data" / "manifests" / f"{CORPUS_NAME}_decontam.json").exists():
            return d
    return None


def new_eval_files(prev):
    """Eval files of the attached eval-data output that the previous version did not use."""
    report = prev / "helix_corpus_report.json"
    used = set(json.loads(report.read_text()).get("eval_files", [])) if report.exists() else set()
    if not used:
        raise RuntimeError(f"{report} lists no eval files; cannot tell which ones are new")
    current = sorted((eval_inputs() / "processed").glob("*.jsonl"))
    return [f for f in current if f.name not in used], used


def refresh(prev):
    """Decontaminate the previous corpus and ablation subset against new eval files only.

    Both inputs were already filtered against the earlier eval files, so a second pass
    against the new ones gives the same kept set as one pass against all of them. The
    round-1 manifests and report are kept under data/manifests/round1/ for provenance.
    """
    p = paths()
    new, used = new_eval_files(prev)
    REPORT["refresh"] = {"previous": str(prev), "previous_eval_files": len(used),
                         "new_eval_files": [f.name for f in new]}
    if not new:
        raise RuntimeError("refresh mode: no new eval files; nothing to do")
    log(f"refresh: decontaminating against {len(new)} new eval files")
    hist = WORK / "data" / "manifests" / "round1"
    hist.mkdir(parents=True, exist_ok=True)
    for f in (prev / "data" / "manifests").glob("*.json"):
        shutil.copyfile(f, hist / f.name)
    for name in ("helix_corpus_report.json", "corpus_summary.json"):
        if (prev / name).exists():
            shutil.copyfile(prev / name, hist / name)
    REPORT["eval_files"] = sorted(used | {f.name for f in new})
    for key in ("decontam", "abl"):
        src = prev / "data" / "processed" / p[key].name
        removed = p[f"{key}_manifest"].with_name(f"{p[key].stem}.removed_round2.jsonl")
        p[key].parent.mkdir(parents=True, exist_ok=True)
        p[f"{key}_manifest"].parent.mkdir(parents=True, exist_ok=True)
        sh([sys.executable, str(CODE_DIR / "scripts" / "decontaminate.py"), "--corpus", str(src),
            "--eval", *map(str, new), "--out", str(p[key]), "--manifest-out", str(p[f"{key}_manifest"]),
            "--removed-out", str(removed),
            "--eval-splits", "train", "validation", "test", "unspecified"])


# ---------------------------------------------------------------------- local test
def local_setup():
    """Synthetic world: 3 species x (DNA, RNA) FASTA served over local HTTP, plus a fake
    helix-eval-data input built from two small real prepared eval files."""
    import random
    import functools
    import http.server

    rng = random.Random(7)
    srv_dir = TMP / "srv"
    srv_dir.mkdir(parents=True, exist_ok=True)
    ev_src = Path(sys.argv[0]).resolve().parents[3] / "helix_model" / "data"
    ev_dst = INPUT / "helix-eval-data" / "data"
    for sub in ("processed", "manifests"):
        (ev_dst / sub).mkdir(parents=True, exist_ok=True)
    for stem in ("gue__mouse_3", "gue__mouse_2"):
        shutil.copyfile(ev_src / "processed" / f"{stem}.jsonl", ev_dst / "processed" / f"{stem}.jsonl")
        shutil.copyfile(ev_src / "manifests" / f"{stem}.json", ev_dst / "manifests" / f"{stem}.json")
    with open(ev_dst / "processed" / "gue__mouse_3.jsonl", encoding="utf-8") as fh:
        planted = next(json.loads(l)["sequence"] for l in fh if len(json.loads(l)["sequence"]) >= 100)
    import gzip

    def rand(n):
        return "".join(rng.choice("ACGT") for _ in range(n))

    sources = []
    for i, sp in enumerate(("alpha", "beta", "gamma")):
        dna = f">chr1 test\n" + "\n".join(rand(60) for _ in range(200)) + "\n>chr2\n" + \
              "\n".join(rand(60) for _ in range(100)) + "\n"
        if i == 0:  # plant an eval sequence in a DNA window (decontamination must remove it)
            dna = ">chrP planted\n" + planted + rand(300) + "\n" + dna
        rna = "".join(f">tx{j}\n{rand(150 + 10 * j)}\n" for j in range(120))
        for kind, text, mod, name in (("dna", dna, "DNA", f"{sp}_dna"), ("ncrna", rna, "RNA", f"{sp}_rna")):
            fname = f"{sp.capitalize()}.test.{kind}.fa.gz"
            with gzip.open(srv_dir / fname, "wt") as fh:
                fh.write(text)
            sources.append({"name": name, "purpose": "pretraining", "path": f"raw/pretrain/{fname}",
                            "modality": mod, "species": sp, "source_url": f"@HOST@/{fname}",
                            "version": "synthetic-1", "license": "CC0"})
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{httpd.server_address[1]}"
    for s in sources:
        s["source_url"] = s["source_url"].replace("@HOST@", host)
    (srv_dir / "sources.json").write_text(json.dumps({"name": CORPUS_NAME, "version": "local",
                                                      "sources": sources}, indent=2))
    # a CHECKSUMS file (BSD `sum`) next to the files, exercising the verification path
    lines = []
    for f in sorted(srv_dir.glob("*.fa.gz")):
        _, out = sh(["sum", "-r", str(f)], tail=2)
        a, b = out[-1].split()[:2]
        lines.append(f"{a} {b} {f.name}")
    (srv_dir / "CHECKSUMS").write_text("\n".join(lines) + "\n")
    P["sources"] = str(srv_dir / "sources.json")
    P["checksums_everywhere"] = True
    P["eval_dir"] = str(ev_dst)
    P["expect_removed"] = True
    return httpd


def main():
    code = find_code()
    httpd = local_setup() if LOCAL else None
    stage("install", lambda: install_package(code), done_check=lambda: False)
    want_refresh = ARGS.refresh or (REFRESH_DEFAULT and not LOCAL)
    prev = previous_output() if want_refresh else None
    if want_refresh and prev is None:
        raise FileNotFoundError("--refresh needs an earlier helix-corpus output attached as input")
    if prev is not None:
        stage("refresh_decontaminate", lambda: refresh(prev), force=True)
        stage("finalize", finalize, force=True)
        return
    if not LOCAL:
        P["sources"] = str(CODE_DIR / "data" / "pretrain_sources.json")
        if not Path(P["sources"]).exists():
            raise FileNotFoundError("data/pretrain_sources.json is not in the helix-code bundle; "
                                    "create it and re-run cloud/build_code_bundle.py")
    P.update(abl_target_bases=ARGS.abl_target_bases, abl_seed=0, abl_cap_frac=ARGS.abl_cap_frac)
    spec = load_sources()
    p = paths()
    REPORT["n_sources"] = len(spec["sources"])
    free = shutil.disk_usage(str(TMP)).free / 1e9
    REPORT["tmp_free_gb_at_start"] = round(free, 1)
    if not LOCAL and free < 60:
        log(f"WARNING: only {free:.0f} GB free in {TMP}; downloads may not fit")
    final_ok = lambda: p["abl"].exists() and p["abl_manifest"].exists()  # noqa: E731
    stage("download", lambda: download_all(spec["sources"]),
          done_check=lambda: p["raw_corpus"].exists() or all(_complete_marker(s) for s in spec["sources"]))
    stage("verify", lambda: verify_all(spec),
          done_check=lambda: (TMP / "pretrain_sources.resolved.json").exists())
    stage("build_corpus", build_corpus, done_check=lambda: p["raw_corpus"].exists() and p["raw_manifest"].exists())
    stage("delete_raw", delete_raw)
    stage("decontaminate", decontaminate,
          done_check=lambda: p["decontam"].exists() and p["decontam_manifest"].exists())
    stage("ablation_subset", build_subset, done_check=final_ok)
    stage("finalize", finalize, force=True)
    if httpd:
        httpd.shutdown()


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--abl-target-bases", type=int, default=1_000_000_000)
    ap.add_argument("--abl-cap-frac", type=float, default=0.15)
    ap.add_argument("--refresh", action="store_true",
                    help="decontaminate an attached earlier output against new eval files only")
    ARGS = ap.parse_args()
    if ARGS.local_test and ARGS.abl_target_bases == 1_000_000_000:
        ARGS.abl_target_bases = 40_000
    init_env(ARGS, "helix_corpus")
    run_main(main)
