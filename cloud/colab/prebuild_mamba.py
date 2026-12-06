#!/usr/bin/env python3
"""Pre-build causal-conv1d + mamba-ssm wheels for one GPU arch (HX_ARCH, default 120 = G4) on a cheap Colab CPU VM.

Run detached on the VM (it writes /content/prebuild/status.json and build.log); then download
/content/prebuild/wheels/*.whl and manifest.json to the PC. nvcc compiles for sm_120 without a GPU,
so the G4 session only installs the wheels (its FUSED check then runs the kernels on the GPU).
The pinned versions and the -gencode patch are those of every T4 run (cloud/kaggle/_common.py).
"""
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

OUT = "/content/prebuild"
WHEELS = f"{OUT}/wheels"
ARCH = os.environ.get("HX_ARCH", "120")  # 120 = G4 (sm_120), 80 = A100, 90 = H100
PINS = {
    "causal-conv1d": ("1.7.0",
        "https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/causal_conv1d-1.7.0.tar.gz",
        "3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b"),
    "mamba-ssm": ("2.3.2.post1",
        "https://files.pythonhosted.org/packages/af/48/aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb/mamba_ssm-2.3.2.post1.tar.gz",
        "104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028"),
}
GENCODE = re.compile(r'^([ \t]*)cc_flag\.append\("-gencode"\)\n[ \t]*cc_flag\.append\("arch=compute_(\d+),code=sm_\d+"\)\n', re.M)
STATUS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "state": "running", "steps": []}


def save():
    STATUS["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(f"{OUT}/status.json", "w") as fh:
        json.dump(STATUS, fh, indent=1)


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def toolchain(torch_version="2.11.0", cuda="13-0", index="cu130"):
    """The CPU image has a CPU torch and no nvcc: install the G4 image's CUDA torch and the CUDA toolkit."""
    t = time.time()
    if not os.path.exists(f"/usr/local/cuda-{cuda.replace('-', '.')}/bin/nvcc"):
        for cmd in ("wget -q -O /tmp/keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb",
                    "dpkg -i /tmp/keyring.deb", "apt-get update -qq",
                    f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-{cuda}"):
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{cmd}: {(r.stdout + r.stderr)[-600:]}")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"torch=={torch_version}+{index}",
                        "--index-url", f"https://download.pytorch.org/whl/{index}"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"torch install: {(r.stdout + r.stderr)[-600:]}")
    cuda_home = f"/usr/local/cuda-{cuda.replace('-', '.')}"
    os.environ["CUDA_HOME"] = cuda_home
    os.environ["PATH"] = f"{cuda_home}/bin:" + os.environ["PATH"]
    STATUS["steps"].append({"toolchain": cuda_home, "minutes": round((time.time() - t) / 60, 1)})
    save()


def main():
    os.makedirs(WHEELS, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--toolchain":
        toolchain(*sys.argv[2:])
    import torch
    env = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cxx11abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI), "nvcc": sh("nvcc --version | tail -2"),
           "cuda_home": os.environ.get("CUDA_HOME") or sh("readlink -f $(dirname $(dirname $(which nvcc)))"),
           "cpus": os.cpu_count(), "mem": sh("free -g | head -2"), "gcc": sh("gcc --version | head -1")}
    STATUS["env"] = env
    save()
    print(json.dumps(env, indent=1), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja", "packaging", "wheel", "einops"], check=True)
    build_env = dict(os.environ, MAMBA_FORCE_BUILD="TRUE", CAUSAL_CONV1D_FORCE_BUILD="TRUE",
                     MAMBA_KEEP_CUDA_BUILD="TRUE", TORCH_CUDA_ARCH_LIST=f"{ARCH[:-1]}.{ARCH[-1]}", MAX_JOBS=str(os.cpu_count() or 4))
    for pkg, (ver, url, sha) in PINS.items():
        t = time.time()
        src = f"{OUT}/src/{pkg}"
        os.makedirs(src, exist_ok=True)
        archive = f"{src}/{url.rsplit('/', 1)[1]}"
        urllib.request.urlretrieve(url, archive)
        got = hashlib.sha256(open(archive, "rb").read()).hexdigest()
        assert got == sha, f"{archive}: sha256 {got} != {sha}"
        with tarfile.open(archive) as tar:
            tar.extractall(src, filter="data")
        setup = f"{archive[:-len('.tar.gz')]}/setup.py"
        text = GENCODE.sub(lambda m: m.group(0) if m.group(2) == ARCH else f"{m.group(1)}pass\n", open(setup).read())
        compile(text, setup, "exec")
        kept = re.findall(r'"arch=compute_(\d+),code=sm_\d+"', text)
        assert kept == [ARCH], f"{pkg}: -gencode targets left {kept}, want [{ARCH}]"
        open(setup, "w").write(text)
        r = subprocess.run([sys.executable, "-m", "pip", "wheel", "-v", "--no-build-isolation", "--no-deps",
                            "-w", WHEELS, os.path.dirname(setup)], env=build_env, capture_output=True, text=True)
        with open(f"{OUT}/build_{pkg}.log", "w") as fh:
            fh.write(r.stdout + r.stderr)
        STATUS["steps"].append({"pkg": pkg, "version": ver, "rc": r.returncode,
                                "minutes": round((time.time() - t) / 60, 1),
                                "tail": (r.stdout + r.stderr).strip().splitlines()[-5:]})
        save()
        if r.returncode:
            raise RuntimeError(f"{pkg} build failed (see {OUT}/build_{pkg}.log)")
    wheels = sorted(glob.glob(f"{WHEELS}/*.whl"))
    STATUS["wheels"] = [{"file": os.path.basename(w), "bytes": os.path.getsize(w),
                         "sha256": hashlib.sha256(open(w, "rb").read()).hexdigest()} for w in wheels]
    # Import check without a GPU: the extension modules must load against this torch.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wheels], check=True)
    # torch first: it loads libc10.so, which the extension modules link against.
    STATUS["import_check"] = sh(f"{sys.executable} -c \"import torch, causal_conv1d_cuda, selective_scan_cuda, mamba_ssm; "
                                "print('IMPORT_OK', mamba_ssm.__version__)\"")
    with open(f"{WHEELS}/manifest.json", "w") as fh:
        json.dump({"env": env, "build_archs": [ARCH], "pins": {k: v[0] for k, v in PINS.items()},
                   "sdist_sha256": {k: v[2] for k, v in PINS.items()}, "wheels": STATUS["wheels"],
                   "import_check": STATUS["import_check"], "built": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    STATUS["state"] = "done" if "IMPORT_OK" in STATUS["import_check"] else "import_failed"
    save()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - recorded for the poller
        STATUS["state"] = "failed"
        STATUS["error"] = repr(e)[-800:]
        save()
        raise
