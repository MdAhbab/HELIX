#!/usr/bin/env python3
"""HELIX final pre-training: the two final runs side by side on one Colab GPU (docs/HELIX_FINAL_PREREG.md).

Runs on the VM: from the notebook helix_final.ipynb (web UI, "Run all") or from a `colab exec` cell (CLI).
  1. Checks Drive and the inputs. Copies and extracts the corpus and eval packs once, to local disk.
  2. Extracts the code once, pins torch, pip-installs the code, and installs mamba-ssm for this GPU. The wheels come
     from Drive (<assets>/wheels/<tag>, or an earlier session's <run root>/wheels/<tag>); otherwise they are built
     here (sm of this GPU only) and cached in <run root>/wheels/<tag> for the next session.
  3. Starts one `g4_driver.py --v2` per run: attention-only (g4_v2_attn) and JEPA (g4_v2_jepa). They share the GPU
     (each may use 37% of its memory at 4096 tokens) and the VM time. Both drivers size their steps from the same
     units, so they stop at about the same time.
  4. Prints both runs' progress every minute. A file named STOP in the run root stops both runs cleanly (each keeps
     and exports its last checkpoint). When both drivers have ended it writes a summary and releases the VM.
Role "stable" (first account, ahbab.md): warm-up + constant LR until this account's units are used.
Role "final" (second account): restores both runs from the first account's Drive folders (--restore-root, read
only), then runs the rest: constant LR, the linear decay, the 4096-token stage, and the weights-only exports.
"""
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--role", choices=("stable", "final"), required=True)
P.add_argument("--balance", type=float, required=True, help="compute units shown now (Colab: Resources panel)")
P.add_argument("--rate", type=float, required=True, help="units per hour of this VM")
P.add_argument("--reserve", type=float, default=10.0, help="units the plan leaves on the account")
P.add_argument("--floor", type=float, default=7.0, help="the drivers stop training below this estimated balance")
P.add_argument("--plan-units", type=float, default=284.0, help="usable units over both accounts (fresh run only)")
P.add_argument("--inputs", required=True, help="folder with helix_corpus.tar.gz, helix_evaldata.tar.gz, pack_manifest.json")
P.add_argument("--assets", required=True, help="folder with helix-code-final.zip, g4_driver.py, prebuild_mamba.py [, wheels/]")
P.add_argument("--run-root", required=True, help="this account's Drive folder that holds the run folders (written)")
P.add_argument("--restore-root", default="", help="role final: the first account's run root (read only)")
P.add_argument("--runs", required=True, help="comma-separated keys of RUNS, e.g. attn,attn_s1")
P.add_argument("--code-zip", default="helix-code-final.zip")
P.add_argument("--torch-pin", default="2.11.0")
P.add_argument("--torch-index", default="cu130")
P.add_argument("--local", default="/content")
P.add_argument("--no-release", action="store_true", help="do not release the VM at the end")
P.add_argument("--rehearsal", action="store_true", help="CPU, tiny config for both runs, no Drive, no mamba")
P.add_argument("--rehearsal-kill-step", type=int, default=0, help="rehearsal: kill everything once a run reaches it")
P.add_argument("--extra", default="", help="extra arguments for both drivers (rehearsal)")
A = P.parse_args()

# --runs picks one flagship run (100% of the GPU, mem-fraction 0.80) or two side-by-side runs (0.37 each).
RUNS = {
    "helix": {"run_name": "helix-final-v2c-seed0", "config": "g4_helix_final", "mamba": True, "seed": 0},
    "helix_s1": {"run_name": "helix-final-v2c-seed1", "config": "g4_helix_final", "mamba": True, "seed": 1},
    "helix_jepa": {"run_name": "helix-final-v2c-jepa-seed0", "config": "g4_helix_final_jepa", "mamba": True, "seed": 0},
    "helix_jepa_s1": {"run_name": "helix-final-v2c-jepa-seed1", "config": "g4_helix_final_jepa", "mamba": True, "seed": 1},
    "attn": {"run_name": "helix-final-attn-seed0", "config": "g4_v2_attn", "mamba": False, "seed": 0},
    "attn_s1": {"run_name": "helix-final-attn-seed1", "config": "g4_v2_attn", "mamba": False, "seed": 1},
    "jepa": {"run_name": "helix-final-jepa-seed0", "config": "g4_v2_jepa", "mamba": True, "seed": 0},
    "jepa_s1": {"run_name": "helix-final-jepa-seed1", "config": "g4_v2_jepa", "mamba": True, "seed": 1},
}
KEYS = [k.strip() for k in A.runs.split(",") if k.strip()]
if not KEYS or len(KEYS) > 2 or any(k not in RUNS for k in KEYS):
    sys.exit(f"--runs: one or two of {list(RUNS)}")
T0 = time.time()
L = A.local
INP, CODE = f"{L}/hx_inputs", f"{L}/hx_code"
LOG = f"{L}/hx_final.log"
CORPUS = f"{INP}/corpus/data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl"
STAMP = time.strftime("%Y%m%d_%H%M%S")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def sh(cmd, check=True):
    t = time.time()
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True)
    log(f"{time.time() - t:5.0f} s rc={r.returncode} {cmd[:120]}")
    if check and r.returncode:
        raise RuntimeError(f"{cmd[:200]} -> rc {r.returncode}: {(r.stdout + r.stderr)[-1500:]}")
    return r


def units_left():
    return A.balance - (time.time() - T0) / 3600 * A.rate


def copy_atomic(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


# ---------------------------------------------------------------------------------------------------------------
# Setup (once per VM)
# ---------------------------------------------------------------------------------------------------------------
def check_inputs():
    if not A.rehearsal and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted at /content/drive")
    need = [f"{A.inputs}/{f}" for f in ("helix_corpus.tar.gz", "helix_evaldata.tar.gz", "pack_manifest.json")]
    need += [f"{A.assets}/{f}" for f in (A.code_zip, "g4_driver.py", "prebuild_mamba.py")]
    if A.role == "final":
        if not A.restore_root:
            raise RuntimeError("--role final needs --restore-root (the first account's run root)")
        need += [f"{A.restore_root}/{RUNS[k]['run_name']}/checkpoints/latest.pt" for k in KEYS]
        need += [f"{A.restore_root}/{RUNS[k]['run_name']}/plan.json" for k in KEYS]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        raise RuntimeError("missing inputs:\n  " + "\n  ".join(missing))
    os.makedirs(A.run_root, exist_ok=True)
    log(f"inputs present; run root {A.run_root}" + (f", restoring from {A.restore_root}" if A.restore_root else ""))


def extract_inputs(result):
    try:
        gz = "pigz -dc" if shutil.which("pigz") else "gzip -dc"
        want = json.load(open(f"{A.inputs}/pack_manifest.json"))["corpus"]["bytes"]
        if not (os.path.exists(CORPUS) and os.path.getsize(CORPUS) == want):
            sh(f"mkdir -p {INP}/corpus && {gz} '{A.inputs}/helix_corpus.tar.gz' | tar -xf - -C {INP}/corpus")
        if os.path.getsize(CORPUS) != want:
            raise RuntimeError(f"corpus size {os.path.getsize(CORPUS)} != pack manifest {want}")
        if not glob.glob(f"{INP}/evaldata/data/processed/*.jsonl"):
            sh(f"mkdir -p {INP}/evaldata && {gz} '{A.inputs}/helix_evaldata.tar.gz' | tar -xf - -C {INP}/evaldata")
        if not os.path.exists(f"{INP}/corpus_slice.jsonl"):
            sh(f"awk 'NR % 20 == 1' '{CORPUS}' > '{INP}/corpus_slice.jsonl.part' && "
               f"mv '{INP}/corpus_slice.jsonl.part' '{INP}/corpus_slice.jsonl'")
        shutil.copyfile(f"{A.inputs}/pack_manifest.json", f"{INP}/pack_manifest.json")
        result["ok"] = True
        log(f"inputs extracted: corpus {want / 1e9:.2f} GB (size matches the pack manifest)")
    except Exception as e:  # noqa: BLE001 - reported by the caller
        result["error"] = repr(e)


def gpu_tag():
    import torch
    cap = torch.cuda.get_device_capability(0)
    return (f"cp{sys.version_info[0]}{sys.version_info[1]}-torch{torch.__version__.split('+')[0]}-cu{torch.version.cuda}"
            f"-sm{cap[0]}{cap[1]}"), f"{cap[0]}{cap[1]}"


def setup_code():
    if not os.path.exists(f"{CODE}/pyproject.toml"):
        sh(f"rm -rf {CODE}.tmp && mkdir -p {CODE}.tmp && unzip -q -o '{A.assets}/{A.code_zip}' -d {CODE}.tmp")
        roots = [os.path.dirname(p) for p in glob.glob(f"{CODE}.tmp/**/pyproject.toml", recursive=True)]
        if not roots:
            raise RuntimeError(f"no pyproject.toml in {A.code_zip}")
        shutil.rmtree(CODE, ignore_errors=True)
        shutil.move(sorted(roots, key=len)[0], CODE)
    for f in ("g4_driver.py", "prebuild_mamba.py"):
        shutil.copyfile(f"{A.assets}/{f}", f"{L}/{f}")
    probe = [sys.executable, "-c", "import torch; print(torch.__version__)"]
    if not A.rehearsal and A.torch_pin:
        have = subprocess.run(probe, capture_output=True, text=True).stdout.strip()
        if have.split("+")[0] != A.torch_pin:
            sh(f"{sys.executable} -m pip install -q 'torch=={A.torch_pin}+{A.torch_index}' "
               f"--index-url https://download.pytorch.org/whl/{A.torch_index} --extra-index-url https://pypi.org/simple")
        got = subprocess.run(probe, capture_output=True, text=True).stdout.strip()
        if got.split("+")[0] != A.torch_pin:
            raise RuntimeError(f"torch pin failed: wanted {A.torch_pin}, have {got} (was {have})")
        log(f"torch {have} -> {got}")
    sh(f"cd '{CODE}' && {sys.executable} -m pip install -q -e '.[data]'")
    if A.rehearsal or not any(RUNS[k]["mamba"] for k in KEYS):
        return
    tag, arch = gpu_tag()
    sources = [f"{A.assets}/wheels/{tag}", f"{A.run_root}/wheels/{tag}"]
    if A.restore_root:
        sources.append(f"{A.restore_root}/wheels/{tag}")
    for d in sources:
        wheels = sorted(glob.glob(f"{d}/*.whl"))
        if len(wheels) >= 2:
            sh(f"{sys.executable} -m pip install -q einops ninja packaging")
            sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall " + " ".join(f"'{w}'" for w in wheels))
            if import_ok():
                log(f"mamba-ssm wheels installed from {d}")
                return
    log(f"no working mamba-ssm wheel for {tag}: building for sm_{arch} on this VM (one-time, cached on Drive)")
    env = dict(os.environ, HX_ARCH=arch)
    r = subprocess.run([sys.executable, f"{L}/prebuild_mamba.py"], env=env, capture_output=True, text=True)
    if r.returncode or not import_ok():
        raise RuntimeError(f"mamba-ssm build failed: {(r.stdout + r.stderr)[-1500:]}")
    for w in glob.glob("/content/prebuild/wheels/*"):
        copy_atomic(w, f"{A.run_root}/wheels/{tag}/{os.path.basename(w)}")
    log(f"mamba-ssm built and cached in {A.run_root}/wheels/{tag}")


def import_ok():
    r = subprocess.run([sys.executable, "-c", "import torch, causal_conv1d_cuda, selective_scan_cuda, mamba_ssm; "
                        "print('IMPORT_OK')"], capture_output=True, text=True)
    return "IMPORT_OK" in r.stdout


# ---------------------------------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------------------------------
def driver_args(key, balance, workers):
    spec = RUNS[key]
    run_name = spec["run_name"]
    args = [sys.executable, f"{L}/g4_driver.py", "--v2", "--role", A.role, "--run-name", run_name, "--seed", str(spec["seed"]),
            "--base-config", "tiny" if A.rehearsal else spec["config"],
            "--balance", f"{balance:.3f}", "--rate", f"{A.rate}", "--reserve", f"{A.reserve}", "--floor", f"{A.floor}",
            "--plan-units", f"{A.plan_units}", "--work", f"{L}/hx_{key}", "--drive-root", A.run_root,
            "--run-drive", f"{A.run_root}/{run_name}", "--inputs-dir", INP, "--code-dir", CODE, "--preinstalled",
            "--mem-fraction", "0.37" if len(KEYS) > 1 else "0.80", "--no-self-release", "--num-workers", str(workers),
            "--stabilize", "2500", "--warmup", "2000", "--long-fraction", "0.05", "--decay-frac", "0.15",
            "--eval-every", "1000", "--release-after-min", "0"]
    if A.restore_root:
        args += ["--restore-from", f"{A.restore_root}/{run_name}"]
    if A.rehearsal or not spec["mamba"]:
        args.append("--no-mamba")
    if A.rehearsal:
        args.append("--rehearsal")
    return args + A.extra.split()


def read_status(key):
    try:
        return json.load(open(f"{L}/hx_{key}/status.json"))
    except (OSError, ValueError):
        return {}


def live_step(key):
    """Latest train step in the run's metrics.jsonl (fresher than the driver's 30-s heartbeat)."""
    path = f"{L}/hx_{key}/run/results/runs/{RUNS[key]['run_name']}/metrics.jsonl"
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - 4096))
            lines = fh.read().decode(errors="replace").strip().splitlines()
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("phase") == "train":
                return row.get("step") or 0
    except OSError:
        pass
    return 0


def kill_all():
    n = 0
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read()
            except OSError:
                continue
            if b"g4_driver.py" in cmd or b"helix.cli" in cmd:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                    n += 1
                except OSError:
                    pass
    return n


def release():
    if A.rehearsal or A.no_release:
        log("VM not released (--no-release or rehearsal)")
        return
    log("releasing the VM")
    addr = os.environ.get("TBE_RUNTIME_ADDR")  # the route the v1 driver used from a subprocess
    if addr:
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://{addr}/unassign", method="POST"), timeout=60)
            return
        except Exception as e:  # noqa: BLE001 - try the notebook API next
            log(f"unassign via TBE_RUNTIME_ADDR: {e!r}")
    try:
        from google.colab import runtime  # noqa: PLC0415 - only on Colab
        runtime.unassign()
    except Exception as e:  # noqa: BLE001 - the notebook's last cell releases it too
        log(f"google.colab.runtime.unassign: {e!r}")


def main():
    os.makedirs(L, exist_ok=True)
    log(f"HELIX final, role {A.role}, runs {KEYS}, balance {A.balance}, rate {A.rate}/h, reserve {A.reserve}, "
        f"floor {A.floor}")
    check_inputs()
    result = {}
    t = threading.Thread(target=extract_inputs, args=(result,), daemon=True)
    t.start()
    setup_code()
    t.join()
    if "error" in result:
        raise RuntimeError(f"inputs: {result['error']}")
    cpus = os.cpu_count() or 8
    workers = 0 if A.rehearsal else max(2, min(12, cpus // len(KEYS) - 2))
    bal = units_left()
    log(f"setup done in {(time.time() - T0) / 60:.1f} min; starting {len(KEYS)} driver(s) with balance {bal:.2f}, "
        f"{workers} data workers each")
    procs = {}
    for key in KEYS:
        os.makedirs(f"{L}/hx_{key}", exist_ok=True)
        args = driver_args(key, bal, workers)
        log(f"{key}: {' '.join(args)}")
        procs[key] = subprocess.Popen(args, stdout=open(f"{L}/hx_{key}_driver.log", "w"), stderr=subprocess.STDOUT,
                                      start_new_session=True, cwd=L)
    every = 2 if A.rehearsal else 60
    last_line, stopped, killed = {}, False, False
    interrupts = {"n": 0}

    def on_interrupt(signum, frame):  # the notebook's stop button: 1st = clean stop, 2nd = kill
        interrupts["n"] += 1
        log(f"interrupt {interrupts['n']}: " + ("stopping both runs cleanly (stop again to kill them)"
                                                 if interrupts["n"] == 1 else "killing both runs"))
        if interrupts["n"] == 1:
            for k in KEYS:
                open(f"{L}/hx_{k}/STOP", "w").write("interrupted from the notebook" + chr(10))
        else:
            kill_all()

    signal.signal(signal.SIGINT, on_interrupt)
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        if not stopped and os.path.exists(f"{A.run_root}/STOP"):
            stopped = True
            log("STOP file in the run root: stopping both runs (each keeps and exports its last checkpoint)")
            for key in KEYS:
                open(f"{L}/hx_{key}/STOP", "w").write("STOP file in the run root\n")
        for key in KEYS:
            s = read_status(key)
            row = s.get("last_train_row") or {}
            line = (f"{key}: {s.get('state')}/{s.get('stage')} step {s.get('step')} until {s.get('until')} "
                    f"mlm {row.get('mlm')} lr {row.get('lr')} s/step {row.get('time_step_s')} "
                    f"units left {s.get('units_left_est')}" + (f" ERROR {s.get('error')[:200]}" if s.get("error") else ""))
            if line != last_line.get(key) and (not A.rehearsal or line.split(" until")[0] != last_line.get(key, "").split(" until")[0]):
                log(line)
                last_line[key] = line
            if A.rehearsal_kill_step and live_step(key) >= A.rehearsal_kill_step and not killed:
                log(f"rehearsal: killing everything at {key} step {live_step(key)} (simulated VM loss)")
                killed = True
                log(f"killed {kill_all()} processes")
        if killed:
            break
        try:
            copy_atomic(LOG, f"{A.run_root}/logs/colab_final_{A.role}_{STAMP}.log")
        except OSError as e:
            log(f"log mirror: {e}")
    summary = {"role": A.role, "stamp": STAMP, "balance": A.balance, "rate": A.rate, "killed": killed,
               "minutes": round((time.time() - T0) / 60, 1), "units_used_est": round((time.time() - T0) / 3600 * A.rate, 2),
               "runs": {}}
    for key in KEYS:
        s = read_status(key)
        summary["runs"][key] = {"rc": procs[key].poll(), "state": s.get("state"), "step": s.get("step"),
                                "error": s.get("error"), "plan_total": (s.get("plan") or {}).get("total"),
                                "events": (s.get("events") or [])[-6:]}
        log(f"{key}: rc {procs[key].poll()}, state {s.get('state')}, step {s.get('step')} of "
            f"{(s.get('plan') or {}).get('total')}" + (f", error {s.get('error')[:300]}" if s.get("error") else ""))
    with open(f"{L}/hx_final_summary_{A.role}.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    for src, dst in ((f"{L}/hx_final_summary_{A.role}.json", f"{A.run_root}/session_summary_{A.role}_{STAMP}.json"),
                     (LOG, f"{A.run_root}/logs/colab_final_{A.role}_{STAMP}.log")):
        try:
            copy_atomic(src, dst)
        except OSError as e:
            log(f"copy {src}: {e}")
    for key in KEYS:
        try:
            copy_atomic(f"{L}/hx_{key}_driver.log", f"{A.run_root}/logs/driver_{key}_{A.role}_{STAMP}.log")
        except OSError:
            pass
    if killed:
        sys.exit(3)
    log("both runs ended: " + ", ".join(f"{k} {summary['runs'][k]['state']}" for k in KEYS))
    release()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - leave a readable reason, then release (a failed setup must not bill on)
        log(f"FAILED: {e!r}")
        kill_all()
        try:
            copy_atomic(LOG, f"{A.run_root}/logs/colab_final_{A.role}_{STAMP}_FAILED.log")
        except OSError:
            pass
        release()
        raise
