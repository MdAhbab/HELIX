#!/usr/bin/env python
"""End-to-end smoke workflow for HELIX.

Runs the full documented pipeline on the `tiny` profile and synthetic data, exactly
as a user would via the CLI, exercising an interrupt + exact resume in the middle:

    prepare -> train -> interrupt -> resume -> validate -> final-test -> motif-export
    -> continual -> compression-sweep -> boundary-align (genome + motif scan, RNA)
    -> train with the strand-symmetric router and a database-primed PWM bank
       -> motif-export (filters named by their database origin)

The genome, annotation, RNA structures and motif databases for the novelty steps are
small synthetic files written into the smoke directory.

Exits non-zero on any failure. Intended for CI and a quick local confidence check.
Usage (from the repository root):  python helix_model/scripts/smoke.py [--base-dir DIR] [--steps N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def run(step: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", "helix.cli", *args]
    print(f"\n=== [{step}] {' '.join(args)} ===", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"SMOKE FAILED at step '{step}' (exit {result.returncode})")


_PAIR = {"A": "U", "U": "A", "C": "G", "G": "C"}


def write_novelty_inputs(base: str) -> dict[str, str]:
    """Synthetic genome FASTA + GTF, RNA hairpins, two MEME files and a profile."""
    rng = random.Random(0)
    root = Path(base) / "novelty"
    root.mkdir(parents=True, exist_ok=True)

    chrom = "".join(rng.choice("ACGT") for _ in range(8000))
    fasta = root / "genome.fa.gz"
    with gzip.open(fasta, "wt", encoding="utf-8") as handle:
        handle.write(">chrS synthetic\n")
        handle.writelines(chrom[i : i + 60] + "\n" for i in range(0, len(chrom), 60))
    rows = []
    for tx, (strand, exons) in enumerate([
        ("+", [(301, 520), (901, 1040), (1401, 1700)]),
        ("-", [(2101, 2300), (2701, 2950), (3301, 3400)]),
        ("+", [(4501, 4700), (5101, 5400), (6001, 6300)]),
    ]):
        rows.extend(
            f'chrS\tsmoke\texon\t{a}\t{b}\t.\t{strand}\t.\tgene_id "g{tx}"; transcript_id "t{tx}";'
            for a, b in exons
        )
    gtf = root / "genes.gtf.gz"
    with gzip.open(gtf, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")

    structures = root / "structures.jsonl"
    with structures.open("w", encoding="utf-8") as handle:
        for i in range(24):
            stem = "".join(rng.choice("ACGU") for _ in range(14))
            loop = "".join(rng.choice("ACGU") for _ in range(9))
            sequence = stem + loop + "".join(_PAIR[c] for c in reversed(stem)) + "AAAAA"
            record = {
                "sequence": sequence,
                "modality": "RNA",
                "record_id": f"hairpin{i}",
                "meta": {"source_split": "test", "dot_bracket": "(" * 14 + "." * 9 + ")" * 14 + "." * 5},
            }
            handle.write(json.dumps(record) + "\n")

    motifs = {
        "dna": ("ACGT", [("SMK001.1", "TFX", "CACGTG"), ("SMK002.1", "TFY", "TGACTCA")]),
        "rna": ("ACGU", [("SMKR001", "RBPX", "UGCAUG"), ("SMKR002", "RBPY", "UUUUUUU")]),
    }
    paths: dict[str, Path] = {}
    for kind, (alphabet, entries) in motifs.items():
        lines = ["MEME version 4", "", f"ALPHABET= {alphabet}", ""]
        for motif_id, name, consensus in entries:
            lines.append(f"MOTIF {motif_id} {name}")
            lines.append(f"letter-probability matrix: alength= 4 w= {len(consensus)} nsites= 20 E= 0")
            for letter in consensus:
                lines.append(" ".join("0.94" if b == letter else "0.02" for b in alphabet))
            lines.append("")
        paths[kind] = root / f"{kind}.meme"
        paths[kind].write_text("\n".join(lines), encoding="utf-8")

    profile = root / "tiny_novelty.yaml"
    profile.write_text(
        "extends: tiny\n"
        "model:\n"
        "  tokenizer:\n"
        "    rc_symmetric_router: true\n"
        "    use_rar: true\n"
        "  motif_module:\n"
        "    init: database\n"
        "    init_fraction: 0.25\n"
        f"    init_motif_files: [\"dna:{paths['dna'].as_posix()}\", \"rna:{paths['rna'].as_posix()}\"]\n",
        encoding="utf-8",
    )
    return {
        "fasta": str(fasta),
        "gtf": str(gtf),
        "structures": str(structures),
        "dna_meme": str(paths["dna"]),
        "profile": str(profile),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=None, help="defaults to a fresh temp dir")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--config", default="tiny")
    args = ap.parse_args()

    base = args.base_dir or tempfile.mkdtemp(prefix="helix_smoke_")
    half = max(1, args.steps // 2)
    common = ["--base-dir", base]
    run_name = "smoke"
    data_path = f"{base}/data/processed/synthetic.jsonl"

    run(
        "prepare",
        [*common, "prepare", "--source", "synthetic", "--config", args.config, "--out", f"{base}/data"],
    )
    run("train (interrupt)", [*common, "train", "--config", args.config, "--run-name", run_name,
                              "--data", data_path, "--steps", str(args.steps),
                              "--until-step", str(half)])
    run("resume", [*common, "train", "--config", args.config, "--run-name", run_name,
                   "--data", data_path, "--steps", str(args.steps), "--resume"])
    tagged = [
        "--config", args.config, "--run-name", run_name, "--tag", "latest",
        "--data", data_path,
    ]
    run("validate", [*common, "validate", *tagged])
    run("final-test", [*common, "final-test", *tagged])
    run("motif-export", [*common, "motif-export", *tagged])
    run(
        "continual",
        [*common, "continual", "--synthetic", "--config", args.config, "--tasks", "2", "--steps", "20"],
    )

    # ---- novelty workflows -------------------------------------------------------
    novelty = write_novelty_inputs(base)
    run(
        "compression-sweep",
        [*common, "compression-sweep", *tagged, "--thresholds", "0.4", "0.6",
         "--ratios", "3", "--seeds", "0"],
    )
    align = [*common, "boundary-align", "--config", args.config, "--run-name", run_name,
             "--tag", "latest", "--n-shuffle", "20"]
    run(
        "boundary-align (genome + motif scan)",
        [*align, "--fasta", novelty["fasta"], "--annotation", novelty["gtf"],
         "--n-windows", "16", "--window", "5", "--jaspar", novelty["dna_meme"],
         "--fimo-thresh", "1e-3"],
    )
    run("boundary-align (RNA structure)", [*align, "--data", novelty["structures"], "--window", "3"])
    novelty_steps = str(max(4, args.steps // 4))
    run(
        "train (rc-symmetric router + database PWM bank)",
        [*common, "train", "--config", novelty["profile"], "--run-name", "smoke-novelty",
         "--data", data_path, "--steps", novelty_steps],
    )
    run(
        "motif-export (database origins)",
        [*common, "motif-export", "--config", novelty["profile"], "--run-name", "smoke-novelty",
         "--tag", "latest", "--data", data_path],
    )
    meme = Path(base) / "results" / "runs" / "smoke-novelty" / "motifs" / "filters.meme"
    # Highest information content first: the 7-wide TGACTCA motif fills filter 0.
    if "MOTIF filter_0__SMK002.1 TFY" not in meme.read_text(encoding="utf-8"):
        raise SystemExit(f"SMOKE FAILED: {meme} does not name the database origin of filter 0")

    print(f"\nSMOKE PASSED. Artifacts under: {base}")


if __name__ == "__main__":
    main()
