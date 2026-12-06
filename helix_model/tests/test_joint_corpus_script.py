"""Checks for the repository scripts in ``helix_model/scripts``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from helix.data.manifest import sha256_file
from helix.data.schema import read_jsonl


def test_joint_corpus_writes_windowed_records_and_provenance(tmp_path):
    sources = []
    for index, (modality, sequence) in enumerate(
        [
            ("DNA", "ACGT" * 10),
            ("RNA", "ACGU" * 10),
            ("DNA", "TGCA" * 10),
        ]
    ):
        path = tmp_path / f"source{index}.fa"
        path.write_text(f">record{index}\n{sequence}\n", encoding="utf-8")
        sources.append(
            {
                "name": f"source{index}",
                "purpose": "pretraining",
                "path": path.name,
                "modality": modality,
                "species": f"species{index}",
                "source_url": f"https://example.invalid/source{index}",
                "version": "fixture-v1",
                "license": "fixture-only",
                "sha256": sha256_file(path),
            }
        )
    source_manifest = tmp_path / "sources.json"
    source_manifest.write_text(
        json.dumps({"name": "fixture-joint", "sources": sources}),
        encoding="utf-8",
    )
    output = tmp_path / "joint.jsonl"
    manifest_output = tmp_path / "joint.manifest.json"
    script = Path(__file__).parents[1] / "scripts" / "prepare_joint_corpus.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sources",
            str(source_manifest),
            "--out",
            str(output),
            "--manifest-out",
            str(manifest_output),
            "--window",
            "20",
            "--stride",
            "20",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    records = read_jsonl(str(output))
    assert {record.modality for record in records} == {"DNA", "RNA"}
    assert {record.species for record in records} == {
        "species0",
        "species1",
        "species2",
    }
    assert all(len(record.sequence) == 20 for record in records)
    manifest = json.loads(manifest_output.read_text(encoding="utf-8"))
    assert manifest["content_sha256"] == sha256_file(output)
    assert manifest["extra"]["evaluation_corpora_included"] is False
    assert len(manifest["extra"]["sources"]) == 3


def test_manuscript_check_needs_only_the_paper_folder(tmp_path, monkeypatch, capsys):
    script = Path(__file__).parents[1] / "scripts" / "check_manuscript.py"
    spec = importlib.util.spec_from_file_location("check_manuscript", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (module.ROOT / "helix_model" / "scripts" / "check_manuscript.py").is_file()

    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "references.bib").write_text("@article{key1,\n title={T}}\n", encoding="utf-8")
    results_tex = paper / "results.tex"
    results_tex.write_text(
        "Planned comparison over three seeds. Status: not yet measured.\n", encoding="utf-8"
    )
    main_tex = paper / "main.tex"
    main_tex.write_text(
        "\\begin{abstract}Short abstract \\cite{key1}.\\end{abstract}\n", encoding="utf-8"
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "PAPER", paper)
    module.main()
    assert "Manuscript checks passed" in capsys.readouterr().out

    main_tex.write_text(
        "\\begin{abstract}Short \u2014 abstract \\cite{key1}.\\end{abstract}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="dash"):
        module.main()

    main_tex.write_text(
        "\\begin{abstract}Short abstract \\cite{key1}.\\end{abstract}\n", encoding="utf-8"
    )
    results_tex.write_text("The full model reached MCC 0.83.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="result-like values"):
        module.main()


def _load_script(name: str):
    script = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _write_with_manifest(records, data_dir: Path, stem: str) -> Path:
    from helix.data.manifest import Manifest
    from helix.data.schema import write_jsonl

    path = data_dir / "processed" / f"{stem}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, str(path))
    Manifest(name=stem, n_records=len(records), content_sha256=sha256_file(path)).write(
        data_dir / "manifests" / f"{stem}.json"
    )
    return path


def test_decontamination_removes_both_strand_overlap_and_fails_closed(tmp_path):
    import numpy as np

    from helix.data.encoding import decode_ids, encode_sequence, reverse_complement_ids
    from helix.data.schema import SequenceRecord

    rng = np.random.default_rng(0)
    corpus = []
    for index in range(12):
        modality = "DNA" if index % 2 == 0 else "RNA"
        sequence = "".join(rng.choice(list("ACGT" if modality == "DNA" else "ACGU"), 200))
        corpus.append(
            SequenceRecord(
                sequence=sequence, modality=modality, species=f"sp{index % 3}", record_id=f"w{index}"
            )
        )
    data_dir = tmp_path / "data"
    corpus_path = _write_with_manifest(corpus, data_dir, "joint")
    reverse_strand = decode_ids(reverse_complement_ids(encode_sequence(corpus[0].sequence[50:130])))
    from_rna_window = corpus[1].sequence[20:100].replace("U", "T")
    train_only = corpus[2].sequence[0:80]
    evaluation = [
        SequenceRecord(sequence=reverse_strand, function_label="1", record_id="e1",
                       meta={"source_split": "test"}),
        SequenceRecord(sequence=from_rna_window, function_label="0", record_id="e2",
                       meta={"source_split": "validation"}),
        SequenceRecord(sequence=train_only, function_label="0", record_id="e3",
                       meta={"source_split": "train"}),
    ]
    eval_path = _write_with_manifest(evaluation, data_dir, "gue__task")
    module = _load_script("decontaminate")
    out = data_dir / "processed" / "joint_decontam.jsonl"
    manifest_out = data_dir / "manifests" / "joint_decontam.json"
    removed_out = data_dir / "manifests" / "joint_decontam.removed.jsonl"
    manifest = module.decontaminate(corpus_path, [eval_path], out, manifest_out, removed_out)

    kept = {record.record_id for record in read_jsonl(str(out))}
    assert kept == {f"w{index}" for index in range(12)} - {"w0", "w1"}
    removed = [json.loads(line) for line in removed_out.read_text().splitlines()]
    assert {(row["record_id"], row["evaluation_record_id"]) for row in removed} == {
        ("w0", "e1"),
        ("w1", "e2"),
    }
    info = manifest.extra["decontamination"]
    assert info["n_removed"] == 2 and info["removed_ids_sha256"] == sha256_file(removed_out)
    from helix.data.manifest import data_provenance_hashes

    assert data_provenance_hashes(out, require_manifest=True)["data_jsonl"] == sha256_file(out)

    with pytest.raises(FileNotFoundError):
        module.decontaminate(
            corpus_path, [data_dir / "processed" / "missing.jsonl"], out, manifest_out, removed_out
        )
    with pytest.raises(ValueError, match="at least one --eval"):
        module.decontaminate(corpus_path, [], out, manifest_out, removed_out)
    with pytest.raises(ValueError, match="no records in the checked splits"):
        module.decontaminate(
            corpus_path, [eval_path], out, manifest_out, removed_out, eval_splits=("unspecified",)
        )
    no_manifest = tmp_path / "loose.jsonl"
    no_manifest.write_text(eval_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="manifest"):
        module.decontaminate(corpus_path, [no_manifest], out, manifest_out, removed_out)

    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parents[1] / "scripts" / "decontaminate.py"),
            "--corpus", str(corpus_path), "--eval", str(eval_path),
            "--out", str(out), "--manifest-out", str(manifest_out),
        ],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "2 removed" in completed.stdout


def _source(path: Path, name: str, modality: str, species: str, **extra) -> dict:
    return {
        "name": name,
        "purpose": "pretraining",
        "path": path.name,
        "modality": modality,
        "species": species,
        "source_url": f"https://example.invalid/{name}",
        "version": "fixture-v1",
        "license": "fixture-only",
        "sha256": sha256_file(path),
        **extra,
    }


def _prepare(module, tmp_path: Path, sources: list[dict], stem: str = "joint", **kwargs):
    source_manifest = tmp_path / f"{stem}.sources.json"
    source_manifest.write_text(json.dumps({"name": stem, "sources": sources}), encoding="utf-8")
    output = tmp_path / f"{stem}.jsonl"
    manifest_output = tmp_path / f"{stem}.manifest.json"
    manifest = module.prepare(source_manifest, output, manifest_output, **kwargs)
    return manifest, output


def test_joint_corpus_maps_iupac_filters_n_and_windows_rna(tmp_path):
    import gzip

    module = _load_script("prepare_joint_corpus")
    dna = tmp_path / "sp0.dna.fa"
    # CRLF line endings, soft-masked bases, and a DNA U must all normalize.
    dna.write_bytes(
        b">chr1 description\r\nACGTRYacgtACGTAC\r\nGUAC" + b"N" * 10
        + b"ACGTACGTAC\r\nACGTTGCAACGT\r\n"
    )
    rna = tmp_path / "sp1.rna.fa.gz"
    with gzip.open(rna, "wb") as handle:
        handle.write(b">tx1\nNNACGUACGUNN\n>tx2\n" + b"ACGT" * 5 + b"GGCAT" * 4 + b"A\n>tx3\nACG\n")
    duplicate = tmp_path / "sp2.dna.fa"
    duplicate.write_text(">contig\nACGTNNACGTACGTACGTAC" + "GGCCTTAA" * 3 + "\n", encoding="utf-8")
    sources = [
        _source(dna, "sp0_dna", "DNA", "sp0"),
        _source(rna, "sp1_rna", "RNA", "sp1"),
        _source(duplicate, "sp2_dna", "DNA", "sp2"),
    ]
    manifest, output = _prepare(
        module, tmp_path, sources, window=20, stride=20, min_length=8, max_n_fraction=0.25
    )

    assert b"\r\n" not in output.read_bytes()
    assert manifest.content_sha256 == sha256_file(output)
    records = {record.record_id: record for record in read_jsonl(str(output))}
    assert records["sp0_dna:chr1:0-20"].sequence == "ACGTNNACGTACGTACGTAC"
    assert records["sp0_dna:chr1:40-52"].sequence == "ACGTTGCAACGT"
    assert "sp0_dna:chr1:20-40" not in records  # 50% N
    tx1 = records["sp1_rna:tx1:2-10"]  # terminal N trimmed; coordinates in the record frame
    assert (tx1.sequence, tx1.chrom, tx1.modality) == ("ACGUACGU", None, "RNA")
    assert records["sp1_rna:tx2:0-20"].sequence == "ACGU" * 5
    assert {key for key in records if key.startswith("sp1_rna:tx2")} == {
        "sp1_rna:tx2:0-20",
        "sp1_rna:tx2:20-40",
    }
    assert "sp2_dna:contig:0-20" not in records  # duplicate of sp0 after R/Y -> N

    rows = {row["name"]: row for row in manifest.extra["sources"]}
    assert rows["sp0_dna"]["n_iupac_mapped_to_n"] == 2
    assert (rows["sp0_dna"]["n_windows_seen"], rows["sp0_dna"]["n_windows_n_dropped"]) == (3, 1)
    assert (rows["sp0_dna"]["n_windows_kept"], rows["sp0_dna"]["n_bases_kept"]) == (2, 32)
    assert rows["sp1_rna"]["n_rna_terminal_n_trimmed"] == 4
    assert rows["sp1_rna"]["n_windows_too_short"] == 2  # tx2 tail and tx3
    assert rows["sp1_rna"]["n_windows_kept"] == 3
    assert rows["sp2_dna"]["n_windows_dedup_dropped"] == 1
    assert rows["sp2_dna"]["max_bases"] is None
    assert manifest.extra["duplicates_removed"] == 1
    assert manifest.extra["iupac_mapped_to_n"] == 2
    assert manifest.preprocessing["max_n_fraction"] == 0.25
    assert manifest.preprocessing["default_max_bases"] == {"DNA": None, "RNA": None}
    assert manifest.split_stats["species:sp0"] == 2

    bad = tmp_path / "bad.fa"
    bad.write_text(">x\nACGT1ACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Unsupported DNA symbols in bad.fa: \['1'\]"):
        _prepare(module, tmp_path, [*sources, _source(bad, "bad", "DNA", "sp3")], stem="bad",
                 window=20, stride=20, min_length=8)
    assert not (tmp_path / "bad.jsonl").exists()
    assert not (tmp_path / "bad.jsonl.tmp").exists()


def test_joint_corpus_maps_x_to_n_and_drops_invalid_rna_records(tmp_path):
    module = _load_script("prepare_joint_corpus")
    rna = tmp_path / "rnacentral.fa"
    # X (RNAcentral's unknown base) becomes N; a record with another symbol is dropped.
    rna.write_text(">r1\nACGUXACGUACGU\n>r2\nACGU1ACGU\n>r3\nGGCAUGGCAU\n", encoding="utf-8")
    dna = tmp_path / "sp0.dna.fa"
    dna.write_text(">chr1\nACGTACGTACGTAC\n", encoding="utf-8")
    other = tmp_path / "sp2.dna.fa"
    other.write_text(">chr1\nTTGCATTGCATTGC\n", encoding="utf-8")
    sources = [
        _source(dna, "sp0_dna", "DNA", "sp0"),
        _source(rna, "rna_multi", "RNA", "sp1"),
        _source(other, "sp2_dna", "DNA", "sp2"),
    ]
    manifest, output = _prepare(
        module, tmp_path, sources, window=20, stride=20, min_length=8, max_n_fraction=0.25
    )

    records = {record.record_id: record for record in read_jsonl(str(output))}
    assert records["rna_multi:r1:0-13"].sequence == "ACGUNACGUACGU"
    assert not any(key.startswith("rna_multi:r2") for key in records)
    assert "rna_multi:r3:0-10" in records
    rows = {row["name"]: row for row in manifest.extra["sources"]}
    assert rows["rna_multi"]["n_rna_records_invalid_dropped"] == 1
    assert rows["rna_multi"]["n_iupac_mapped_to_n"] == 1
    assert manifest.extra["rna_records_invalid_dropped"] == 1


def test_joint_corpus_budget_sampling_is_seeded_bounded_and_nested(tmp_path):
    import numpy as np

    module = _load_script("prepare_joint_corpus")
    rng = np.random.default_rng(0)
    genome = tmp_path / "sp0.dna.fa"
    bases = "".join(rng.choice(list("ACGT"), 4000))
    genome.write_text(">chr1\n" + "\n".join(bases[i : i + 60] for i in range(0, 4000, 60)) + "\n",
                      encoding="utf-8")
    small = tmp_path / "sp2.dna.fa"
    small.write_text(">c\n" + "".join(rng.choice(list("ACGT"), 200)) + "\n", encoding="utf-8")
    rna = tmp_path / "sp1.rna.fa"
    rna.write_text(">t1\n" + "".join(rng.choice(list("ACGU"), 100)) + "\n", encoding="utf-8")

    def run(stem, max_bases, seed):
        sources = [
            _source(genome, "sp0_dna", "DNA", "sp0", max_bases=max_bases),
            _source(rna, "sp1_rna", "RNA", "sp1", max_bases=None),  # explicit null: uncapped
            _source(small, "sp2_dna", "DNA", "sp2"),  # takes the DNA default
        ]
        manifest, output = _prepare(
            module, tmp_path, sources, stem=stem, window=20, stride=20, min_length=8,
            sample_seed=seed, default_max_bases_dna=60, default_max_bases_rna=10,
        )
        rows = {row["name"]: row for row in manifest.extra["sources"]}
        starts = [r.start for r in read_jsonl(str(output)) if r.species == "sp0"]
        return manifest, output, rows, starts

    manifest, output, rows, starts = run("a", 1000, 0)
    assert 1000 - 40 <= rows["sp0_dna"]["n_bases_kept"] <= 1000
    assert rows["sp0_dna"]["n_windows_eligible"] == 200
    assert rows["sp0_dna"]["n_windows_kept"] + rows["sp0_dna"]["n_windows_sampled_out"] == 200
    assert 0 < rows["sp0_dna"]["sampled_key_fraction"] < 1
    assert starts == sorted(starts)  # file order is kept
    assert (rows["sp2_dna"]["max_bases"], rows["sp2_dna"]["max_bases_origin"]) == (60, "default")
    assert rows["sp2_dna"]["n_bases_kept"] <= 60
    assert (rows["sp1_rna"]["max_bases"], rows["sp1_rna"]["max_bases_origin"]) == (None, "source")
    assert rows["sp1_rna"]["n_bases_kept"] == 100
    assert manifest.preprocessing["sample_seed"] == 0

    _, again, _, starts_again = run("b", 1000, 0)
    assert again.read_bytes() == output.read_bytes()
    assert starts_again == starts
    _, _, _, other_seed = run("c", 1000, 1)
    assert other_seed != starts
    _, _, _, smaller = run("d", 500, 0)
    assert set(smaller) < set(starts)  # a smaller budget keeps a subset of the same windows

    completed = subprocess.run(
        [
            sys.executable, str(Path(__file__).parents[1] / "scripts" / "prepare_joint_corpus.py"),
            "--sources", str(tmp_path / "a.sources.json"), "--out", str(tmp_path / "cli.jsonl"),
            "--manifest-out", str(tmp_path / "cli.manifest.json"), "--window", "20",
            "--stride", "20", "--min-length", "8", "--max-n-fraction", "0.1",
            "--sample-seed", "3", "--default-max-bases-dna", "6e1", "--default-max-bases-rna", "50",
        ],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    cli = json.loads((tmp_path / "cli.manifest.json").read_text(encoding="utf-8"))
    assert cli["preprocessing"]["default_max_bases"] == {"DNA": 60, "RNA": 50}
    assert cli["preprocessing"]["sample_seed"] == 3
    with pytest.raises(ValueError, match="max_bases must be a positive integer"):
        run("e", 0, 0)


def _windows(name, species, modality, contig, sequence, spans):
    from helix.data.schema import SequenceRecord

    return [
        SequenceRecord(
            sequence=sequence[start:end], modality=modality, species=species,
            chrom=contig if modality == "DNA" else None, start=start, end=end,
            record_id=f"{name}:{contig}:{start}-{end}",
            meta={"pretraining_source": name, "source_record_id": contig},
        )
        for start, end in spans
    ]


def test_decontamination_removes_windows_straddled_by_an_evaluation_sequence(tmp_path):
    import numpy as np

    from helix.data.schema import SequenceRecord

    rng = np.random.default_rng(1)

    def random(n, alphabet="ACGT"):
        return "".join(rng.choice(list(alphabet), n))

    s, t, u, v, w = random(800), random(600), random(200), random(200), random(400)
    r, r2 = random(400, "ACGU"), random(200, "ACGU")
    corpus = [
        *_windows("dna_a", "sp0", "DNA", "chr1", s, [(0, 200), (200, 400), (400, 600), (600, 800)]),
        *_windows("dna_b", "sp1", "DNA", "chr9", t, [(0, 200), (400, 600)]),  # sampled: gap
        *_windows("dna_c", "sp2", "DNA", "chrA", u, [(0, 200)]),
        *_windows("dna_c", "sp2", "DNA", "chrB", v, [(0, 200)]),  # another record
        *_windows("dna_d", "sp0", "DNA", "c1", w, [(0, 200), (190, 390)]),  # overlapping
        *_windows("rna_e", "sp1", "RNA", "tx", r, [(0, 200), (200, 400)]),
        *_windows("rna_f", "sp2", "RNA", "tx2", r2, [(0, 200)]),
    ]
    data_dir = tmp_path / "data"
    corpus_path = _write_with_manifest(corpus, data_dir, "joint")
    evaluation = [
        ("e1", s[150:250]),  # straddles dna_a 0-200 | 200-400
        ("e2", s[650:750]),  # inside dna_a 600-800 only
        ("e3", t[150:250]),  # half in a window that was not kept
        ("e4", u[150:200] + v[0:50]),  # "straddles" two different records
        ("e5", w[140:250]),  # straddles overlapping windows
        ("e6", r[150:250].replace("U", "T")),  # straddles RNA windows
    ]
    eval_path = _write_with_manifest(
        [SequenceRecord(sequence=seq, record_id=rid, meta={"source_split": "test"})
         for rid, seq in evaluation],
        data_dir, "gue__straddle",
    )
    module = _load_script("decontaminate")
    index = module.EvaluationIndex(31)
    for row, (rid, seq) in enumerate(evaluation):
        index.add("x", SequenceRecord(sequence=seq, record_id=rid), row)
    index.freeze()
    # Without the pair check, e1 survives: each half holds well under half its 31-mers.
    assert index.best_match(s[0:200])[1] < 0.5 and index.best_match(s[200:400])[1] < 0.5

    out = data_dir / "processed" / "joint_decontam.jsonl"
    removed_out = data_dir / "manifests" / "joint_decontam.removed.jsonl"
    manifest = module.decontaminate(
        corpus_path, [eval_path], out, data_dir / "manifests" / "joint_decontam.json", removed_out
    )
    removed = {
        row["record_id"]: row
        for row in map(json.loads, removed_out.read_text(encoding="utf-8").splitlines())
    }
    assert {rid: row["reason"] for rid, row in removed.items()} == {
        "dna_a:chr1:0-200": "straddle",
        "dna_a:chr1:200-400": "straddle",
        "dna_a:chr1:600-800": "window",
        "dna_d:c1:0-200": "straddle",
        "dna_d:c1:190-390": "straddle",
        "rna_e:tx:0-200": "straddle",
        "rna_e:tx:200-400": "straddle",
    }
    assert removed["dna_a:chr1:0-200"]["paired_record_id"] == "dna_a:chr1:200-400"
    assert removed["dna_a:chr1:200-400"]["evaluation_record_id"] == "e1"
    assert removed["rna_e:tx:0-200"]["evaluation_record_id"] == "e6"
    kept = {record.record_id for record in read_jsonl(str(out))}
    assert "dna_a:chr1:400-600" in kept  # neighbour of a window-level removal stays
    assert {"dna_b:chr9:0-200", "dna_c:chrA:0-200", "dna_c:chrB:0-200"} <= kept
    assert b"\r\n" not in out.read_bytes()
    info = manifest.extra["decontamination"]
    assert (info["n_removed"], info["n_removed_window"], info["n_removed_straddle"]) == (7, 1, 6)
    assert (info["n_straddling_pairs"], info["n_adjacent_pairs_checked"]) == (3, 5)
    assert info["n_evaluation_kmers_indexed"] == sum(len(seq) - 30 for _, seq in evaluation)


def _canonical_set(sequence: str, k: int) -> set[str]:
    """Pure-Python canonical k-mers (both strands, U as T); k-mers with other symbols drop."""
    upper = sequence.upper().replace("U", "T")
    complement = str.maketrans("ACGT", "TGCA")
    out = set()
    for start in range(len(upper) - k + 1):
        kmer = upper[start : start + k]
        if set(kmer) <= set("ACGT"):
            out.add(min(kmer, kmer.translate(complement)[::-1]))
    return out


def _oracle_removals(corpus, evaluation, k: int, threshold: float) -> dict[str, str]:
    """Reference decontamination: set arithmetic on k-mer strings, no NumPy."""
    eval_sets = [_canonical_set(sequence, k) for sequence in evaluation]

    def over(kmers: set[str]) -> set[int]:
        return {
            index
            for index, eval_set in enumerate(eval_sets)
            if eval_set and len(kmers & eval_set) / len(eval_set) >= threshold
        }

    own = [over(_canonical_set(record.sequence, k)) for record in corpus]
    removed = {record.record_id: "window" for record, hit in zip(corpus, own, strict=True) if hit}
    for (left, left_over), (right, right_over) in zip(
        zip(corpus, own, strict=True), list(zip(corpus, own, strict=True))[1:], strict=False
    ):
        same_contig = left.meta["source_record_id"] == right.meta["source_record_id"]
        if not (same_contig and left.start < right.start <= left.end):
            continue
        merged = left.sequence + right.sequence[left.end - right.start :]
        both = over(_canonical_set(merged, k)) - left_over - right_over
        if both:
            removed.setdefault(left.record_id, "straddle")
            removed.setdefault(right.record_id, "straddle")
    return removed


def test_decontamination_matches_a_pure_python_reference_on_random_input(tmp_path):
    import numpy as np

    from helix.data.encoding import decode_ids, encode_sequence, reverse_complement_ids
    from helix.data.schema import SequenceRecord

    rng = np.random.default_rng(7)
    k = 13
    module = _load_script("decontaminate")

    def random_sequence(n, alphabet="ACGT", n_rate=0.0):
        symbols = rng.choice(list(alphabet), n)
        symbols[rng.random(n) < n_rate] = "N"
        return "".join(symbols)

    # The batched lookup equals the one-sequence lookup, including N and too-short input.
    lookup = module.EvaluationIndex(k)
    for row in range(40):
        record = SequenceRecord(sequence=random_sequence(60, "ACGT", 0.02), record_id=f"p{row}")
        lookup.add("x", record, row)
    lookup.freeze()
    texts = [random_sequence(int(n), "ACGTU", 0.03) for n in rng.integers(0, 200, 30)]
    texts += [random_sequence(500, "ACGT")]
    for text, found in zip(texts, lookup.batch_hits(texts), strict=True):
        assert np.array_equal(found, lookup.hits(text))

    total_straddle = 0
    for trial in range(3):
        corpus = []
        for contig in range(5):
            modality = "RNA" if contig % 2 else "DNA"
            sequence = random_sequence(300, "ACGU" if modality == "RNA" else "ACGT", 0.01)
            cuts = [0, 60, 120, 170, 240, 300] if contig % 2 == 0 else [0, 80, 160, 240]
            overlap = 10 if contig == 4 else 0  # windows that overlap instead of touching
            spans = [(max(0, a - overlap), b) for a, b in zip(cuts, cuts[1:], strict=False)]
            for start, end in spans[: 3 + trial]:
                corpus.append(
                    SequenceRecord(
                        sequence=sequence[start:end], modality=modality, species=f"sp{contig % 3}",
                        chrom=f"c{contig}", start=start, end=end,
                        record_id=f"c{contig}:{start}-{end}",
                        meta={"pretraining_source": "src", "source_record_id": f"c{contig}"},
                    )
                )
        evaluation = []
        for _ in range(25):
            record = corpus[int(rng.integers(0, len(corpus)))]
            start = int(rng.integers(0, 30))
            piece = record.sequence[start : start + int(rng.integers(20, 55))]
            if rng.random() < 0.5:  # reverse strand, RNA written as DNA
                piece = decode_ids(reverse_complement_ids(encode_sequence(piece.replace("U", "T"))))
            evaluation.append(piece)
        for index in range(0, len(corpus) - 1, 2):  # fragments across cuts
            evaluation.append(corpus[index].sequence[-20:] + corpus[index + 1].sequence[:25])
        evaluation.append(random_sequence(80))  # unrelated
        # Unrelated records keep both modalities and three species after removals.
        fillers = [
            SequenceRecord(
                sequence=random_sequence(80, "ACGU" if i % 2 else "ACGT"),
                modality="RNA" if i % 2 else "DNA", species=f"sp{i % 3}",
                record_id=f"filler{i}",
            )
            for i in range(6)
        ]
        data_dir = tmp_path / f"trial{trial}"
        corpus_path = _write_with_manifest([*corpus, *fillers], data_dir, "joint")
        eval_path = _write_with_manifest(
            [SequenceRecord(sequence=text, record_id=f"e{i}", meta={"source_split": "test"})
             for i, text in enumerate(evaluation)],
            data_dir, "gue__random",
        )
        removed_out = data_dir / "manifests" / "removed.jsonl"
        module.decontaminate(
            corpus_path, [eval_path], data_dir / "processed" / "out.jsonl",
            data_dir / "manifests" / "out.json", removed_out, k=k,
        )
        actual = {
            row["record_id"]: row["reason"]
            for row in map(json.loads, removed_out.read_text(encoding="utf-8").splitlines())
        }
        expected = _oracle_removals(corpus, evaluation, k, 0.5)
        assert actual.keys() == expected.keys()
        assert actual == expected
        assert expected, "the fixture must exercise removals"
        total_straddle += sum(reason == "straddle" for reason in expected.values())
    assert total_straddle > 0


def test_joint_corpus_tolerates_unknown_fields_and_a_missing_sha256(tmp_path):
    module = _load_script("prepare_joint_corpus")
    sources = []
    for index, (modality, text) in enumerate(
        [("DNA", "ACGT" * 6), ("RNA", "ACGU" * 6), ("DNA", "TTGCA" * 5)]
    ):
        path = tmp_path / f"s{index}.fa"
        path.write_text(f">r{index}\n{text}\n", encoding="utf-8")
        entry = _source(path, f"s{index}", modality, f"sp{index}", expected_bytes=1234, note="x")
        if index == 0:
            del entry["sha256"]  # not verified
        elif index == 1:
            entry["sha256"] = None
        sources.append(entry)
    manifest, output = _prepare(module, tmp_path, sources, window=20, stride=20, min_length=8)
    rows = {row["name"]: row for row in manifest.extra["sources"]}
    assert (rows["s0"]["sha256_declared"], rows["s0"]["sha256_verified"]) == (None, False)
    assert (rows["s1"]["sha256_declared"], rows["s1"]["sha256_verified"]) == (None, False)
    assert rows["s2"]["sha256_declared"] == rows["s2"]["sha256"] and rows["s2"]["sha256_verified"]
    assert rows["s0"]["sha256"] == sha256_file(tmp_path / "s0.fa")
    assert "expected_bytes" not in rows["s0"]
    wrong = dict(sources[2], sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _prepare(module, tmp_path, [*sources[:2], wrong], stem="wrong", window=20, stride=20,
                 min_length=8)


def test_jsonl_and_manifests_use_lf_line_endings(tmp_path):
    from helix.data.manifest import Manifest
    from helix.data.schema import SequenceRecord, write_jsonl

    jsonl = tmp_path / "x.jsonl"
    write_jsonl([SequenceRecord(sequence="ACGT", record_id=f"r{i}") for i in range(3)], str(jsonl))
    assert b"\r" not in jsonl.read_bytes() and jsonl.read_bytes().count(b"\n") == 3
    manifest_path = Manifest(name="x", description="line one", n_records=3).write(tmp_path / "m.json")
    assert b"\r" not in manifest_path.read_bytes()
