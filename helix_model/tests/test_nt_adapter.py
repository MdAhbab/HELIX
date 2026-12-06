"""Nucleotide Transformer (revised downstream tasks) adapter, from tiny local fixtures."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from helix.data import adapters
from helix.data.manifest import sha256_file
from helix.data.schema import read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"
NT_FIXTURE = FIXTURES / "nt_task"  # train.csv + test.csv shaped like the real parquet files
TASK = "promoter_tata"
EXTRA_SOURCES = Path(__file__).parents[1] / "data" / "eval_extra_sources.json"
KERNEL = Path(__file__).parents[2] / "cloud" / "kaggle" / "helix-eval-data" / "helix_eval_data.py"


def _write_parquet(directory: Path) -> None:
    """The fixture as parquet files with the dataset's column types."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import csv

    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        with open(NT_FIXTURE / f"{split}.csv", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        table = pa.table(
            {
                "sequence": [row["sequence"] for row in rows],
                "name": [row["name"] for row in rows],
                "label": pa.array([int(row["label"]) for row in rows], type=pa.int32()),
                "task": [row["task"] for row in rows],
            }
        )
        pq.write_table(table, directory / f"{split}.parquet")


def test_nt_tasks_are_the_18_dataset_directories_and_pinned():
    assert len(adapters.NT_TASKS) == len(set(adapters.NT_TASKS)) == 18
    assert {"promoter_all", "enhancers_types", "splice_sites_donors", "H2AFZ", "H4K20me1"} <= set(
        adapters.NT_TASKS
    )
    assert adapters.PINNED_REVISIONS[adapters.NT_REPOSITORY] == adapters.NT_REVISION
    assert len(adapters.NT_REVISION) == 40 and set(adapters.NT_REVISION) <= set("0123456789abcdef")


def test_nt_pin_matches_the_eval_sources_file_and_the_eval_data_kernel():
    if not EXTRA_SOURCES.is_file():  # the Kaggle code bundle ships neither data/ nor cloud/
        pytest.skip("data/eval_extra_sources.json is not part of this tree")
    sources = json.loads(EXTRA_SOURCES.read_text(encoding="utf-8"))
    pinned = {item["repo_id"]: item["commit_sha"] for item in sources["hf_datasets"]}
    assert pinned[adapters.NT_REPOSITORY] == adapters.NT_REVISION
    if not KERNEL.is_file():
        pytest.skip("cloud/ is not part of this tree")
    spec = importlib.util.spec_from_file_location("helix_eval_data_kernel", KERNEL)
    assert spec is not None and spec.loader is not None
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    assert kernel.NT_REVISION == adapters.NT_REVISION
    assert tuple(kernel.NT_TASKS) == adapters.NT_TASKS


def test_prepare_nt_local_csv_keeps_official_splits_labels_and_provenance(tmp_path):
    manifest = adapters.prepare_nt(TASK, tmp_path, input_path=NT_FIXTURE)
    assert manifest.name == f"nt/{TASK}"
    assert manifest.n_records == 9
    assert manifest.license and "not declared" in manifest.license
    assert manifest.split_stats["source_partitions"] == {"test": 3, "train": 6}  # no validation
    processed = tmp_path / "processed" / f"nt__{TASK}.jsonl"
    assert manifest.content_sha256 == sha256_file(processed)
    assert (tmp_path / "manifests" / f"nt__{TASK}.json").is_file()
    assert manifest.extra["source_repository"] == adapters.NT_REPOSITORY
    assert manifest.extra["source_revision"] == adapters.NT_REVISION
    assert manifest.extra["source_origin"] == "local_input"
    assert sorted(manifest.extra["source_checksums"]) == ["test.csv", "train.csv"]

    records = read_jsonl(str(processed))
    assert [r.meta["source_split"] for r in records] == ["train"] * 6 + ["test"] * 3
    assert all(r.modality == "DNA" and r.species == "homo_sapiens" for r in records)
    assert [r.function_label for r in records] == [1, 0, 1, 1, 0, 1, 1, 0, 0]
    assert all(isinstance(r.function_label, int) for r in records)
    first, last = records[0], records[-1]
    assert (first.chrom, first.start, first.end) == ("chr1", 1000, 1040)
    assert (last.chrom, last.start, last.end) == ("chr20", 8000, 8040)
    assert first.meta["source_name"] == "chr1:1000-1040|1"
    assert first.meta["source_config"] == TASK
    # Names repeat inside a split (rows 2 and 3 of train), so the id is the row index.
    assert records[2].meta["source_name"] == records[3].meta["source_name"]
    assert len({r.record_id for r in records}) == 9
    assert records[2].record_id == f"nt:{TASK}:train:2"
    assert b"\r" not in processed.read_bytes()
    assert b"\r" not in (tmp_path / "manifests" / f"nt__{TASK}.json").read_bytes()


def test_prepare_nt_parquet_and_csv_inputs_give_the_same_payload(tmp_path):
    csv_manifest = adapters.prepare_nt(TASK, tmp_path / "csv", input_path=NT_FIXTURE)
    # A copy of the dataset repository (one folder per task) and a folder of its files.
    _write_parquet(tmp_path / "mirror" / TASK)
    mirror = adapters.prepare_nt(TASK, tmp_path / "mirror_out", input_path=tmp_path / "mirror")
    direct = adapters.prepare_nt(TASK, tmp_path / "direct_out", input_path=tmp_path / "mirror" / TASK)
    assert mirror.content_sha256 == csv_manifest.content_sha256
    assert direct.content_sha256 == csv_manifest.content_sha256
    assert sorted(mirror.extra["source_checksums"]) == ["test.parquet", "train.parquet"]


def test_prepare_nt_normalises_crlf_input_to_lf_output(tmp_path):
    crlf = tmp_path / "crlf"
    crlf.mkdir()
    for split in ("train", "test"):
        text = (NT_FIXTURE / f"{split}.csv").read_text(encoding="utf-8")
        (crlf / f"{split}.csv").write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    manifest = adapters.prepare_nt(TASK, tmp_path / "out", input_path=crlf)
    reference = adapters.prepare_nt(TASK, tmp_path / "ref", input_path=NT_FIXTURE)
    assert manifest.content_sha256 == reference.content_sha256
    assert b"\r" not in (tmp_path / "out" / "processed" / f"nt__{TASK}.jsonl").read_bytes()


def test_prepare_nt_downloads_the_pinned_files_through_the_atomic_downloader(tmp_path, monkeypatch):
    _write_parquet(tmp_path / "served")
    calls: list[tuple[str, Path]] = []

    def fake_download(url, dest, **kwargs):
        calls.append((url, Path(dest)))
        name = url.rsplit("/", 1)[-1]
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp_path / "served" / name, dest)
        return Path(dest)

    monkeypatch.setattr(adapters, "_http_download", fake_download)
    out = tmp_path / "data"
    manifest = adapters.prepare_nt(TASK, out)
    base = f"https://huggingface.co/datasets/{adapters.NT_REPOSITORY}/resolve/{adapters.NT_REVISION}"
    assert [url for url, _ in calls] == [f"{base}/{TASK}/train.parquet", f"{base}/{TASK}/test.parquet"]
    assert calls[0][1] == out / "raw" / "nt" / adapters.NT_REVISION / TASK / "train.parquet"
    assert manifest.extra["source_revision"] == adapters.NT_REVISION == manifest.version
    assert manifest.extra["source_origin"] == "download"
    assert manifest.preprocessing["source_files"] == [
        f"raw/nt/{adapters.NT_REVISION}/{TASK}/train.parquet",
        f"raw/nt/{adapters.NT_REVISION}/{TASK}/test.parquet",
    ]
    assert set(manifest.extra["source_checksums"]) == set(manifest.preprocessing["source_files"])
    assert manifest.n_records == 9

    other = adapters.prepare_nt(TASK, out, revision="abc123")
    assert calls[-1][0] == f"https://huggingface.co/datasets/{adapters.NT_REPOSITORY}/resolve/abc123/{TASK}/test.parquet"
    assert other.extra["source_revision"] == "abc123"
    # The same bytes give the same payload whichever revision they were fetched at.
    assert other.content_sha256 == manifest.content_sha256


def test_prepare_nt_single_file_needs_a_split(tmp_path):
    odd = tmp_path / "rows.csv"
    shutil.copy(NT_FIXTURE / "test.csv", odd)
    with pytest.raises(ValueError, match="source_split"):
        adapters.prepare_nt(TASK, tmp_path / "out", input_path=odd)
    manifest = adapters.prepare_nt(TASK, tmp_path / "out", input_path=odd, source_split="test")
    assert manifest.split_stats["source_partitions"] == {"test": 3}


def test_prepare_nt_fails_closed_on_bad_input(tmp_path):
    with pytest.raises(ValueError, match="Unsupported Nucleotide Transformer task"):
        adapters.prepare_nt("promoter", tmp_path, input_path=NT_FIXTURE)
    with pytest.raises(ValueError, match="belongs to task"):
        adapters.prepare_nt("enhancers", tmp_path, input_path=NT_FIXTURE)
    with pytest.raises(FileNotFoundError):
        adapters.prepare_nt(TASK, tmp_path, input_path=tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No train/test"):
        adapters.prepare_nt(TASK, tmp_path, input_path=empty)

    twice = tmp_path / "twice"
    twice.mkdir()
    shutil.copy(NT_FIXTURE / "train.csv", twice / "train.csv")
    shutil.copy(NT_FIXTURE / "train.csv", twice / "train.tsv")
    with pytest.raises(ValueError, match="More than one file"):
        adapters.prepare_nt(TASK, tmp_path, input_path=twice)

    nolabel = tmp_path / "nolabel"
    nolabel.mkdir()
    (nolabel / "train.csv").write_text("sequence,name\nACGT,chr1:1-5|1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the column"):
        adapters.prepare_nt(TASK, tmp_path, input_path=nolabel)

    badlabel = tmp_path / "badlabel"
    badlabel.mkdir()
    (badlabel / "train.csv").write_text("sequence,label\nACGT,high\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-integer label"):
        adapters.prepare_nt(TASK, tmp_path, input_path=badlabel)


def test_prepare_nt_without_names_leaves_coordinates_empty(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "train.csv").write_text("sequence,label\nacgtn,0\nACGTA,1\n", encoding="utf-8")
    (plain / "test.csv").write_text("sequence,label\nTTTTT,1\n", encoding="utf-8")
    adapters.prepare_nt(TASK, tmp_path / "out", input_path=plain)
    records = read_jsonl(str(tmp_path / "out" / "processed" / f"nt__{TASK}.jsonl"))
    assert [(r.chrom, r.start, r.end) for r in records] == [(None, None, None)] * 3
    assert "source_name" not in records[0].meta
    assert records[0].sequence == "acgtn"  # the sequence is stored as given


def test_cli_prepare_source_nt(tmp_path, capsys):
    from helix.cli import main

    with pytest.raises(SystemExit):
        main(["prepare", "--help"])
    help_text = capsys.readouterr().out
    assert "{synthetic,gue,genomic_benchmarks,rfam,beacon,nt}" in help_text
    assert all(name in help_text for name in adapters.NT_TASKS)

    main(["prepare", "--source", "nt", "--task", TASK, "--input", str(NT_FIXTURE), "--out", str(tmp_path)])
    assert f"Prepared 9 records for nt/{TASK}" in capsys.readouterr().out
    assert (tmp_path / "processed" / f"nt__{TASK}.jsonl").is_file()
    with pytest.raises(ValueError, match="Unsupported Nucleotide Transformer task"):
        main(["prepare", "--source", "nt", "--task", "prom_core_all", "--input", str(NT_FIXTURE),
              "--out", str(tmp_path)])
