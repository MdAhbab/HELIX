"""Fail-fast data loading, adapter fixtures, and evaluation provenance checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from helix.build import load_records
from helix.config.loader import load_config
from helix.data.adapters import prepare_gue
from helix.data.ingest import read_fasta
from helix.data.manifest import sha256_file
from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_records_requires_explicit_synthetic(tiny_config):
    with pytest.raises(ValueError, match="--synthetic"):
        load_records(tiny_config, None, synthetic=False)


def test_prepare_gue_fixture_preserves_labels_and_manifest(tmp_path):
    from helix.data.schema import read_jsonl

    manifest = prepare_gue("mini", FIXTURES / "gue_mini.csv", out_dir=tmp_path)
    assert manifest.n_records == 3
    assert manifest.license
    assert manifest.content_sha256
    processed = tmp_path / "processed" / "gue__mini.jsonl"
    assert processed.exists()
    assert sha256_file(processed) == manifest.content_sha256
    assert (tmp_path / "manifests" / "gue__mini.json").exists()
    labels = [record.function_label for record in read_jsonl(str(processed))]
    assert labels == ["0", "1", "0"]
    assert manifest.extra["source_checksums"]


def test_read_fasta_fixture():
    records = read_fasta(FIXTURES / "rfam_mini.fa", modality="RNA")
    assert len(records) == 2
    assert all(r.modality == "RNA" for r in records)
    assert records[0].record_id == "RF00001_example1"


def test_evaluation_rejects_mismatched_data_hash(tmp_path, tiny_config, datasets):
    from helix.cli import _data_hashes, _load_trained
    from helix.config.loader import save_config
    from helix.data.schema import write_jsonl
    from helix.model import HelixModel

    train, _, _ = datasets
    tiny_config.run.run_name = "prov"
    tiny_config.model.heads.n_domains = max(2, train.num_domains)
    model = HelixModel(tiny_config.model)

    data_a = tmp_path / "a.jsonl"
    data_b = tmp_path / "b.jsonl"
    write_jsonl(train.records[:8], str(data_a))
    write_jsonl(train.records[:4], str(data_b))
    assert sha256_file(data_a) != sha256_file(data_b)

    run_dir = tmp_path / tiny_config.run.output_root / "prov"
    ckpt_dir = tmp_path / tiny_config.run.checkpoint_root / "prov"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(tiny_config, run_dir / "config.yaml")
    mgr = CheckpointManager(ckpt_dir)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    hash_a = sha256_file(data_a)
    mgr.save(
        Checkpointable(model=model, optimizer=opt),
        TrainState(step=1, tokens_seen=10),
        tiny_config.to_dict(),
        tag="latest",
        manifest_hashes={"data_jsonl": hash_a},
    )

    with pytest.raises(ValueError, match="provenance mismatch"):
        _load_trained(
            tiny_config,
            tmp_path,
            "prov",
            data_b,
            "latest",
            synthetic=False,
        )

    payload = mgr.load_payload("latest", map_location="cpu")
    assert payload["manifest_hashes"] == {"data_jsonl": hash_a}
    assert _data_hashes(data_a) == payload["manifest_hashes"]
    assert _data_hashes(data_b) != payload["manifest_hashes"]
    _, _, downstream, _, provenance = _load_trained(
        tiny_config,
        tmp_path,
        "prov",
        data_b,
        "latest",
        synthetic=False,
        require_data_match=False,
    )
    assert downstream.records
    assert provenance["checkpoint_data_hashes"] == {"data_jsonl": hash_a}
    assert provenance["evaluation_data_hashes"] == {"data_jsonl": sha256_file(data_b)}
    assert provenance["checkpoint_data_match_required"] is False


def test_motif_routing_ablation_changes_forward(tiny_config, batch):
    from helix.eval.ablations import make_ablation_config
    from helix.model import HelixModel

    base = HelixModel(tiny_config.model)
    ablated_cfg = make_ablation_config(tiny_config, "no_motif_routing")
    ablated = HelixModel(ablated_cfg.model)
    out_base = base(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    out_abl = ablated(
        batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"]
    )
    assert out_base.hidden.shape == out_abl.hidden.shape
    assert ablated_cfg.model.motif_module.condition_routing is False


def test_motif_context_ablations_remove_pooled_context(tiny_config, batch):
    import torch

    from helix.eval.ablations import make_ablation_config
    from helix.model import HelixModel

    torch.manual_seed(0)
    base = HelixModel(tiny_config.model).eval()
    args = (batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    with torch.no_grad():
        out_base = base(*args)
    for name in ("no_motif_context", "no_motif_conditioning"):
        cfg = make_ablation_config(tiny_config, name)
        assert cfg.model.motif_module.segment_context is False
        ablated = HelixModel(cfg.model).eval()
        ablated.load_state_dict(base.state_dict(), strict=False)
        with torch.no_grad():
            out_abl = ablated(*args)
        assert out_abl.hidden.shape == out_base.hidden.shape
        assert not torch.allclose(out_abl.hidden, out_base.hidden)
    off = make_ablation_config(tiny_config, "no_motif_conditioning").model.motif_module
    assert not (off.condition_routing or off.use_cross_attention)


def test_active_loss_counts_are_logged(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    _, z_pos = model.embed_sequence(
        batch["pos_input_ids"],
        batch["pos_attention_mask"],
        batch["pos_modality"],
        batch["pos_strand"],
    )
    lo = compute_composite_loss(
        out,
        batch,
        tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
        z_pos=z_pos,
    )
    assert lo.terms["configured_loss_count"] >= 1
    assert lo.terms["active_loss_count"] >= 1
    assert lo.terms["active_loss_count"] <= lo.terms["configured_loss_count"]
    assert lo.terms["skipped_loss_count"] >= 0
    assert lo.statuses["ratio"] == "active"
    assert lo.statuses["motif"] in {"active_curated", "active_weak_activation"}
    assert lo.statuses["dom"].startswith(("active", "skipped"))


def test_official_gue_directory_keeps_dev_as_validation(tmp_path):
    from helix.config.schema import DataConfig
    from helix.data.pipeline import build_datasets
    from helix.data.schema import read_jsonl

    manifest = prepare_gue("prom_core_all", FIXTURES / "gue_task", out_dir=tmp_path)
    assert manifest.license
    assert set(manifest.split_stats["source_partitions"]) == {"train", "validation", "test"}
    assert all(len(value) == 64 for value in manifest.extra["source_checksums"].values())
    records = read_jsonl(str(tmp_path / "processed" / "gue__prom_core_all.jsonl"))
    for record in records:
        record.species = "human"
    config = DataConfig(split_group_key="species", val_fraction=0.5, test_fraction=0.5)
    train, val, test = build_datasets(records, config, seed=0)
    assert [record.function_label for record in train.records] == ["0", "1"]
    assert len(val) == 1 and len(test) == 1
    assert "dev.csv" in val.records[0].meta["source_file"]


def test_genomic_benchmark_class_folders_and_beacon_structure(tmp_path):
    from helix.data.adapters import prepare_beacon, prepare_genomic_benchmark
    from helix.data.schema import read_jsonl

    gb = prepare_genomic_benchmark("mini", FIXTURES / "gb_mini", out_dir=tmp_path)
    assert gb.n_records == 4
    assert gb.license
    assert set(gb.split_stats["source_partitions"]) == {"train", "test"}
    labels = {
        record.function_label
        for record in read_jsonl(str(tmp_path / "processed" / "genomic_benchmarks__mini.jsonl"))
    }
    assert labels == {"positive", "negative"}

    family = prepare_beacon("noncoding_rna_family", FIXTURES / "beacon_family", out_dir=tmp_path)
    assert family.split_stats["source_partitions"] == {"test": 2, "train": 2}
    structure = prepare_beacon("secondary_structure", FIXTURES / "beacon_ssp", out_dir=tmp_path)
    rows = read_jsonl(str(tmp_path / "processed" / "beacon__secondary_structure.jsonl"))
    by_sequence = {record.sequence: record for record in rows}
    paired = by_sequence["ACGUACGUACGUACGUACGU"]
    unpaired = by_sequence["UGCAUGCAUGCAUGCAUGCA"]
    assert paired.structure is not None and paired.structure[0] == 1
    assert len(paired.structure) == len(paired.sequence)
    assert unpaired.structure == [0] * len(unpaired.sequence)
    assert structure.n_records == 3


def _rfam_family_fasta(path, family, n_clusters, seed):
    """Write ``n_clusters`` unrelated 80-nt sequences, each with a one-base variant."""
    import numpy as np

    rng = np.random.default_rng(seed)
    lines = []
    for cluster in range(n_clusters):
        base = "".join(rng.choice(list("ACGU"), 80))
        variant = base[:-1] + ("A" if base[-1] != "A" else "C")
        lines += [f">{family}_c{cluster}a", base, f">{family}_c{cluster}b", variant]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_rfam_family_fixture_records_license_and_checksum(tmp_path):
    from helix.data.adapters import prepare_rfam_families, prepare_rfam_family

    # Two unrelated sequences are two homology clusters: too few for three splits.
    with pytest.raises(ValueError, match="at least 3"):
        prepare_rfam_family("RF00001", out_dir=tmp_path, source_path=FIXTURES / "rfam_mini.fa")

    raw = tmp_path / "raw"
    raw.mkdir()
    first, second = raw / "RF00001.fa", raw / "RF00005.fa"
    _rfam_family_fasta(first, "RF00001", 5, seed=1)
    _rfam_family_fasta(second, "RF00005", 4, seed=2)
    manifest = prepare_rfam_family("RF00001", out_dir=tmp_path, source_path=first)
    assert manifest.license == "CC0"
    assert manifest.n_records == 10
    assert manifest.extra["source_checksums"]
    multi = prepare_rfam_families(
        ["RF00001", "RF00005"],
        out_dir=tmp_path,
        source_paths={"RF00001": first, "RF00005": second},
    )
    assert multi.extra["families"] == ["RF00001", "RF00005"]
    assert multi.n_records == 18
    protocol = multi.extra["split_protocol"]
    assert protocol["protocol"] == "rfam_family_homology_clusters_v1"
    assert protocol["families"]["RF00001"]["n_clusters"] == 5
    assert set(multi.split_stats["source_partitions"]) == {"train", "validation", "test"}


def test_rfam_partition_keeps_clusters_whole_and_families_in_every_split(tmp_path):
    from helix.data.adapters import prepare_rfam_families
    from helix.data.pipeline import build_datasets
    from helix.data.schema import read_jsonl

    raw = tmp_path / "raw"
    raw.mkdir()
    paths = {}
    for seed, family in enumerate(("RF00001", "RF00005")):
        paths[family] = raw / f"{family}.fa"
        _rfam_family_fasta(paths[family], family, 6, seed=seed)
    prepare_rfam_families(["RF00001", "RF00005"], out_dir=tmp_path, source_paths=paths)
    records = read_jsonl(str(tmp_path / "processed" / "rfam__RF00001-RF00005.jsonl"))
    split_of_cluster: dict[str, set[str]] = {}
    for record in records:
        split_of_cluster.setdefault(record.meta["rfam_cluster"], set()).add(
            record.meta["source_split"]
        )
    assert len(split_of_cluster) == 12
    assert all(len(splits) == 1 for splits in split_of_cluster.values())
    config = load_config("research_16gb").data  # species key: Rfam has no species
    train, val, test = build_datasets(records, config, seed=0, apply_masking=False)
    for dataset in (train, val, test):
        assert {record.function_label for record in dataset.records} == {"RF00001", "RF00005"}


def test_gzip_split_names_and_metadata_columns(tmp_path):
    import gzip

    from helix.data.adapters import prepare_gue
    from helix.data.schema import read_jsonl

    raw = tmp_path / "raw"
    raw.mkdir()
    table = "sequence,label,ortholog_group,chrom,structure\nACGTACGTACGTACGTACGT,1,og1,chr1,0;1;2\n"
    for name in ("prom_core_all_train.csv.gz", "prom_core_all_test.csv.gz"):
        with gzip.open(raw / name, "wt", encoding="utf-8") as handle:
            handle.write(table)
    manifest = prepare_gue("prom_core_all", raw, out_dir=tmp_path / "out")
    assert set(manifest.split_stats["source_partitions"]) == {"train", "test"}
    record = read_jsonl(str(tmp_path / "out" / "processed" / "gue__prom_core_all.jsonl"))[0]
    assert record.ortholog_group == "og1"
    assert record.chrom == "chr1"
    assert record.structure == [0, 1, 2]


def test_official_split_is_not_reshuffled_and_unknown_labels_fail():
    from helix.config.schema import DataConfig
    from helix.data.pipeline import build_datasets
    from helix.data.schema import SequenceRecord

    config = DataConfig(split_group_key="species", val_fraction=0.5, test_fraction=0.5)
    records = [
        SequenceRecord(
            sequence="ACGTACGTACGTACGTACGT",
            species="human",
            meta={"source_split": "train"},
            record_id="a",
        ),
        SequenceRecord(
            sequence="TGCATGCATGCATGCATGCA",
            species="human",
            meta={"source_split": "test"},
            record_id="b",
        ),
    ]
    train, val, test = build_datasets(records, config, seed=1)
    assert len(train) == 1 and len(val) == 0 and len(test) == 1
    only_train = [
        SequenceRecord(
            sequence="ACGTACGTACGTACGTACGT",
            meta={"source_split": "train"},
            record_id=f"t{i}",
        )
        for i in range(4)
    ]
    train, val, test = build_datasets(only_train, config, seed=1)
    assert len(train) == 4 and len(val) == 0 and len(test) == 0
    mixed = [
        SequenceRecord(sequence="ACGTACGTACGTACGTACGT", meta={"source_split": "train"}),
        SequenceRecord(sequence="TGCATGCATGCATGCATGCA"),
    ]
    with pytest.raises(ValueError, match="mixes official"):
        build_datasets(mixed, config, seed=0)
    unknown = [SequenceRecord(sequence="ACGTACGTACGTACGTACGT", meta={"source_split": "holdout"})]
    with pytest.raises(ValueError, match="Unknown source_split"):
        build_datasets(unknown, config, seed=0)


def test_loso_groups_by_complete_homology_or_chromosome():
    from helix.data.schema import SequenceRecord
    from helix.eval.loso import partition_in_domain

    def record(species, orth, chrom, function, index):
        return SequenceRecord(
            sequence="ACGTACGTACGTACGTACGT",
            species=species,
            ortholog_group=orth,
            chrom=chrom,
            function_label=function,
            record_id=f"{species}-{index}",
        )

    records = [
        record("human", "og1", "chr1", "a", 0),
        record("human", "og1", "chr1", "b", 1),
        record("mouse", "og2", "chr2", "a", 2),
        record("mouse", "og2", "chr2", "b", 3),
        record("fly", "og3", "chr3", "a", 4),
    ]
    train, test, held, key = partition_in_domain(records, "fly", seed=0)
    assert key == "homology"
    assert held[0].species == "fly"
    assert {item.ortholog_group for item in train}.isdisjoint(
        {item.ortholog_group for item in test}
    )
    chromosomal = [
        record("human", None, "chr1", "a", 0),
        record("human", None, "chr1", "b", 1),
        record("mouse", None, "chr2", "a", 2),
        record("mouse", None, "chr2", "b", 3),
        record("fly", None, "chr3", "a", 4),
    ]
    _, _, _, key = partition_in_domain(chromosomal, "fly", seed=0)
    assert key == "chromosome"
    partial = [
        record("human", "og1", None, "a", 0),
        record("mouse", None, None, "b", 1),
        record("fly", "og3", None, "a", 2),
    ]
    with pytest.raises(ValueError, match="every in-domain record"):
        partition_in_domain(partial, "fly", seed=0)


def test_trainer_uses_structure_motif_and_metadata(tmp_path, tiny_config):
    from helix.data.collate import Collator
    from helix.data.dataset import HelixDataset
    from helix.data.schema import SequenceRecord
    from helix.model import HelixModel
    from helix.train.trainer import Trainer

    tiny_config.model.embedding.aux_track_dim = 1
    tiny_config.model.heads.rna_structure = True
    tiny_config.model.heads.n_domains = 4
    tiny_config.model.heads.motif_presence_dim = 2
    tiny_config.data.aux_track_dim = 1
    tiny_config.loss.lambda_struct = 1.0
    tiny_config.loss.lambda_motif = 1.0
    records = [
        SequenceRecord(
            sequence="ACGTACGTACGTACGTACGU",
            modality="RNA",
            species="human",
            function_label="family",
            ortholog_group="og1",
            aux_tracks={"reactivity": [0.1] * 20},
            structure=[0, 1, 2, 0] * 5,
            motif_labels=[0],
            record_id="rna1",
            meta={"source_split": "train", "assay": "shape"},
        ),
        SequenceRecord(
            sequence="UGCAUGCAUGCAUGCAUGCA",
            modality="RNA",
            species="mouse",
            function_label="family",
            ortholog_group="og1",
            aux_tracks={"reactivity": [0.2] * 20},
            structure=[0] * 20,
            motif_labels=[1],
            record_id="rna2",
            meta={"source_split": "train", "assay": "shape"},
        ),
    ]
    dataset = HelixDataset(records, tiny_config.data, training=False, n_motif_types=2, seed=0)
    batch = Collator()([dataset[0], dataset[1]])
    assert batch["aux_tracks"].shape[-1] == 1
    assert batch["structure"].shape == batch["input_ids"].shape
    assert batch["motif_labels"].shape == (2, 2)
    assert batch["source_splits"] == ["train", "train"]
    assert batch["ortholog_groups"] == ["og1", "og1"]
    assert batch["metadata"][0]["assay"] == "shape"
    model = HelixModel(tiny_config.model)
    trainer = Trainer(
        tiny_config,
        model,
        dataset,
        dataset,
        base_dir=tmp_path,
        manifest_hashes={"in_memory_records": "fixture"},
    )
    metrics = trainer.evaluate(max_batches=1)
    assert "struct" in metrics
    assert "motif" in metrics


def _uneven_rfam_fasta(path, family, sizes, seed):
    """Unrelated 80-nt bases; cluster ``i`` holds ``sizes[i]`` variants of its base."""
    import numpy as np

    rng = np.random.default_rng(seed)
    lines = []
    for cluster, size in enumerate(sizes):
        base = "".join(rng.choice(list("ACGU"), 80))
        for variant in range(size):
            lines += [f">{family}_c{cluster}v{variant}", base[:-1] + "ACGU"[variant % 4]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_rfam_cap_samples_whole_clusters_seeded_and_reports_cluster_fractions(tmp_path):
    import json

    from helix.data import adapters
    from helix.data.schema import read_jsonl

    sizes = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 4, 3, 2, 1, 1, 3, 2, 1, 1, 12]
    paths = {}
    for family, seed in (("RF00001", 1), ("RF00005", 2)):
        paths[family] = tmp_path / "in" / f"{family}.fa"
        paths[family].parent.mkdir(exist_ok=True)
        _uneven_rfam_fasta(paths[family], family, sizes, seed)

    def run(out, cap):
        manifest = adapters.prepare_rfam_families(
            ["RF00001", "RF00005"], out_dir=tmp_path / out, source_paths=paths, max_per_family=cap
        )
        records = read_jsonl(str(tmp_path / out / "processed" / "rfam__RF00001-RF00005.jsonl"))
        return manifest, records

    manifest, records = run("capped", 20)
    protocol = manifest.extra["split_protocol"]
    assert protocol["protocol"] == "rfam_family_homology_clusters_v2_capped"
    assert protocol["max_per_family"] == 20
    assert manifest.version == "15.1" and manifest.extra["rfam_release"] == "15.1"
    for family in ("RF00001", "RF00005"):
        row = protocol["families"][family]
        kept = [r for r in records if r.function_label == family]
        assert len(kept) == row["n_records"] <= 20
        assert row["n_in_file"] == row["n_pool"] == sum(sizes)
        assert row["largest_cluster_fraction_pool"] == round(12 / sum(sizes), 4)
        clusters = {}
        for record in kept:
            clusters.setdefault(record.meta["rfam_cluster"], []).append(record)
        # Whole clusters only, and a cluster never straddles two splits.
        for members in clusters.values():
            assert len({m.meta["source_split"] for m in members}) == 1
            assert len(members) in set(sizes)
        assert row["n_clusters"] == len(clusters) >= 3
        assert row["largest_cluster_fraction"] == round(
            max(len(m) for m in clusters.values()) / len(kept), 4
        )
    # Same seed, same selection; a different cap changes the task file name's hash input.
    again, again_records = run("again", 20)
    assert [r.record_id for r in again_records] == [r.record_id for r in records]
    assert json.loads(json.dumps(again.extra["split_protocol"])) == json.loads(
        json.dumps(protocol)
    )
    uncapped, all_records = run("uncapped", None)
    assert len(all_records) == 2 * sum(sizes)
    assert uncapped.extra["split_protocol"]["protocol"] == "rfam_family_homology_clusters_v1"
    assert uncapped.extra["split_protocol"]["families"]["RF00001"]["largest_cluster_fraction"] == (
        round(12 / sum(sizes), 4)
    )
    # A family under the cap is untouched even when a cap is set.
    _, roomy = run("roomy", 1000)
    assert len(roomy) == len(all_records)


def test_rfam_cap_pools_oversized_families_with_a_seeded_reservoir(tmp_path, monkeypatch):
    from helix.data import adapters

    monkeypatch.setattr(adapters, "RFAM_POOL_FACTOR", 2)
    path = tmp_path / "RF00001.fa"
    _uneven_rfam_fasta(path, "RF00001", [1] * 60, seed=3)
    first, total = adapters._read_rfam_family(path, "RF00001", 10)
    again, _ = adapters._read_rfam_family(path, "RF00001", 10)
    other, _ = adapters._read_rfam_family(path, "RF00005", 10)
    assert total == 60 and len(first) == 20
    assert [r.record_id for r in first] == [r.record_id for r in again]
    assert [r.record_id for r in first] != [r.record_id for r in other]
    assert [r.record_id for r in first] == sorted(
        (r.record_id for r in first), key=lambda rid: int(rid.split("_c")[1].split("v")[0])
    )
    manifest = adapters.prepare_rfam_families(
        ["RF00001", "RF00005"], out_dir=tmp_path / "out",
        source_paths={"RF00001": path, "RF00005": path}, max_per_family=10,
    )
    row = manifest.extra["split_protocol"]["families"]["RF00001"]
    assert (row["n_in_file"], row["n_pool"], row["n_records"]) == (60, 20, 10)


def _serve(handler_body):
    """Run a one-route HTTP server in a thread; returns (url, shutdown)."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            handler_body(self)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def shutdown():
        server.shutdown()
        server.server_close()

    return f"http://127.0.0.1:{server.server_address[1]}/file.fa.gz", shutdown


def test_http_download_is_atomic_complete_and_times_out(tmp_path):
    import gzip
    import os
    import socket
    import time

    from helix.data.adapters import _http_download

    payload = gzip.compress(os.urandom(4000))
    hits = []

    def good(handler):
        hits.append(1)
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    url, shutdown = _serve(good)
    try:
        dest = tmp_path / "raw" / "RF1.fa.gz"
        dest.parent.mkdir()
        dest.write_bytes(b"")  # a 0-byte file left by a killed download
        _http_download(url, dest)
        assert dest.read_bytes() == payload and len(hits) == 1
        _http_download(url, dest)  # complete cache: not fetched again
        assert len(hits) == 1
        dest.write_bytes(payload[: len(payload) // 2])  # truncated gzip
        _http_download(url, dest)
        assert dest.read_bytes() == payload and len(hits) == 2
        assert not list(dest.parent.glob("*.part"))
    finally:
        shutdown()

    def short(handler):  # promises more bytes than it sends
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload[:100])
        handler.close_connection = True

    url, shutdown = _serve(short)
    try:
        target = tmp_path / "raw" / "short.fa.gz"
        with pytest.raises(OSError):
            _http_download(url, target)
        assert not target.exists() and not list(target.parent.glob("short*.part"))
    finally:
        shutdown()

    release = []

    def stalled(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.flush()
        release.append(time.monotonic())
        time.sleep(3)

    url, shutdown = _serve(stalled)
    try:
        started = time.monotonic()
        with pytest.raises((TimeoutError, socket.timeout, OSError)):
            _http_download(url, tmp_path / "raw" / "stalled.fa.gz", timeout=0.5)
        assert time.monotonic() - started < 2.5
        assert not (tmp_path / "raw" / "stalled.fa.gz").exists()
    finally:
        shutdown()


class _FakeSplit(list):
    _fingerprint = "fp"
    info = None


def _fake_datasets(monkeypatch, calls, columns):
    import sys
    import types

    module = types.ModuleType("datasets")

    def load_dataset(repository, name=None, revision=None):
        calls.append({"repository": repository, "name": name, "revision": revision})
        rows = [{**columns, "label": i % 2} for i in range(3)]
        return {"train": _FakeSplit(rows), "test": _FakeSplit(rows)}

    module.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", module)


def test_huggingface_loads_use_pinned_revisions_and_record_them(tmp_path, monkeypatch):
    from helix.data import adapters

    calls: list[dict] = []
    _fake_datasets(monkeypatch, calls, {"sequence": "ACGTACGT"})
    gue = adapters.download_gue("prom_core_all", out_dir=tmp_path)
    assert calls[-1] == {
        "repository": "leannmlindsey/GUE", "name": "prom_core_all",
        "revision": adapters.PINNED_REVISIONS["leannmlindsey/GUE"],
    }
    assert gue.extra["source_revision"] == adapters.PINNED_REVISIONS["leannmlindsey/GUE"]
    assert gue.extra["source_repository"] == "leannmlindsey/GUE"
    explicit = adapters.download_gue("prom_core_all", out_dir=tmp_path, revision="abc123")
    assert calls[-1]["revision"] == "abc123" and explicit.extra["source_revision"] == "abc123"

    _fake_datasets(monkeypatch, calls, {"seq": "ACGTACGT"})
    gb = adapters.download_genomic_benchmark("human_nontata_promoters", out_dir=tmp_path)
    mirror = "katarinagresova/Genomic_Benchmarks_human_nontata_promoters"
    assert calls[-1] == {
        "repository": mirror, "name": None, "revision": adapters.PINNED_REVISIONS[mirror]
    }
    assert gb.extra["source_revision"] == adapters.PINNED_REVISIONS[mirror]
    assert gb.name == "genomic_benchmarks/human_nontata_promoters"

    _fake_datasets(monkeypatch, calls, {"sequence": "ACGUACGU"})
    beacon = adapters.download_beacon("noncoding_rna_family", out_dir=tmp_path)
    repo = adapters.BEACON_TASKS["noncoding_rna_family"]
    assert beacon.extra["source_revision"] == adapters.PINNED_REVISIONS[repo]
    for task in ("demo_coding_vs_intergenomic_seqs", "demo_human_or_worm", "dummy_mouse_enhancers_ensembl",
                 "human_enhancers_cohn", "human_enhancers_ensembl", "human_ensembl_regulatory",
                 "human_nontata_promoters", "human_ocr_ensembl"):
        sha = adapters.PINNED_REVISIONS[adapters.GENOMIC_BENCHMARKS_MIRROR.format(task=task)]
        assert len(sha) == 40 and set(sha) <= set("0123456789abcdef")

    local = adapters.prepare_gue(
        "mini", FIXTURES / "gue_mini.csv", out_dir=tmp_path / "local",
        source_repository="leannmlindsey/GUE",
    )
    assert local.extra["source_revision"] == adapters.PINNED_REVISIONS["leannmlindsey/GUE"]
    assert "source_revision" not in adapters.prepare_gue(
        "mini2", FIXTURES / "gue_mini.csv", out_dir=tmp_path / "local"
    ).extra


def test_rfam_download_url_is_the_pinned_release():
    from helix.data import adapters

    url = adapters.RFAM_FASTA_URL.format(release=adapters.RFAM_RELEASE, family="RF00005")
    assert url == "https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/fasta_files/RF00005.fa.gz"
    assert "CURRENT" not in url
