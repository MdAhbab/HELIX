"""Span masking and leakage-safe grouped splits."""

from __future__ import annotations

import numpy as np

from helix.config.schema import DataConfig, MaskingConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.data.masking import IGNORE_INDEX, span_mask
from helix.data.schema import SequenceRecord
from helix.data.splits import grouped_split, split_stats


def test_span_mask_only_labels_masked_positions():
    rng = np.random.default_rng(0)
    ids = np.array([4, 5, 6, 7, 8] * 20, dtype=np.int64)  # 100 bases
    corrupted, labels = span_mask(ids, MaskingConfig(mlm_probability=0.15), rng)
    masked = labels != IGNORE_INDEX
    # Labels only where masked; original recoverable there.
    assert masked.sum() > 0
    assert np.array_equal(labels[masked], ids[masked])
    # A reasonable fraction is masked.
    assert 0.05 < masked.mean() < 0.4


def test_span_mask_respects_maskable():
    rng = np.random.default_rng(1)
    ids = np.array([4, 5, 6, 7] * 10, dtype=np.int64)
    maskable = np.zeros_like(ids, dtype=bool)
    maskable[5:15] = True
    _, labels = span_mask(ids, MaskingConfig(mlm_probability=0.5), rng, maskable=maskable)
    masked = np.nonzero(labels != IGNORE_INDEX)[0]
    assert masked.size > 0
    assert masked.min() >= 5 and masked.max() < 15


def _recs(n, species):
    return [SequenceRecord(sequence="ACGT" * 5, species=s, record_id=f"r{i}")
            for i, s in enumerate(species[:n])]


def test_grouped_split_no_species_leakage():
    species = [f"sp{i % 6}" for i in range(120)]
    recs = [SequenceRecord(sequence="ACGT" * 5, species=s, record_id=f"r{i}")
            for i, s in enumerate(species)]
    train, val, test = grouped_split(recs, "species", 0.2, 0.2, seed=0)
    stats = split_stats(train, val, test, "species")
    assert stats["group_overlap_train_val"] == 0
    assert stats["group_overlap_train_test"] == 0
    assert stats["group_overlap_val_test"] == 0
    assert stats["n_train"] + stats["n_val"] + stats["n_test"] == len(recs)


def test_aux_structure_and_ortholog_positive_are_collated():
    config = DataConfig(max_length=32, min_length=4, aux_track_dim=1)
    config.augmentation.reverse_complement_prob = 0.0
    config.augmentation.ortholog_positive_prob = 1.0
    records = [
        SequenceRecord(
            sequence="ACGT" * 5,
            modality="DNA",
            species="human",
            function_label="promoter",
            ortholog_group="orth1",
            aux_tracks={"conservation": [0.5] * 20},
            structure=[0, 1, 2, 0] * 5,
            record_id="human1",
        ),
        SequenceRecord(
            sequence="TGCA" * 5,
            modality="DNA",
            species="mouse",
            function_label="promoter",
            ortholog_group="orth1",
            aux_tracks={"conservation": [0.2] * 20},
            record_id="mouse1",
        ),
    ]
    dataset = HelixDataset(records, config, emit_positive=True, seed=0)
    first = dataset[0]
    assert first["positive_kind"] == "ortholog"
    batch = Collator()(list(dataset))
    assert batch["aux_tracks"].shape == (2, 24, 1)
    assert batch["structure"].shape == batch["input_ids"].shape
    assert batch["pos_aux_tracks"].shape == (2, 24, 1)


def test_downstream_datasets_are_not_mlm_masked():
    from helix.data.pipeline import build_datasets
    from helix.vocab import MASK_ID

    records = [
        SequenceRecord(sequence="ACGT" * 20, function_label=str(i % 2), record_id=f"r{i}")
        for i in range(12)
    ]
    config = DataConfig(max_length=128, val_fraction=0.25, test_fraction=0.25)
    masked, _, _ = build_datasets(records, config, seed=0)
    clean_train, _, clean_test = build_datasets(records, config, seed=0, apply_masking=False)
    assert any((masked[i]["input_ids"] == MASK_ID).any() for i in range(len(masked)))
    for dataset in (clean_train, clean_test):
        for index in range(len(dataset)):
            item = dataset[index]
            assert not (item["input_ids"] == MASK_ID).any()
            assert (item["labels"] == IGNORE_INDEX).all()


def test_split_seed_keeps_one_split_across_training_seeds():
    from helix.data.pipeline import build_datasets

    records = [
        SequenceRecord(sequence="ACGT" * 8, species=f"sp{i % 6}", record_id=f"r{i}")
        for i in range(24)
    ]
    config = DataConfig(split_group_key="species", val_fraction=0.2, test_fraction=0.2)
    config.split_seed = 0

    def species(seed: int) -> list[set[str | None]]:
        return [
            {record.species for record in dataset.records}
            for dataset in build_datasets(records, config, seed=seed)
        ]

    assert species(0) == species(1) == species(2)
    config.split_seed = None
    assert len({tuple(tuple(sorted(g)) for g in species(seed)) for seed in range(6)}) > 1


def test_function_ids_follow_label_order_not_file_order():
    """Binary AUPRC scores id 1 as positive, so label "1" must map to id 1."""
    from helix.data.pipeline import build_datasets

    records = [
        SequenceRecord(
            sequence="ACGT" * 8,
            function_label=label,
            record_id=f"r{i}",
            meta={"source_split": "train" if i < 4 else "test"},
        )
        for i, label in enumerate(["1", "0", "1", "0", "1", "0"])
    ]
    train, _, test = build_datasets(records, DataConfig(), seed=0, apply_masking=False)
    for dataset in (train, test):
        for index, record in enumerate(dataset.records):
            assert dataset[index]["function"] == int(record.function_label)
    numeric = build_datasets(
        [
            SequenceRecord(sequence="ACGT" * 8, function_label=str(v), record_id=f"n{v}")
            for v in (10, 2, 1)
        ],
        DataConfig(val_fraction=0.0, test_fraction=0.0),
        seed=0,
    )[0]
    assert [numeric.function_vocab.get(v) for v in ("1", "2", "10")] == [1, 2, 3]


def test_grouped_split_fails_closed_instead_of_making_one_group():
    import pytest

    from helix.data.pipeline import build_datasets

    config = DataConfig(split_group_key="species", val_fraction=0.2, test_fraction=0.2)
    no_species = [
        SequenceRecord(sequence="ACGU" * 8, function_label="RF00001", record_id=f"r{i}")
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="needs 'species' on every record"):
        build_datasets(no_species, config, seed=0)
    one_species = [
        SequenceRecord(sequence="ACGT" * 8, species="human", record_id=f"h{i}")
        for i in range(10)
    ]
    with pytest.raises(ValueError, match=r"split empty \(1 group"):
        build_datasets(one_species, config, seed=0)


def test_span_mask_never_targets_n_positions():
    from helix.vocab import N_ID

    rng = np.random.default_rng(3)
    ids = np.array([4, 5, N_ID, N_ID, 6, 7, N_ID, 4] * 25, dtype=np.int64)
    config = MaskingConfig(mlm_probability=0.9, mask_token_prob=0.0, random_token_prob=1.0)
    for _ in range(20):
        corrupted, labels = span_mask(ids, config, rng)
        assert (labels[ids == N_ID] == IGNORE_INDEX).all()
        assert (corrupted[ids == N_ID] == N_ID).all()
    all_n = np.full(30, N_ID, dtype=np.int64)
    corrupted, labels = span_mask(all_n, MaskingConfig(), rng)
    assert (labels == IGNORE_INDEX).all() and np.array_equal(corrupted, all_n)


def test_span_mask_random_replacement_respects_modality():
    from helix.vocab import A_ID, C_ID, G_ID, T_ID, U_ID

    config = MaskingConfig(mlm_probability=1.0, mask_token_prob=0.0, random_token_prob=1.0)
    ids = np.array([A_ID, C_ID, G_ID, T_ID, U_ID] * 200, dtype=np.int64)
    drawn = {}
    for modality in ("DNA", "RNA"):
        corrupted, labels = span_mask(ids, config, np.random.default_rng(0), modality=modality)
        drawn[modality] = set(corrupted[labels != IGNORE_INDEX].tolist())
    assert drawn["DNA"] == {A_ID, C_ID, G_ID, T_ID}
    assert drawn["RNA"] == {A_ID, C_ID, G_ID, U_ID}
    # Without a modality it is inferred from the sequence itself.
    rna = np.array([A_ID, C_ID, G_ID, U_ID] * 200, dtype=np.int64)
    dna = np.array([A_ID, C_ID, G_ID, T_ID] * 200, dtype=np.int64)
    for ids_, forbidden in ((rna, T_ID), (dna, U_ID)):
        corrupted, labels = span_mask(ids_, config, np.random.default_rng(1))
        assert forbidden not in set(corrupted[labels != IGNORE_INDEX].tolist())


def _unpinned_reference_split(records, key, val_fraction, test_fraction, seed):
    """The grouped split as it was before ``split_pin``: permute sorted keys, slice."""
    unique = sorted({r.group_key(key) for r in records})
    order = [unique[i] for i in np.random.default_rng(seed).permutation(len(unique))]
    n_test = int(round(test_fraction * len(order)))
    n_val = int(round(val_fraction * len(order)))
    test_groups, val_groups = set(order[:n_test]), set(order[n_test : n_test + n_val])
    out = ([], [], [])
    for record in records:
        group = record.group_key(key)
        out[2 if group in test_groups else 1 if group in val_groups else 0].append(record.record_id)
    return out


def test_split_pin_none_reproduces_the_unpinned_split_exactly():
    for n_groups in (4, 6, 9, 17, 30):
        records = [
            SequenceRecord(sequence="ACGT" * 5, species=f"sp{i % n_groups:02d}", record_id=f"r{i}")
            for i in range(n_groups * 3)
        ]
        for val_fraction, test_fraction in ((0.1, 0.1), (0.2, 0.2), (0.15, 0.25), (0.0, 0.3)):
            for seed in range(4):
                expected = _unpinned_reference_split(records, "species", val_fraction, test_fraction, seed)
                for pin in (None, {}, {"train": [], "validation": [], "test": []}):
                    got = grouped_split(records, "species", val_fraction, test_fraction, seed, pin=pin)
                    assert tuple([r.record_id for r in part] for part in got) == expected
    # A fixed literal as well, so a change to the permutation convention is caught.
    records = [SequenceRecord(sequence="ACGT" * 5, species=f"sp{i}", record_id=f"r{i}") for i in range(10)]
    train, val, test = grouped_split(records, "species", 0.2, 0.2, seed=0)
    assert sorted({r.species for r in test}) == ["sp4", "sp6"]
    assert sorted({r.species for r in val}) == ["sp2", "sp7"]
    assert (len(train), len(val), len(test)) == (6, 2, 2)


def test_split_pin_keeps_groups_in_place_and_sizes_from_total_group_count():
    from helix.data.pipeline import compute_split_stats

    records = [
        SequenceRecord(sequence="ACGT" * 5, species=f"sp{i % 10}", record_id=f"r{i}") for i in range(50)
    ]
    pin = {"train": ["sp0", "sp1", "sp2"], "validation": ["sp9"]}
    for seed in range(6):
        train, val, test = grouped_split(records, "species", 0.2, 0.2, seed=seed, pin=pin)
        groups = [{r.species for r in part} for part in (train, val, test)]
        assert {"sp0", "sp1", "sp2"} <= groups[0]
        assert "sp9" in groups[1]
        assert (len(groups[0]), len(groups[1]), len(groups[2])) == (6, 2, 2)  # 10 groups total
        assert sum(map(len, groups)) == 10
    config = DataConfig(split_group_key="species", val_fraction=0.2, test_fraction=0.2, split_pin=pin)
    stats = compute_split_stats(records, config, seed=0)
    assert stats["split_pin"] == pin
    assert stats["group_overlap_train_test"] == 0
    assert compute_split_stats(records, DataConfig(split_group_key="species"), seed=0)["split_pin"] is None


def test_split_pin_fails_closed_on_bad_pins():
    import pytest

    records = [SequenceRecord(sequence="ACGT" * 5, species=f"sp{i}", record_id=f"r{i}") for i in range(8)]
    with pytest.raises(ValueError, match="absent from the data"):
        grouped_split(records, "species", 0.2, 0.2, pin={"train": ["sp99"]})
    with pytest.raises(ValueError, match="pinned twice"):
        grouped_split(records, "species", 0.2, 0.2, pin={"train": ["sp1"], "test": ["sp1"]})
    with pytest.raises(ValueError, match="pinned twice"):
        grouped_split(records, "species", 0.2, 0.2, pin={"train": ["sp1", "sp1"]})
    with pytest.raises(ValueError, match="Unknown split_pin"):
        grouped_split(records, "species", 0.2, 0.2, pin={"dev": ["sp1"]})


def test_split_pin_threads_through_config_and_build_datasets():
    from helix.config import HelixConfig, load_config
    from helix.data.pipeline import build_datasets

    cfg = load_config("tiny", overrides={"data": {"split_pin": {"train": ["sp0"], "test": ["sp1"]}}})
    assert cfg.data.split_pin == {"train": ["sp0"], "test": ["sp1"]}
    assert HelixConfig.from_dict(cfg.to_dict()).data.split_pin == cfg.data.split_pin
    assert load_config("tiny").data.split_pin is None
    records = [
        SequenceRecord(sequence="ACGT" * 8, species=f"sp{i % 6}", record_id=f"r{i}") for i in range(24)
    ]
    config = DataConfig(
        split_group_key="species", val_fraction=0.2, test_fraction=0.2,
        split_pin={"train": ["sp0", "sp1"], "test": ["sp2"]},
    )
    for seed in range(3):
        train, val, test = build_datasets(records, config, seed=seed, apply_masking=False)
        assert {"sp0", "sp1"} <= {r.species for r in train.records}
        assert "sp2" in {r.species for r in test.records}


def _joint_records():
    """Six species with DNA and RNA plus one RNA-only group, as in the joint corpus."""
    records = [
        SequenceRecord(sequence="ACGT" * 8, modality=mod, species=f"sp{i % 6}", record_id=f"{mod}{i}")
        for i in range(24) for mod in ("DNA", "RNA")
    ]
    records += [SequenceRecord(sequence="ACGU" * 8, modality="RNA", species="rnacentral_multi",
                               record_id=f"rc{i}") for i in range(4)]
    return records


def test_modality_filter_applies_after_the_joint_split_and_keeps_its_pins():
    import pytest

    from helix.data.pipeline import build_datasets

    records = _joint_records()
    config = DataConfig(split_group_key="species", val_fraction=0.2, test_fraction=0.2,
                        split_pin={"train": ["sp0", "rnacentral_multi"]})
    joint = build_datasets(records, config, seed=0, apply_masking=False)
    # dna_only failed here on Kaggle: the RNA-only pinned group vanished before the split.
    dna = build_datasets(records, config, seed=0, apply_masking=False, keep_modalities={"DNA"})
    rna = build_datasets(records, config, seed=0, apply_masking=False, keep_modalities={"RNA"})
    for part in range(3):
        joint_species = {r.species for r in joint[part].records}
        assert {r.modality for r in dna[part].records} == {"DNA"}
        assert {r.modality for r in rna[part].records} == {"RNA"}
        assert {r.species for r in dna[part].records} == joint_species - {"rnacentral_multi"}
        assert {r.species for r in rna[part].records} == joint_species
    with pytest.raises(ValueError, match="after the modality filter"):
        build_datasets(records, config, seed=0, apply_masking=False, keep_modalities={"PROTEIN"})


def test_downstream_task_data_is_not_modality_filtered(tmp_path):
    import pytest

    from helix.build import build_run_data
    from helix.config import load_config
    from helix.data.schema import write_jsonl

    path = tmp_path / "task.jsonl"
    write_jsonl([SequenceRecord(sequence="ACGT" * 8, modality="DNA", species=f"sp{i % 6}",
                                record_id=f"r{i}", function_label=str(i % 2)) for i in range(24)], str(path))
    cfg = load_config("tiny", overrides={"data": {"include_modalities": ["RNA"], "split_group_key": "species",
                                                  "val_fraction": 0.2, "test_fraction": 0.2}})
    # rna_only failed here on Kaggle: every DNA benchmark task was emptied by the filter.
    data = build_run_data(cfg, path, emit_positive=False, apply_masking=False, filter_modalities=False)
    assert len(data.records) == 24
    with pytest.raises(ValueError, match="No records match"):
        build_run_data(cfg, path, emit_positive=False, apply_masking=False)


def test_augmentation_mutations_and_indels_respect_modality_and_leave_n_alone():
    from helix.data.augment import random_indel, random_substitution
    from helix.vocab import A_ID, C_ID, G_ID, N_ID, T_ID, U_ID

    rng = np.random.default_rng(0)
    rna = np.array([A_ID, C_ID, G_ID, U_ID, N_ID] * 400, dtype=np.int64)
    dna = np.array([A_ID, C_ID, G_ID, T_ID, N_ID] * 400, dtype=np.int64)
    for ids, forbidden in ((rna, T_ID), (dna, U_ID)):
        sub = random_substitution(ids, 0.5, rng)
        ind = random_indel(ids, 0.5, rng)
        assert forbidden not in set(sub.tolist()) and forbidden not in set(ind.tolist())
        assert (sub[ids == N_ID] == N_ID).all()
        assert (sub != ids).any()
    # An explicit modality wins over inference (a sequence with neither T nor U).
    acg = np.array([A_ID, C_ID, G_ID] * 400, dtype=np.int64)
    assert U_ID not in set(random_substitution(acg, 0.5, rng, rna=False).tolist())
    assert T_ID not in set(random_substitution(acg, 0.5, rng, rna=True).tolist())
    assert T_ID not in set(random_indel(acg, 0.5, rng, rna=True).tolist())
