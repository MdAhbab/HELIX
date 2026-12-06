"""Novelty features: compression knob, strand-symmetric router, PWM priming, boundary alignment."""

from __future__ import annotations

import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from helix.build import build_model
from helix.config import load_config
from helix.config.schema import MotifModuleConfig, TokenizerConfig
from helix.model import HelixModel
from helix.model.rc import reverse_complement_view
from helix.model.tokenizer import DynamicChunkTokenizer, RouterMirror
from helix.train.checkpoint import Checkpointable, CheckpointManager, TrainState
from helix.utils import seed_everything
from helix.vocab import CLS_ID, N_ID, PAD_ID, SEP_ID, T_ID, U_ID, Modality, Strand

FIXTURES = Path(__file__).parent / "fixtures" / "motifs"
DNA_MEME = FIXTURES / "mini_dna.meme"
RNA_MEME = FIXTURES / "mini_rna.meme"


# ---------------------------------------------------------------- helpers ----------
def _wrapped_batch(seed: int = 0, lengths=(62, 55, 40, 23), width: int = 64):
    """[CLS] bases [SEP] rows of different lengths: DNA/RNA, + and unknown strand, an N run."""
    g = torch.Generator().manual_seed(seed)
    b = len(lengths)
    ids = torch.full((b, width), PAD_ID)
    modality = torch.zeros(b, width, dtype=torch.long)
    strand = torch.zeros(b, width, dtype=torch.long)
    for row, n in enumerate(lengths):
        bases = torch.randint(4, 8, (n - 2,), generator=g)
        rna = row == 1
        if rna:
            bases[bases == T_ID] = U_ID
        if row == 2:
            bases[5:9] = N_ID
        ids[row, 0] = CLS_ID
        ids[row, 1 : n - 1] = bases
        ids[row, n - 1] = SEP_ID
        modality[row, :n] = Modality.RNA if rna else Modality.DNA
        strand[row, :n] = Strand.FORWARD if row % 2 == 0 else Strand.UNKNOWN
    return ids, ids.ne(PAD_ID), modality, strand


def _model(**tokenizer) -> HelixModel:
    cfg = load_config("tiny")
    for key, value in tokenizer.items():
        setattr(cfg.model.tokenizer, key, value)
    seed_everything(0)
    return HelixModel(cfg.model).eval()


def _assert_mirrored(out_x, out_rc, view, mask) -> None:
    """seg(RC(x)) == mirror(seg(x)): edges via the partner map, bases via M - 1 - k."""
    for row in range(mask.shape[0]):
        valid = int(mask[row].sum())
        partner = view.edge_partner[row, :valid]
        bx = out_x.boundaries[row, :valid]
        has = partner >= 0
        assert torch.equal(bx[has], out_rc.boundaries[row][partner[has]])
        assert torch.all(bx[~has] == 1)  # edges mirroring a row end are forced
        m = int(out_x.n_segments[row])
        region = torch.nonzero(view.region[row]).flatten()
        mirror = view.index[row, region]
        assert torch.equal(
            out_x.seg_index[row, region], m - 1 - out_rc.seg_index[row, mirror]
        )
    assert torch.equal(out_x.n_segments, out_rc.n_segments)


def _forward_both(model, ids, mask, modality, strand):
    view = reverse_complement_view(ids, mask, modality, strand, flip_special_strand=True)
    with torch.no_grad():
        out_x = model(ids, mask, modality, strand).tokenizer
        out_rc = model(view.input_ids, mask, view.modality, view.strand).tokenizer
    return out_x, out_rc, view


def _save_run(tmp_path: Path, cfg, run_name: str, *, tag: str = "best", model=None) -> None:
    from helix.config.loader import save_config

    cfg.run.run_name = run_name
    run_dir = tmp_path / cfg.run.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    model = model or build_model(cfg, initialize_motifs=False)
    CheckpointManager(tmp_path / cfg.run.checkpoint_root / run_name).save(
        Checkpointable(model=model),
        TrainState(step=1),
        cfg.to_dict(),
        tag=tag,
        manifest_hashes={"data_jsonl": "0" * 64},
    )


def _labelled_jsonl(path: Path, n: int = 40) -> Path:
    from helix.data import SyntheticSpec, generate_synthetic_records
    from helix.data.schema import write_jsonl

    records = generate_synthetic_records(
        SyntheticSpec(n_records=n, n_motif_types=16, n_species=2, n_functions=2,
                      length_range=(48, 110), seed=0)
    )
    write_jsonl(records, str(path))
    return path


# ======================================================= strand-symmetric router =====
def test_rc_view_is_an_involution_with_a_mirrored_edge_map():
    ids, mask, modality, strand = _wrapped_batch()
    no_sep = ids.clone()
    no_sep[3, 22] = 4  # row 3 loses its [SEP]: its last base joins the flipped region
    for batch_ids in (ids, no_sep):
        aux = torch.randn(*batch_ids.shape, 2)
        once = reverse_complement_view(batch_ids, mask, modality, strand, aux, flip_special_strand=True)
        twice = reverse_complement_view(
            once.input_ids, mask, modality, once.strand, once.aux_tracks, flip_special_strand=True
        )
        assert torch.equal(twice.input_ids, batch_ids)
        assert torch.equal(twice.strand, strand)
        assert torch.equal(twice.aux_tracks, aux)
        for row in range(batch_ids.shape[0]):
            valid = int(mask[row].sum())
            partner = once.edge_partner[row, :valid]
            has = partner >= 0
            # The edge map is an involution on the RC strand as well.
            back = twice.edge_partner[row][partner[has]]
            assert torch.equal(back, torch.nonzero(has).flatten())
    # [CLS] x1 ... xn [SEP]: edge t <-> V - t; edge 0 has no partner.
    valid = int(mask[0].sum())
    view = reverse_complement_view(ids, mask, modality, strand)
    assert view.edge_partner[0, 0] == -1
    assert torch.equal(view.edge_partner[0, 1:valid], valid - torch.arange(1, valid))
    # The default view keeps the specials' strand (as the RC-consistency batch did).
    assert view.strand[0, 0] == Strand.FORWARD and view.strand[0, 1] == Strand.REVERSE


def test_local_entropy_is_bitwise_symmetric_under_reverse_complement():
    from helix.model.motif_conv import local_base_entropy

    ids, mask, modality, strand = _wrapped_batch(seed=3)
    model = _model()
    view = reverse_complement_view(ids, mask, modality, strand)
    ent = local_base_entropy(model.one_hot_acgt(ids))
    ent_rc = local_base_entropy(model.one_hot_acgt(view.input_ids))
    for row in range(ids.shape[0]):
        valid = int(mask[row].sum())
        t = torch.arange(valid)
        mirrored = ent_rc[row, view.index[row, t].where(view.region[row, :valid], valid - 1 - t)]
        both_nan = torch.isnan(ent[row, :valid]) & torch.isnan(mirrored)
        assert torch.all(both_nan | (ent[row, :valid] == mirrored))


SYMMETRY_SETTINGS = {
    "threshold": ({}, None),
    "region_aware": ({"use_rar": True}, None),
    "collapse_guard": ({"use_rar": True, "boundary_threshold": 0.95, "max_compression": 3.0}, None),
    "knob_threshold": ({"use_rar": True}, {"threshold": 0.3}),
    "knob_ratio": ({"use_rar": True}, {"ratio": 5.0}),
}


@pytest.mark.parametrize("setting", list(SYMMETRY_SETTINGS))
def test_rc_symmetric_router_mirrors_the_segmentation_exactly(setting):
    from helix.eval.compression import compression_knob

    tokenizer, knob = SYMMETRY_SETTINGS[setting]
    model = _model(rc_symmetric_router=True, **tokenizer)
    ids, mask, modality, strand = _wrapped_batch()
    with compression_knob(model, **(knob or {})):
        out_x, out_rc, view = _forward_both(model, ids, mask, modality, strand)
    _assert_mirrored(out_x, out_rc, view, mask)
    if setting == "collapse_guard":
        assert int(out_x.forced_boundary_count.sum()) > 0
        assert torch.all(mask.sum(1).float() / out_x.n_segments.float() <= 3.0 + 1e-6)
    if tokenizer.get("use_rar"):
        assert float(out_x.rar_adjusted_fraction.sum()) > 0


def test_segmentation_is_not_mirrored_without_the_flag():
    model = _model(rc_symmetric_router=False, use_rar=True)
    ids, mask, modality, strand = _wrapped_batch()
    out_x, out_rc, view = _forward_both(model, ids, mask, modality, strand)
    with pytest.raises(AssertionError):
        _assert_mirrored(out_x, out_rc, view, mask)


def test_rc_symmetric_router_matches_the_dataset_reverse_complement(tiny_config):
    from helix.data.augment import reverse_complement
    from helix.data.collate import Collator
    from helix.data.dataset import HelixDataset
    from helix.data.encoding import decode_ids, encode_sequence
    from helix.data.schema import SequenceRecord

    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list("ACGT"), n)) for n in (60, 47, 33)]
    fwd = [SequenceRecord(s, modality="DNA", strand="+", record_id=f"f{i}") for i, s in enumerate(seqs)]
    rev = [
        SequenceRecord(decode_ids(reverse_complement(encode_sequence(s))), modality="DNA",
                       strand="-", record_id=f"r{i}")
        for i, s in enumerate(seqs)
    ]
    collate = Collator(tiny_config.data.pad_to_multiple)

    def batch(records):
        ds = HelixDataset(records, tiny_config.data, training=False, apply_masking=False)
        return collate([ds[i] for i in range(len(ds))])

    bx, br = batch(fwd), batch(rev)
    model = _model(rc_symmetric_router=True, use_rar=True)
    with torch.no_grad():
        out_x = model(bx["input_ids"], bx["attention_mask"], bx["modality"], bx["strand"]).tokenizer
        out_r = model(br["input_ids"], br["attention_mask"], br["modality"], br["strand"]).tokenizer
    view = reverse_complement_view(
        bx["input_ids"], bx["attention_mask"], bx["modality"], bx["strand"], flip_special_strand=True
    )
    assert torch.equal(view.input_ids, br["input_ids"]) and torch.equal(view.strand, br["strand"])
    _assert_mirrored(out_x, out_r, view, bx["attention_mask"])


def test_symmetric_guard_adds_tied_mirror_pairs_together():
    cfg = TokenizerConfig(boundary_threshold=0.99, max_compression=4.0)
    tok = DynamicChunkTokenizer(cfg, hidden_size=8)
    ids = torch.full((2, 30), PAD_ID)
    ids[0, 0], ids[0, 1:29], ids[0, 29] = CLS_ID, 4, SEP_ID
    ids[1, 0], ids[1, 1:20], ids[1, 20] = CLS_ID, 4, SEP_ID
    mask = ids.ne(PAD_ID)
    h = torch.ones(2, 30, 8)  # constant features: every router probability ties at the floor
    partner = reverse_complement_view(ids, mask).edge_partner
    _, b_hard, _, _, forced = tok.route(h, mask, mirror=RouterMirror(h.clone(), partner))
    _, plain, _, _, _ = tok.route(h, mask)
    for row, expected_extra in ((0, 0), (1, 1)):
        valid = int(mask[row].sum())
        needed = math.ceil(valid / 4.0)
        has = partner[row, :valid] >= 0
        assert torch.equal(b_hard[row, :valid][has], b_hard[row][partner[row, :valid][has]])
        assert int(b_hard[row].sum()) == needed + expected_extra  # one tied pair straddles
        assert int(forced[row]) == needed + expected_extra - 1
        # Without the mirror the guard keeps the earliest positions: not symmetric.
        assert int(plain[row].sum()) == needed
        assert torch.equal(torch.nonzero(plain[row]).flatten(), torch.arange(needed))


def test_rc_symmetric_router_adds_no_parameters_and_trains_both_passes():
    plain = _model()
    symmetric = _model(rc_symmetric_router=True)
    assert plain.num_parameters() == symmetric.num_parameters()
    ids, mask, modality, strand = _wrapped_batch()
    symmetric.train()
    out = symmetric(ids, mask, modality, strand)
    (out.hidden.pow(2).mean() + out.tokenizer.boundary_prob.sum()).backward()
    assert symmetric.tokenizer.w_q.weight.grad.abs().sum() > 0
    assert symmetric.motif_to_local.weight.grad.abs().sum() > 0
    # p_sym averages both strands, so the router gradient differs from the plain one.
    plain.train()
    out_plain = plain(ids, mask, modality, strand)
    (out_plain.hidden.pow(2).mean() + out_plain.tokenizer.boundary_prob.sum()).backward()
    assert not torch.allclose(plain.tokenizer.w_q.weight.grad, symmetric.tokenizer.w_q.weight.grad)


# ========================================================= compression knob =====
def test_threshold_knob_changes_tokens_without_touching_weights():
    from helix.eval.compression import compression_knob

    model = _model()
    ids, mask, modality, strand = _wrapped_batch()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        base = model(ids, mask, modality, strand).tokenizer.n_segments
        with compression_knob(model, threshold=0.2):
            low = model(ids, mask, modality, strand).tokenizer
        with compression_knob(model, threshold=0.8):
            high = model(ids, mask, modality, strand).tokenizer.n_segments
        again = model(ids, mask, modality, strand).tokenizer.n_segments
    assert torch.all(low.n_segments >= base) and torch.all(high <= base)
    assert int(low.n_segments.sum()) > int(high.sum())
    assert torch.allclose(low.effective_threshold, torch.full((4,), 0.2))
    assert torch.equal(again, base)  # the override was restored
    assert model.tokenizer.threshold_override is None
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    with pytest.raises(ValueError), compression_knob(model, threshold=0.5, ratio=4.0):
        pass


def test_ratio_knob_hits_the_target_and_keeps_the_guard():
    torch.manual_seed(0)
    h = torch.randn(3, 50, 16)
    mask = torch.ones(3, 50, dtype=torch.bool)
    mask[1, 37:] = False
    tok = DynamicChunkTokenizer(TokenizerConfig(max_compression=12.0), hidden_size=16)
    tok.target_ratio_override = 4.0
    out = tok(h, mask)
    valid = mask.sum(dim=1).float()
    assert torch.equal(out.n_segments, (valid / 4.0).round().long())
    assert int(out.forced_boundary_count.sum()) == 0
    # A ratio beyond the ceiling is capped by the collapse guard, which reports it.
    tok.config.max_compression = 3.0
    tok.target_ratio_override = 10.0
    capped = tok(h, mask)
    assert torch.equal(capped.n_segments, torch.ceil(valid / 3.0).long())
    assert torch.all(capped.forced_boundary_count > 0)


def test_ratio_knob_keeps_the_region_aware_offsets():
    tok = DynamicChunkTokenizer(TokenizerConfig(use_rar=True), hidden_size=16)
    torch.manual_seed(1)
    h = torch.randn(1, 40, 16)
    mask = torch.ones(1, 40, dtype=torch.bool)
    entropy = torch.full((1, 40), 1.5)
    entropy[0, :15] = 0.2  # low complexity: +delta
    entropy[0, 25:] = 1.95  # high complexity: -delta
    tok.target_ratio_override = 5.0
    routed = tok.route_full(h, mask, entropy)
    offset = tok._rar_offset(entropy, routed.p)
    margin = routed.p - offset
    tau = routed.effective_threshold[0]
    expected = margin[0] >= tau
    expected[0] = True
    assert torch.equal(routed.b_hard[0].bool(), expected)
    assert int(routed.b_hard.sum()) == round(40 / 5.0)
    assert float(routed.rar_adjusted_fraction[0]) == pytest.approx(30 / 40)


def test_knob_settings_name_their_conditions():
    from helix.eval.compression import knob_settings

    names = [s["condition"] for s in knob_settings([0.3, 0.5], [2, 6.0, 12])]
    assert names == ["knob_t0.3", "knob_t0.5", "knob_r2", "knob_r6", "knob_r12"]
    with pytest.raises(ValueError):
        knob_settings([1.5], None)
    with pytest.raises(ValueError):
        knob_settings([0.5, 0.5], None)


def test_compression_sweep_cli_writes_one_canonical_result_per_setting(tmp_path):
    from helix.cli import main
    from helix.eval.results import load_canonical_results

    cfg = load_config("tiny")
    cfg.model.tokenizer.use_rar = True
    cfg.model.tokenizer.max_compression = 4.0
    _save_run(tmp_path, cfg, "knob")
    data = _labelled_jsonl(tmp_path / "task.jsonl")
    main([
        "--base-dir", str(tmp_path), "compression-sweep", "--config", "tiny",
        "--run-name", "knob", "--data", str(data), "--thresholds", "0.4", "0.6",
        "--ratios", "2", "8", "--seeds", "0",
    ])
    paths = sorted((tmp_path / "results" / "runs" / "knob" / "canonical").glob("*.json"))
    results = load_canonical_results(paths)
    by_condition = {r["condition"]: r for r in results}
    assert set(by_condition) == {"knob_t0.4", "knob_t0.6", "knob_r2", "knob_r8"}
    for result in results:
        assert result["workflow"] == "compression_sweep" and result["task"] == "task"
        compression = result["metrics"]["compression"]
        for key in ("backbone_tokens_mean", "compression_ratio", "wall_ms_per_batch"):
            assert compression[key] > 0
        assert {"guard_fired", "rar_fired", "guard_fired_fraction"} <= set(compression)
        assert "mcc" in result["metrics"] and "efficiency" in result["metrics"]
    tokens = {c: r["metrics"]["compression"]["backbone_tokens_mean"] for c, r in by_condition.items()}
    assert tokens["knob_t0.4"] >= tokens["knob_t0.6"]
    assert tokens["knob_r2"] > tokens["knob_r8"]
    # r = 8 exceeds max_compression = 4: the collapse guard fires and caps the ratio.
    assert by_condition["knob_r8"]["metrics"]["compression"]["guard_fired"] is True
    assert by_condition["knob_r8"]["metrics"]["compression"]["compression_ratio"] <= 4.0 + 1e-6


# ===================================================== knowledge-primed PWM bank =====
def test_read_meme_parses_dna_and_rna_files():
    from helix.interpret.pwm import read_meme

    dna = read_meme(DNA_MEME)
    rna = read_meme(RNA_MEME)
    assert [p.meta["id"] for p in dna] == ["MA0001.1", "MA0002.1", "MA0003.1", "MA0004.1"]
    assert [p.probs.shape[0] for p in dna] == [9, 5, 4, 6]
    assert dna[0].meta["alt"] == "TFA" and dna[0].meta["url"].endswith("MA0001.1")
    assert {p.meta["alphabet"] for p in rna} == {"ACGU"}
    assert rna[0].meta["url"].endswith("RNCMPT00001")  # URL after a blank line
    assert all(np.allclose(p.probs.sum(axis=1), 1.0) for p in dna + rna)


def test_fit_to_width_trims_the_max_ic_window_and_centres_padding():
    from helix.model.motif_init import apply_pseudocount, fit_to_width, row_information_content

    long = apply_pseudocount(
        np.array([[0.25] * 4] + [[0.97, 0.01, 0.01, 0.01]] * 3 + [[0.25] * 4]), 0.01
    )
    trimmed, offset = fit_to_width(long, 3)
    assert offset == 1 and np.allclose(trimmed, long[1:4])
    short = apply_pseudocount(np.array([[0.97, 0.01, 0.01, 0.01]] * 2), 0.01)
    padded, offset = fit_to_width(short, 7)
    assert offset == -2 and padded.shape == (7, 4)
    assert np.allclose(padded[:2], 0.25) and np.allclose(padded[4:], 0.25)
    assert np.allclose(padded[2:4], short)
    assert np.allclose(row_information_content(padded[:2]), 0.0)


def _db_config(**overrides) -> MotifModuleConfig:
    values = {
        "n_filters": 16,
        "filter_width": 7,
        "init": "database",
        "init_motif_files": [f"dna:{DNA_MEME.as_posix()}", str(RNA_MEME)],
        "init_fraction": 0.25,
        "init_max_per_cluster": 1,
    }
    values.update(overrides)
    return MotifModuleConfig(**values)


def test_database_selection_is_deterministic_with_cap_quota_and_top_up():
    from helix.model.motif_init import initialize_pwm_bank
    from helix.model.motif_module import MotifModule

    def origins(config):
        module = MotifModule(config, hidden_size=16, presence_dim=16)
        return [(s.get("motif_id"), s.get("modality")) for s in initialize_pwm_bank(module, config)]

    capped = origins(_db_config())
    # 4 primed = 3 DNA + 1 RNA; IC order TFA(long) > TFC > TFA(short, capped) > TFB.
    assert capped[:4] == [("MA0001.1", "DNA"), ("MA0004.1", "DNA"), ("MA0003.1", "DNA"),
                          ("RNCMPT00001", "RNA")]
    assert capped[4:] == [(None, None)] * 12
    assert origins(_db_config()) == capped  # deterministic
    two = origins(_db_config(init_max_per_cluster=2))
    assert [m for m, _ in two[:3]] == ["MA0001.1", "MA0004.1", "MA0002.1"]
    # TF families from a cluster file: TFB and TFC share FAM1, so DNA runs short and
    # the RNA side tops the primed count up.
    families = origins(
        _db_config(init_cluster_files=[str(FIXTURES / "mini_clusters.tsv")])
    )
    assert [m for m, _ in families[:4]] == ["MA0001.1", "MA0004.1", "RNCMPT00001", "RNCMPT00002"]


def test_database_init_sets_logits_to_the_log_ppm_and_can_freeze():
    from helix.model.motif_init import apply_pseudocount, fit_to_width
    from helix.train.optim import split_weight_decay

    cfg = load_config("tiny")
    cfg.model.motif_module = _db_config(init_trainable=False)
    model = build_model(cfg)
    module = model.motif_module
    first = module.filter_sources[0]
    assert first["motif_id"] == "MA0001.1" and first["offset"] == 1 and first["file"] == "mini_dna.meme"
    from helix.interpret.pwm import read_meme

    expected, _ = fit_to_width(apply_pseudocount(read_meme(DNA_MEME)[0].probs, 0.01), 7)
    assert torch.allclose(module.pwm_probabilities()[0].double(), torch.from_numpy(expected), atol=1e-6)
    assert not module.filter_logits.requires_grad
    decay, no_decay = split_weight_decay(model)
    assert "motif_module.filter_logits" not in {n for n, _ in decay + no_decay}
    # Evaluation builds skip the files; the checkpoint supplies the weights.
    assert build_model(cfg, initialize_motifs=False).motif_module.filter_sources is None


def test_motif_init_config_is_validated():
    with pytest.raises(ValueError, match="random' or 'database"):
        MotifModuleConfig(init="jaspar")
    with pytest.raises(ValueError, match="init_motif_files"):
        MotifModuleConfig(init="database")
    with pytest.raises(ValueError):
        MotifModuleConfig(init_fraction=1.5)


def test_database_origins_reach_the_checkpoint_and_the_motif_export(tmp_path):
    import yaml

    from helix.cli import main

    profile = tmp_path / "tiny_db.yaml"
    profile.write_text(yaml.safe_dump({
        "extends": "tiny",
        "model": {"motif_module": {
            "init": "database",
            "init_motif_files": [f"dna:{DNA_MEME.as_posix()}", RNA_MEME.as_posix()],
            "init_fraction": 0.25,
            "init_max_per_cluster": 1,
        }},
    }), encoding="utf-8")
    data = _labelled_jsonl(tmp_path / "corpus.jsonl", n=24)
    base = ["--base-dir", str(tmp_path)]
    main([*base, "train", "--config", str(profile), "--run-name", "db", "--data", str(data),
          "--steps", "2"])
    payload = CheckpointManager(tmp_path / "checkpoints" / "db").load_payload("latest")
    origins = payload["extra"]["motif_init"]
    assert [o.get("motif_id") for o in origins[:4]] == ["MA0001.1", "MA0004.1", "MA0003.1", "RNCMPT00001"]
    out = tmp_path / "motifs"
    main([*base, "motif-export", "--config", str(profile), "--run-name", "db", "--data", str(data),
          "--tag", "latest", "--out", str(out), "--max-examples", "8"])
    meme = (out / "filters.meme").read_text(encoding="utf-8")
    assert "MOTIF filter_0__MA0001.1 TFA" in meme
    assert "MOTIF filter_3__RNCMPT00001 RBPA" in meme
    assert "MOTIF filter_4 " in meme  # random filters keep their plain name
    metrics = json.loads((out / "motif_metrics.json").read_text(encoding="utf-8"))
    assert metrics["filters"][1]["init_source"]["motif_id"] == "MA0004.1"
    assert metrics["filters"][5]["init_source"] == {"filter": 5, "source": "random"}


def test_column_shuffled_pwm_preserves_ic_and_composition_and_builds_ablations():
    from helix.eval.ablations import ABLATIONS, make_ablation_config
    from helix.model.motif_init import initialize_pwm_bank, row_information_content
    from helix.model.motif_module import MotifModule

    m_true = MotifModule(_db_config(), hidden_size=16, presence_dim=16)
    s_true = initialize_pwm_bank(m_true, _db_config())
    p_true = m_true.pwm_probabilities().detach().double().numpy()

    m_shuf = MotifModule(_db_config(init_shuffle_columns=True, init_shuffle_seed=17), hidden_size=16, presence_dim=16)
    s_shuf = initialize_pwm_bank(m_shuf, _db_config(init_shuffle_columns=True, init_shuffle_seed=17))
    p_shuf = m_shuf.pwm_probabilities().detach().double().numpy()

    # Deterministic on primed filters when repeated with the same shuffle seed.
    m_shuf2 = MotifModule(_db_config(init_shuffle_columns=True, init_shuffle_seed=17), hidden_size=16, presence_dim=16)
    initialize_pwm_bank(m_shuf2, _db_config(init_shuffle_columns=True, init_shuffle_seed=17))
    assert np.allclose(p_shuf[:4], m_shuf2.pwm_probabilities().detach().double().numpy()[:4], atol=1e-7)

    # First 4 filters are primed; each preserves total IC, per-base composition, and active motif width.
    changed_any = False
    for idx in range(4):
        assert s_shuf[idx]["source"] == "database_column_shuffled"
        assert s_shuf[idx]["motif_id"] == s_true[idx]["motif_id"]
        ic_true = row_information_content(p_true[idx])
        ic_shuf = row_information_content(p_shuf[idx])
        assert float(ic_true.sum()) == pytest.approx(float(ic_shuf.sum()), abs=1e-5)
        assert np.allclose(p_true[idx].mean(axis=0), p_shuf[idx].mean(axis=0), atol=1e-6)
        assert int((ic_true > 1e-6).sum()) == int((ic_shuf > 1e-6).sum())
        if not np.allclose(p_true[idx], p_shuf[idx], atol=1e-4):
            changed_any = True
    assert changed_any

    # Both Phase 1 and Phase 2 shuffled-PWM ablation conditions build cleanly.
    for cond in ("pwm_col_shuffled", "v2c_hybrid_jepa_cr4_pwm_shuffled"):
        assert cond in ABLATIONS
        acfg = make_ablation_config(load_config("t4_ablation"), cond)
        assert acfg.model.motif_module.init == "database"
        assert acfg.model.motif_module.init_trainable is True
        assert acfg.model.motif_module.init_shuffle_columns is True
    p2 = make_ablation_config(load_config("t4_ablation"), "v2c_hybrid_jepa_cr4_pwm_shuffled")
    assert p2.model.heads.latent_predictor is True and p2.loss.lambda_jepa == pytest.approx(0.1)
    assert p2.model.tokenizer.target_compression == pytest.approx(4.0)


# ======================================================= boundary alignment =====
def test_transcript_feature_edges_follow_the_strand():
    from helix.eval.boundary_align import Transcript, transcript_feature_edges

    exons = [(100, 200), (300, 400), (500, 600)]
    plus = transcript_feature_edges([Transcript("t1", "c", "+", exons)])
    minus = transcript_feature_edges([Transcript("t2", "c", "-", exons)])
    assert plus["splice_donor"].tolist() == [200, 400]
    assert plus["splice_acceptor"].tolist() == [300, 500]
    assert plus["exon_start"].tolist() == [100, 300, 500] and plus["tss"].tolist() == [100]
    assert minus["splice_donor"].tolist() == [300, 500]
    assert minus["splice_acceptor"].tolist() == [200, 400]
    assert minus["exon_end"].tolist() == [100, 300, 500] and minus["tss"].tolist() == [600]


def _write_genome(directory: Path, seed: int = 0) -> tuple[Path, Path, str]:
    rng = np.random.default_rng(seed)
    chrom = "".join(rng.choice(list("ACGT"), 6000))
    other = "".join(rng.choice(list("acgt"), 2500))  # soft-masked, unannotated
    fasta = directory / "genome.fa.gz"
    with gzip.open(fasta, "wt", encoding="utf-8") as handle:
        handle.write(">chrS synthetic\n")
        for i in range(0, len(chrom), 60):
            handle.write(chrom[i : i + 60] + "\n")
        handle.write(">chrU unannotated\n" + other + "\n")
    rows = []
    for tx, (strand, exons) in enumerate([
        ("+", [(301, 500), (801, 950), (1301, 1600)]),
        ("-", [(2001, 2200), (2601, 2800)]),
        ("+", [(3501, 3700), (4001, 4300), (4801, 5000)]),
    ]):
        for start, end in exons:
            rows.append(
                f'chrS\ttest\texon\t{start}\t{end}\t.\t{strand}\t.\t'
                f'gene_id "g{tx}"; transcript_id "t{tx}"; transcript_biotype "protein_coding";'
            )
    gtf = directory / "genes.gtf.gz"
    with gzip.open(gtf, "wt", encoding="utf-8") as handle:
        handle.write("#!genome-build test\n" + "\n".join(rows) + "\n")
    return fasta, gtf, chrom


def test_fasta_gtf_readers_and_window_sampling(tmp_path):
    from helix.eval import boundary_align as ba

    fasta, gtf, chrom = _write_genome(tmp_path)
    seqs = ba.read_fasta(fasta)
    assert seqs["chrS"] == chrom and seqs["chrU"].isupper()
    transcripts = ba.read_gtf_transcripts(gtf)
    assert set(transcripts) == {"chrS"} and len(transcripts["chrS"]) == 3
    assert transcripts["chrS"][0].exons[0] == (300, 500)
    windows = ba.sample_genomic_windows(seqs, transcripts, n_windows=10, length=120, seed=3)
    assert len({w.start for w in windows}) == 10
    assert all(w.chrom == "chrS" and w.sequence == chrom[w.start : w.start + 120] for w in windows)
    again = ba.sample_genomic_windows(seqs, transcripts, n_windows=10, length=120, seed=3)
    assert [w.start for w in again] == [w.start for w in windows]
    edges = {"chrS": ba.transcript_feature_edges(transcripts["chrS"])}
    ba.attach_genomic_features(windows, edges, margin=5)
    for w in windows:
        absolute = w.features["splice_donor"] + w.start
        assert set(absolute) <= set(edges["chrS"]["splice_donor"].tolist())


def _planted_windows(rng, n_windows=40, length=300, n_features=4):
    from helix.eval.boundary_align import Window

    windows = []
    for i in range(n_windows):
        sequence = "".join(rng.choice(list("ACGT"), length))
        features = np.sort(rng.choice(np.arange(15, length - 15), n_features, replace=False))
        windows.append(Window(f"w{i}", sequence, features={"feat": features}))
    return windows


def test_enrichment_detects_planted_boundaries_and_not_random_ones():
    from helix.eval.boundary_align import enrichment_statistics

    rng = np.random.default_rng(0)
    windows = _planted_windows(rng)
    planted = [w.features["feat"].copy() for w in windows]
    result = enrichment_statistics(windows, planted, ["feat"], window=3, n_shuffle=99, seed=0)
    feat = result["features"]["feat"]
    assert feat["observed_fraction"] == 1.0 and feat["n_feature_edges"] == 160
    for null in ("null_shift", "null_composition"):
        assert feat[null]["p_empirical"] == pytest.approx(1 / 100)
        assert feat[null]["z"] > 10 and feat[null]["fold_enrichment"] > 5
        assert feat[null]["mean"] == pytest.approx(feat["coverage"], abs=0.05)
    # Within-window composition pools redraw near the original (local G+C is smooth).
    local = enrichment_statistics(windows, planted, ["feat"], window=3, n_shuffle=99, seed=0,
                                  composition_pool="window")["features"]["feat"]
    assert local["null_composition"]["mean"] > feat["null_composition"]["mean"]
    rand = [np.unique(rng.integers(1, 299, 8)) for _ in windows]
    control = enrichment_statistics(windows, rand, ["feat"], window=3, n_shuffle=99, seed=0)
    assert control["features"]["feat"]["null_shift"]["p_empirical"] > 0.01
    assert abs(control["features"]["feat"]["null_shift"]["z"]) < 3.5


def test_composition_null_absorbs_gc_confounding():
    from helix.eval.boundary_align import Window, enrichment_statistics

    rng = np.random.default_rng(2)
    windows, bounds = [], []
    for i in range(50):
        seq = list(rng.choice(list("AT"), 600))
        centres = rng.choice(np.arange(60, 540, 120), 3, replace=False)
        planted = []
        for c in centres:
            seq[c - 20 : c + 20] = rng.choice(list("GC"), 40)
            planted.extend(rng.choice(np.arange(c - 18, c + 18), 4, replace=False))
        windows.append(Window(f"g{i}", "".join(seq), features={"feat": np.sort(centres)}))
        bounds.append(np.unique(planted))
    result = enrichment_statistics(windows, bounds, ["feat"], window=10, n_shuffle=99,
                                   gc_half_window=10)["features"]["feat"]
    assert result["null_shift"]["p_empirical"] < 0.05 and result["null_shift"]["fold_enrichment"] > 2
    assert result["null_composition"]["p_empirical"] > 0.05
    assert result["null_composition"]["fold_enrichment"] == pytest.approx(1.0, abs=0.15)


def test_structure_features_from_labels_and_dot_bracket():
    from helix.data.schema import SequenceRecord
    from helix.eval.boundary_align import paired_mask, structure_feature_edges, structure_windows

    labels = [0, 0, 1, 1, 1, 0, 0, 2, 2, 2, 0]
    for structure in (labels, "..(((..)))."):
        edges = structure_feature_edges(paired_mask(structure))
        assert edges["stem_loop"].tolist() == [2, 5, 7, 10]
        assert edges["stem_start"].tolist() == [2, 7]
        assert edges["stem_end"].tolist() == [5, 10]
    records = [
        SequenceRecord("GGGAAACCCAA", modality="RNA", structure=labels, record_id="a"),
        SequenceRecord("GGGAAACCCAA", modality="RNA", record_id="b",
                       meta={"dot_bracket": "(((...)))..."}),
        SequenceRecord("GGGAAACCCAA", modality="RNA", record_id="unlabelled"),
    ]
    windows = structure_windows(records, length=9)
    assert [w.window_id for w in windows] == ["a", "b"]
    assert windows[0].features["stem_loop"].tolist() == [2, 5, 7]  # truncated to 9 bases


def test_motif_threshold_is_exact_and_the_scan_finds_both_strands():
    from helix.eval.boundary_align import ScanMotif, prepare_scan_motifs, scan_motif_edges, score_threshold

    motifs = prepare_scan_motifs(DNA_MEME, pvalue=1e-3, max_motifs=10)
    tfb = next(m for m in motifs if m.motif_id == "MA0003.1")  # width 4: enumerate all 4-mers
    totals = sorted(
        sum(int(tfb.scores[j, b]) for j, b in enumerate(kmer))
        for kmer in itertools.product(range(4), repeat=4)
    )
    for pvalue in (1 / 256, 5 / 256, 0.1):
        threshold = score_threshold(tfb.scores, pvalue)
        tail = sum(t >= threshold for t in totals) / 256
        below = sum(t >= threshold - 1 for t in totals) / 256
        assert tail <= pvalue + 1e-12 and below > pvalue
    tfc = next(m for m in motifs if m.motif_id == "MA0004.1")  # consensus CCGGAT
    rng = np.random.default_rng(5)
    seq = list(rng.choice(list("AT"), 200))
    seq[50:56] = list("CCGGAT")
    seq[120:126] = list("ATCCGG")  # reverse complement
    edges = scan_motif_edges("".join(seq), [tfc])
    assert {50, 56, 120, 126} <= set(edges.tolist())
    forward_only = scan_motif_edges("".join(seq), [tfc], both_strands=False)
    assert {50, 56} <= set(forward_only.tolist()) and 120 not in set(forward_only.tolist())
    assert isinstance(tfc, ScanMotif)


def test_model_boundary_edges_map_tokens_to_interior_edges():
    from helix.eval.boundary_align import Window, model_boundary_edges

    cfg = load_config("tiny")
    cfg.model.tokenizer.mode = "single_base"
    model = HelixModel(cfg.model)
    windows = [Window("a", "ACGT" * 10), Window("b", "GATTACA" * 5, chrom="c")]
    edges = model_boundary_edges(model, windows, cfg.data, torch.device("cpu"), batch_size=2)
    assert edges[0].tolist() == list(range(1, 40))
    assert edges[1].tolist() == list(range(1, 35))


def test_boundary_align_cli_genome_motif_and_rna_modes(tmp_path):
    from helix.cli import main
    from helix.data.schema import SequenceRecord, write_jsonl
    from helix.eval.results import load_canonical_results

    cfg = load_config("tiny")
    _save_run(tmp_path, cfg, "align")
    fasta, gtf, _ = _write_genome(tmp_path)
    base = ["--base-dir", str(tmp_path), "boundary-align", "--config", "tiny", "--run-name", "align"]
    main([*base, "--fasta", str(fasta), "--annotation", str(gtf), "--n-windows", "12",
          "--n-shuffle", "19", "--window", "5", "--jaspar", str(DNA_MEME), "--fimo-thresh", "1e-3"])
    rng = np.random.default_rng(0)
    records = []
    for i in range(12):
        stem = "".join(rng.choice(list("ACGU"), 12))
        loop = "".join(rng.choice(list("ACGU"), 8))
        records.append(SequenceRecord(
            stem + loop + stem[::-1] + "AAAA", modality="RNA", record_id=f"s{i}",
            structure=[1] * 12 + [0] * 8 + [2] * 12 + [0] * 4,
            meta={"source_split": "test" if i % 3 else "train"},
        ))
    rna = tmp_path / "beacon__secondary_structure.jsonl"
    write_jsonl(records, str(rna))
    main([*base, "--data", str(rna), "--n-shuffle", "19", "--window", "3"])
    results = load_canonical_results(
        sorted((tmp_path / "results" / "runs" / "align" / "canonical").glob("*.json"))
    )
    by_task = {r["task"]: r for r in results}
    genome = by_task["genome_genome"]
    assert genome["workflow"] == "boundary_alignment" and genome["split"] == "annotated_genome"
    assert set(genome["metrics"]["features"]) == {
        "splice_donor", "splice_acceptor", "exon_start", "exon_end", "tss", "tfbs_edge"
    }
    assert genome["metrics"]["n_windows"] == 12
    assert set(genome["provenance"]["data_hashes"]) == {"fasta", "annotation", "motifs"}
    structure = by_task["beacon__secondary_structure"]
    assert structure["metrics"]["mode"] == "rna_structure" and structure["metrics"]["n_windows"] == 8
    assert set(structure["metrics"]["features"]) == {"stem_loop", "stem_start", "stem_end"}
    for result in (genome, structure):
        for stats in result["metrics"]["features"].values():
            assert 0.0 <= stats["observed_fraction"] <= 1.0
            assert 0.0 < stats["null_shift"]["p_empirical"] <= 1.0
    with pytest.raises(ValueError, match="not available"):
        main([*base, "--data", str(rna), "--features", "tfbs_edge"])


# ============================================================ ablation registry =====
def test_novelty_conditions_and_matrix_groups(tmp_path):
    from helix.cli import main
    from helix.eval.ablations import ABLATIONS, EXPERIMENT_MATRIX, make_ablation_config

    for name in ("rc_sym_router", "pwm_db_init", "pwm_db_frozen", "no_motif_routing",
                 "no_rc_sym_router", "pwm_random_init",
                 "no_motif_conditioning", "no_motif_context", "no_motif_cross_attn"):
        assert name in ABLATIONS
    assert EXPERIMENT_MATRIX["novelty"] == [
        "full", "no_rc_sym_router", "pwm_random_init", "pwm_db_frozen", "no_motif_routing"
    ]
    assert {"no_motif_conditioning", "no_motif_context", "no_motif_cross_attn",
            "no_motif_routing"} <= set(EXPERIMENT_MATRIX["motif_conditioning"])
    base = load_config("t4_ablation")
    # The T4 and G4 profiles carry both novelties in `full`; the controls remove them.
    assert base.model.tokenizer.rc_symmetric_router
    assert base.model.motif_module.init == "database" and base.model.motif_module.init_trainable
    assert not make_ablation_config(base, "no_rc_sym_router").model.tokenizer.rc_symmetric_router
    assert make_ablation_config(base, "pwm_random_init").model.motif_module.init == "random"
    frozen = make_ablation_config(base, "pwm_db_frozen").model.motif_module
    assert frozen.init == "database" and frozen.init_trainable is False
    final = load_config("g4_final")
    assert final.model.tokenizer.rc_symmetric_router and final.model.motif_module.init == "database"
    out = tmp_path / "ablations"
    main(["--base-dir", str(tmp_path), "ablation-configs", "--config", "t4_ablation",
          "--out", str(out), "--seeds", "0", "--conditions", "no_rc_sym_router",
          "pwm_random_init", "pwm_db_frozen", "no_motif_routing"])
    config = load_config(out / "pwm_random_init" / "seed0.yaml")
    assert config.profile == "t4_ablation" and config.model.motif_module.init == "random"
    assert not load_config(
        out / "no_rc_sym_router" / "seed0.yaml"
    ).model.tokenizer.rc_symmetric_router
    manifest = json.loads((out / "sweep_manifest.json").read_text(encoding="utf-8"))
    assert "novelty" in manifest["experiment_matrix"]


def _default_database_paths() -> list[Path]:
    from helix.eval.ablations import PWM_DATABASE_FILES
    from helix.model.motif_init import _PACKAGE_ROOT, _split_entry

    return [_PACKAGE_ROOT / _split_entry(entry)[1] for entry in PWM_DATABASE_FILES]


@pytest.mark.skipif(
    not all(path.exists() for path in _default_database_paths()),
    reason="local JASPAR / Ray2013 motif files are not present (data/raw/motifs)",
)
def test_default_motif_databases_prime_a_t4_bank():
    from helix.eval.ablations import make_ablation_config

    cfg = make_ablation_config(load_config("t4_ablation"), "pwm_db_init")
    sources = build_model(cfg).motif_module.filter_sources
    modalities = [s["modality"] for s in sources]
    assert modalities == ["DNA"] * 96 + ["RNA"] * 32  # 75:25 of 128 filters
    assert {s["file"] for s in sources[:96]} == {"JASPAR2024_CORE_non-redundant_pfms_meme.txt"}
