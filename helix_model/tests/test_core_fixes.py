"""Regression tests for the core correctness fixes and the GPU-speed rewrites.

Science-affecting fixes: curriculum cropping (F3), weak motif targets (F4), strand
markers under reverse complement (F1), region-aware entropy (F2), weight-decay groups
(F8), the H-Net ratio loss (F7) and un-augmented downstream features (F13).
Speed rewrites: the chunked selective scan and its fused route, the parallel
up-sampling scan, the batched collapse guard, the worker-backed stream, the
single-sync NaN guard and dtype resolution.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from helix.config.schema import BackboneConfig, TokenizerConfig
from helix.data.schema import SequenceRecord
from helix.vocab import CLS_ID, PAD_ID, SEP_ID, Modality, Strand


def _records(n: int, length: int, *, strand: str | None = None, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [
        SequenceRecord(
            sequence="".join(rng.choice(list("ACGT"), size=length)),
            modality="DNA",
            strand=strand,
            species=f"sp{index % 2}",
            record_id=f"r{index}",
            meta={"source_split": "train"},
        )
        for index in range(n)
    ]


def _dataset(tiny_config, records, **kwargs):
    from helix.data.dataset import HelixDataset

    return HelixDataset(records, tiny_config.data, seed=0, **kwargs)


# ---- F3: curriculum crop -------------------------------------------------------------
def test_dataset_crops_to_stage_length_with_seeded_random_start(tiny_config):
    tiny_config.data.max_length = 256
    ds = _dataset(tiny_config, _records(4, 300))
    starts = set()
    for epoch in range(6):
        for idx in range(4):
            item = ds[(idx, epoch, 64)]
            assert item["input_ids"].shape[0] == 64
            assert item["input_ids"][0] == CLS_ID and item["input_ids"][-1] == SEP_ID
            meta = item["metadata"]
            assert meta["window_end"] - meta["window_start"] == 62
            starts.add(meta["window_start"])
            # A pure function of (seed, epoch, idx, stage length).
            again = ds[(idx, epoch, 64)]
            assert np.array_equal(item["input_ids"], again["input_ids"])
            assert np.array_equal(item["labels"], again["labels"])
    # Random starts reach far beyond the first stage-length window of the record.
    assert len(starts) > 5 and max(starts) > 100
    # Plain indexing keeps the full configured length.
    assert ds[0]["input_ids"].shape[0] == 256


def test_stream_batches_follow_the_stage_length(tiny_config, datasets):
    from helix.data.collate import Collator
    from helix.train.stream import DeterministicStream

    tr, _, _ = datasets
    stream = DeterministicStream(tr, Collator(1), batch_size=4, seed=0)
    short = stream.next_batch(32)
    assert short["input_ids"].shape[1] <= 32
    lengths = short["attention_mask"].sum(dim=1)
    rows = torch.arange(short["input_ids"].shape[0])
    assert torch.all(short["input_ids"][rows, lengths - 1] == SEP_ID)  # [SEP] kept


def test_trainer_no_longer_truncates_collated_batches():
    from helix.train.trainer import Trainer

    assert not hasattr(Trainer, "_truncate")


def test_rc_batch_flips_the_whole_base_region_on_device():
    from helix.data.encoding import reverse_complement_ids
    from helix.train.rc_batch import reverse_complement_batch

    bases = torch.tensor([4, 5, 6, 7, 4, 9])  # A C G T A N
    with_sep = torch.cat([torch.tensor([CLS_ID]), bases, torch.tensor([SEP_ID, PAD_ID])])
    no_sep = torch.cat([torch.tensor([CLS_ID]), bases, torch.tensor([7, PAD_ID])])
    ids = torch.stack([with_sep, no_sep])
    mask = ids.ne(PAD_ID)
    strand = torch.full_like(ids, Strand.UNKNOWN)
    strand[0] = Strand.FORWARD
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "modality": torch.full_like(ids, Modality.DNA),
        "strand": strand,
        "aux_tracks": torch.arange(18, dtype=torch.float32).view(2, 9, 1),
    }
    rc = reverse_complement_batch(batch, torch.device("cpu"))
    expected0 = reverse_complement_ids(bases.numpy())
    assert rc["input_ids"][0, 0] == CLS_ID and rc["input_ids"][0, 7] == SEP_ID
    assert np.array_equal(rc["input_ids"][0, 1:7].numpy(), expected0)
    # Without [SEP] the last valid base is part of the flipped region.
    expected1 = reverse_complement_ids(no_sep[1:8].numpy())
    assert np.array_equal(rc["input_ids"][1, 1:8].numpy(), expected1)
    assert rc["input_ids"][1, 8] == PAD_ID
    # Strand: + becomes - on the bases; unknown stays unknown.
    assert torch.all(rc["strand"][0, 1:7] == Strand.REVERSE)
    assert torch.all(rc["strand"][1] == Strand.UNKNOWN)
    assert torch.equal(rc["aux_tracks"][0, 1:7, 0], torch.arange(6, 0, -1, dtype=torch.float32))


# ---- F1: strand markers ----------------------------------------------------------------
def test_rc_augmentation_keeps_unknown_strand(tiny_config):
    tiny_config.data.augmentation.reverse_complement_prob = 1.0
    unknown = _dataset(tiny_config, _records(4, 60), emit_positive=True)
    for idx in range(4):
        item = unknown[idx]
        assert item["metadata"]["reverse_complement_augmented"]
        assert set(item["strand"].tolist()) == {Strand.UNKNOWN}
        assert set(item["pos_strand"].tolist()) == {Strand.UNKNOWN}
    forward = _dataset(tiny_config, _records(2, 60, strand="+"))
    assert set(forward[0]["strand"].tolist()) == {Strand.REVERSE}


# ---- F4: weak motif targets --------------------------------------------------------------
def test_weak_motif_targets_are_per_window_top_k():
    from helix.losses.motif import weak_presence_targets

    generator = torch.Generator().manual_seed(0)
    activations = torch.rand(6, 40, 32, generator=generator).relu()
    targets = weak_presence_targets(activations)  # default k = 32 // 8 = 4
    assert torch.all(targets.sum(dim=1) == 4)
    peak = activations.amax(dim=1)
    top = peak.topk(4, dim=1).indices
    assert torch.equal(targets.gather(1, top), torch.ones(6, 4))
    assert not torch.all(targets == targets[0])  # windows differ, not a constant
    assert weak_presence_targets(torch.zeros(2, 10, 32)).sum() == 0  # nothing fired
    assert torch.all(weak_presence_targets(activations, top_k=2).sum(dim=1) == 2)


def test_weak_motif_loss_logs_an_informative_positive_fraction(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    unlabeled = {k: v for k, v in batch.items() if k not in {"motif_labels", "has_motif_labels"}}
    loss = compute_composite_loss(
        out, unlabeled, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert loss.statuses["motif"] == "active_weak_activation"
    n_filters = out.presence_logits.shape[-1]
    assert 0.0 < float(loss.terms["motif_target_pos_frac"]) <= (n_filters // 8) / n_filters


# ---- F2: region-aware entropy --------------------------------------------------------------
def test_rar_entropy_ignores_n_mask_and_padding(model):
    from helix.model.motif_conv import local_base_entropy
    from helix.vocab import MASK_ID, N_ID

    poly_a = torch.full((1, 40), 4)
    random_bases = torch.randint(4, 8, (1, 40), generator=torch.Generator().manual_seed(0))
    n_run = torch.full((1, 40), N_ID)
    masked = random_bases.clone()
    masked[0, 10:30] = MASK_ID
    padded = torch.cat([poly_a[:, :20], torch.full((1, 20), PAD_ID)], dim=1)
    ent = {
        name: local_base_entropy(model.one_hot_acgt(ids))
        for name, ids in {
            "poly_a": poly_a, "random": random_bases, "n_run": n_run,
            "masked": masked, "padded": padded,
        }.items()
    }
    assert torch.allclose(ent["poly_a"], torch.zeros(1, 40))
    assert ent["random"][0, 20] > 1.5
    assert torch.isnan(ent["n_run"]).all()  # no valid bases: neutral, not 2 bits
    assert torch.isnan(ent["masked"][0, 19:21]).all()  # mostly [MASK] windows
    assert torch.allclose(ent["padded"][0, :12], torch.zeros(12))  # pads are not bases
    assert torch.isnan(ent["padded"][0, 30:]).all()


def test_rar_entropy_window_is_centred():
    from helix.model.motif_conv import local_base_entropy

    one_hot = torch.zeros(1, 41, 4)
    one_hot[0, :, 0] = 1.0  # poly-A
    one_hot[0, 20] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # one C in the middle
    ent = local_base_entropy(one_hot, window=17)
    changed = torch.nonzero(ent[0] > 0).flatten().tolist()
    assert changed == list(range(12, 29))  # 20 - 8 .. 20 + 8, symmetric
    with pytest.raises(ValueError):
        local_base_entropy(one_hot, window=16)


def test_rar_threshold_is_neutral_for_invalid_windows():
    from helix.model.tokenizer import DynamicChunkTokenizer

    cfg = TokenizerConfig(use_rar=True)
    tok = DynamicChunkTokenizer(cfg, hidden_size=8)
    p = torch.full((1, 3), 0.5)
    entropy = torch.tensor([[0.2, float("nan"), 1.95]])
    thr = tok._threshold(p, entropy)
    expected = [cfg.boundary_threshold + cfg.rar_threshold_delta, cfg.boundary_threshold,
                cfg.boundary_threshold - cfg.rar_threshold_delta]
    assert torch.allclose(thr, torch.tensor([expected]))


# ---- F8: weight decay ---------------------------------------------------------------------
def test_weight_decay_exempts_alog_d_embeddings_and_pwm(model):
    from helix.config.schema import OptimizerConfig
    from helix.train.optim import build_optimizer, split_weight_decay

    decay, no_decay = split_weight_decay(model)
    decay_names = {name for name, _ in decay}
    no_decay_names = {name for name, _ in no_decay}
    exempt = [
        name for name in no_decay_names
        if name.endswith((".A_log", ".D", "filter_logits"))
        or name.startswith("embedding.") and name.endswith(".weight")
    ]
    assert any(name.endswith(".A_log") for name in exempt)
    assert any(name.endswith(".ssm.D") for name in exempt)
    assert "motif_module.filter_logits" in no_decay_names
    for table in ("token", "modality", "strand"):
        assert f"embedding.{table}.weight" in no_decay_names
    assert not any(name.endswith(("A_log", "filter_logits")) for name in decay_names)
    assert not any(name.startswith("embedding.") and "norm" not in name and name.endswith("weight")
                   and name.split(".")[1] in {"token", "modality", "strand"} for name in decay_names)
    # Real weight matrices are still decayed.
    assert any(name.endswith("mixer.mixer.in_proj.weight") for name in decay_names)
    assert "motif_module.presence.weight" in decay_names

    opt = build_optimizer(model, OptimizerConfig(weight_decay=0.05), torch.device("cpu"))
    decayed = {id(p) for p in opt.param_groups[0]["params"]}
    assert opt.param_groups[0]["weight_decay"] == 0.05
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert id(model.motif_module.filter_logits) not in decayed
    assert id(model.embedding.token.weight) not in decayed


# ---- F7: ratio loss --------------------------------------------------------------------------
def test_ratio_loss_detaches_f_like_hnet_unless_flagged():
    from helix.losses.ratio import ratio_loss

    n = 4.0
    prob = torch.rand(2, 50, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    hard = (prob.detach() >= 0.5).float()
    gate = hard + prob - prob.detach()  # straight-through gate
    mask = torch.ones(2, 50, dtype=torch.bool)

    loss = ratio_loss(gate, prob, mask, n)
    loss.backward()
    frac = hard.mean()
    expected = n / (n - 1.0) * (n * frac - 1.0) / prob.numel()  # dL/dG * dG/dp
    assert torch.allclose(prob.grad, torch.full_like(prob, float(expected)), atol=1e-6)

    prob.grad = None
    ratio_loss(gate, prob, mask, n, ste_f=True).backward()
    p_bar = prob.detach().mean()
    extra = n / (n - 1.0) * (n * p_bar - 1.0) / prob.numel()  # the old F-path term
    assert torch.allclose(prob.grad, torch.full_like(prob, float(expected + extra)), atol=1e-6)


def test_ratio_loss_flag_reaches_the_composite(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    tiny_config.loss.lambda_ratio = 1.0
    grads = []
    for ste_f in (False, True):
        tiny_config.loss.ratio_loss_ste_f = ste_f
        model.zero_grad(set_to_none=True)
        out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
        others = ("lambda_mlm", "lambda_nce", "lambda_supcon", "lambda_dom",
                  "lambda_motif", "lambda_struct", "lambda_rc", "lambda_vicreg")
        scales = dict.fromkeys(others, 0.0)
        compute_composite_loss(
            out, batch, tiny_config.loss, scales=scales,
            target_compression=tiny_config.model.tokenizer.target_compression,
        ).total.backward()
        grads.append(model.tokenizer.w_q.weight.grad.clone())
    assert not torch.allclose(grads[0], grads[1])


# ---- F13: downstream features -----------------------------------------------------------------
def test_downstream_training_features_are_not_augmented_by_default(tiny_config, tmp_path):
    from helix.build import build_run_data
    from helix.data.schema import write_jsonl

    tiny_config.data.augmentation.reverse_complement_prob = 1.0
    records = _records(12, 60)
    for index, record in enumerate(records):
        record.function_label = str(index % 2)
        record.meta["source_split"] = ["train", "validation", "test"][index % 3]
    path = tmp_path / "task.jsonl"
    write_jsonl(records, str(path))

    assert tiny_config.eval.train_augmentation is False
    clean = build_run_data(tiny_config, path, emit_positive=False, apply_masking=False,
                           augment_train=tiny_config.eval.train_augmentation)
    assert not any(clean.train[i]["metadata"]["reverse_complement_augmented"]
                   for i in range(len(clean.train)))
    augmented = build_run_data(tiny_config, path, emit_positive=False, apply_masking=False,
                               augment_train=True)
    assert all(augmented.train[i]["metadata"]["reverse_complement_augmented"]
               for i in range(len(augmented.train)))


# ---- B1: chunked selective scan ------------------------------------------------------------------
def _scan_inputs(batch, length, d_inner, d_state, seed, *, strong=False):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(batch, length, d_inner, generator=g)
    delta = torch.nn.functional.softplus(torch.randn(batch, length, d_inner, generator=g))
    if strong:
        delta = delta * 20.0  # dt * A down to about -50 per step at A = -1
    a_log = torch.log(torch.rand(d_inner, d_state, generator=g) * 4 + 0.5)
    b = torch.randn(batch, length, d_state, generator=g)
    c = torch.randn(batch, length, d_state, generator=g)
    d = torch.randn(d_inner, generator=g)
    leaves = [t.requires_grad_(True) for t in (u, delta, a_log, b, c, d)]
    return leaves


@pytest.mark.parametrize(
    "length,chunk,strong",
    [(1, 64, False), (37, 64, False), (64, 64, False), (150, 64, False), (200, 16, True)],
)
def test_chunked_scan_matches_reference_forward_and_backward(length, chunk, strong):
    from helix.model.ssm import selective_scan_chunked, selective_scan_reference

    grads = []
    outputs = []
    for fn in (selective_scan_reference, lambda *a: selective_scan_chunked(*a, chunk=chunk)):
        u, delta, a_log, b, c, d = _scan_inputs(2, length, 6, 4, seed=length, strong=strong)
        y = fn(u, delta, -torch.exp(a_log), b, c, d)
        weights = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
        (y * weights).sum().backward()
        outputs.append(y.detach())
        # A one-token scan never decays, so A gets no gradient (None == zeros).
        grads.append(
            [torch.zeros_like(t) if t.grad is None else t.grad for t in (u, delta, a_log, b, c, d)]
        )
    assert torch.allclose(outputs[0], outputs[1], atol=1e-4, rtol=1e-4)
    for ref, new in zip(grads[0], grads[1], strict=True):
        assert torch.allclose(ref, new, atol=1e-4, rtol=1e-4)


def test_portable_mixer_uses_mamba_initialisation():
    from helix.model.ssm import SelectiveSSM

    ssm = SelectiveSSM(d_inner=256, d_state=16, dt_rank=8)
    dt = torch.nn.functional.softplus(ssm.dt_proj.bias.detach())
    assert dt.min() >= 1e-4 and dt.max() <= 0.1 + 1e-6
    assert dt.min() < 0.005 and dt.max() > 0.05  # spans the log-uniform range
    assert ssm.dt_proj.weight.abs().max() <= 8**-0.5
    assert torch.allclose(ssm.A_log, torch.log(torch.arange(1, 17.0)).repeat(256, 1))
    assert torch.equal(ssm.D.detach(), torch.ones(256))
    assert ssm.A_log._no_weight_decay and ssm.D._no_weight_decay


# ---- B3: fused route and fallback ---------------------------------------------------------------
def _fake_selective_scan_fn(u, delta, A, B, C, D, z=None, delta_bias=None, delta_softplus=False):
    """mamba_ssm's selective_scan_ref semantics, in its (B, D, L) / (B, N, L) layout."""
    from helix.model.ssm import selective_scan_reference

    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[:, None].float()
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    y = selective_scan_reference(
        u.transpose(1, 2).float(), delta.transpose(1, 2), A,
        B.transpose(1, 2).float(), C.transpose(1, 2).float(), D,
    ).transpose(1, 2)
    if z is not None:
        y = y * torch.nn.functional.silu(z.float())
    return y.to(u.dtype)


def _fake_causal_conv1d_fn(x, weight, bias=None, activation=None):
    width = weight.shape[-1]
    out = torch.nn.functional.conv1d(
        x, weight.unsqueeze(1), bias, padding=width - 1, groups=x.shape[1]
    )[..., : x.shape[-1]]
    return torch.nn.functional.silu(out) if activation == "silu" else out


@pytest.fixture
def fused_state(monkeypatch):
    import helix.model.ssm as ssm

    monkeypatch.setitem(ssm._FUSED_STATE, "disabled", False)
    monkeypatch.setitem(ssm._FUSED_STATE, "verified", False)
    monkeypatch.setattr(ssm, "_fused_device", lambda x: True)
    return ssm


@pytest.mark.parametrize("with_conv", [True, False])
def test_fused_route_shares_parameters_with_the_portable_mixer(fused_state, monkeypatch, with_conv):
    ssm = fused_state
    conv = _fake_causal_conv1d_fn if with_conv else None
    monkeypatch.setattr(ssm, "_fused_kernels", lambda: (_fake_selective_scan_fn, conv))
    torch.manual_seed(0)
    fused = ssm.MambaMixer(BackboneConfig(hidden_size=32, ssm_state_dim=8, ssm_backend="auto"))
    portable = ssm.MambaMixer(BackboneConfig(hidden_size=32, ssm_state_dim=8, ssm_backend="portable"))
    portable.load_state_dict(fused.state_dict())  # one state_dict serves both routes
    x = torch.randn(2, 70, 32)
    assert torch.allclose(fused(x), portable(x), atol=1e-5)
    assert ssm._FUSED_STATE["verified"]


def test_auto_backend_falls_back_when_the_fused_kernel_fails(fused_state, monkeypatch):
    ssm = fused_state

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    monkeypatch.setattr(ssm, "_fused_kernels", lambda: (broken, None))
    torch.manual_seed(0)
    auto = ssm.MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="auto"))
    portable = ssm.MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="portable"))
    portable.load_state_dict(auto.state_dict())
    x = torch.randn(1, 9, 16)
    with pytest.warns(RuntimeWarning, match="falls back to the portable"):
        out = auto(x)
    assert torch.allclose(out, portable(x))
    assert ssm._FUSED_STATE["disabled"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # later calls do not retry or warn again
        auto(x)
    explicit = ssm.MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="mamba"))
    with pytest.raises(RuntimeError, match="no kernel image"):
        explicit(x)


def test_auto_backend_runs_portable_on_cpu_inputs(monkeypatch):
    import helix.model.ssm as ssm

    def must_not_run(*args, **kwargs):
        raise AssertionError("fused kernel called for a CPU tensor")

    monkeypatch.setattr(ssm, "_fused_kernels", lambda: (must_not_run, None))
    mixer = ssm.MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="auto"))
    assert mixer(torch.randn(1, 5, 16)).shape == (1, 5, 16)


# ---- B4: up-sampling scan --------------------------------------------------------------------------
@pytest.mark.parametrize("length", [5, 64, 150])
def test_upsample_scan_matches_reference_loop(length):
    from helix.model.tokenizer import DynamicChunkTokenizer, ema_reference

    g = torch.Generator().manual_seed(length)
    tok = DynamicChunkTokenizer(TokenizerConfig(), hidden_size=8)
    mask = torch.ones(3, length, dtype=torch.bool)
    mask[1, length // 2 :] = False
    boundaries = (torch.rand(3, length, generator=g) < 0.25).float()
    boundaries[:, 0] = 1.0
    boundaries = boundaries * mask
    seg_index = (boundaries.cumsum(1) - 1).clamp_min(0).long()
    m = int(seg_index.max()) + 1
    results = []
    for use_reference in (True, False):
        p = torch.rand(3, length, generator=torch.Generator().manual_seed(1)).clamp(1e-4, 1 - 1e-4)
        p = torch.where(mask, p, torch.zeros_like(p)).requires_grad_(True)
        seg = torch.randn(3, m, 8, generator=torch.Generator().manual_seed(2)).requires_grad_(True)
        if use_reference:
            broadcast = torch.gather(seg, 1, seg_index.unsqueeze(-1).expand(-1, -1, 8))
            out = ema_reference(p, broadcast) * mask.unsqueeze(-1)
        else:
            out = tok.upsample(seg, p, seg_index, mask)
        weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(3))
        (out * weights).sum().backward()
        results.append((out.detach(), p.grad, seg.grad))
    for ref, new in zip(results[0], results[1], strict=True):
        assert torch.allclose(ref, new, atol=1e-5, rtol=1e-4)


# ---- B5: batched collapse guard, sync-free terms -----------------------------------------------------
def test_batched_collapse_guard_matches_the_per_row_rule():
    from helix.model.tokenizer import DynamicChunkTokenizer

    cfg = TokenizerConfig(boundary_threshold=0.99, max_compression=4.0)
    tok = DynamicChunkTokenizer(cfg, hidden_size=16)
    torch.manual_seed(0)
    h = torch.randn(3, 40, 16)
    mask = torch.ones(3, 40, dtype=torch.bool)
    mask[1, 25:] = False
    p, b_hard, _, _, forced = tok.route(h, mask)
    for row in range(3):
        valid = int(mask[row].sum())
        assert int(b_hard[row].sum()) == max(1, math.ceil(valid / 4.0))
        natural = (p[row] >= 0.99) & mask[row]
        natural[0] = True
        added = b_hard[row].bool() & ~natural
        assert int(added.sum()) == int(forced[row])
        # Every added boundary scores at least as high as every candidate left out.
        left = mask[row] & ~b_hard[row].bool()
        if added.any() and left.any():
            assert p[row][added].min() >= p[row][left].max()


def test_loss_terms_stay_tensors_until_logged(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss, terms_to_floats

    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    loss = compute_composite_loss(
        out, batch, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert isinstance(loss.terms["mlm"], torch.Tensor) and not loss.terms["mlm"].requires_grad
    assert isinstance(loss.terms["active_loss_count"], float)
    host = terms_to_floats(loss.terms)
    assert all(not isinstance(v, torch.Tensor) for v in host.values())
    assert host["total"] == pytest.approx(float(loss.total.detach()))


def test_supcon_and_mlm_return_zero_without_pairs_or_targets():
    from helix.losses.contrastive import supervised_contrastive
    from helix.losses.mlm import mlm_loss

    feats = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1).requires_grad_(True)
    loss = supervised_contrastive(feats, torch.tensor([0, 1, 2, 3]), 0.1)
    assert loss.item() == 0.0 and loss.requires_grad
    logits = torch.randn(2, 5, 10, requires_grad=True)
    empty = mlm_loss(logits, torch.full((2, 5), -100))
    assert empty.item() == 0.0 and empty.requires_grad


# ---- B6: worker-backed stream ---------------------------------------------------------------------
def test_stream_workers_reproduce_the_single_process_stream(tiny_config, datasets):
    from helix.data.collate import Collator
    from helix.train.stream import DeterministicStream

    tr, _, _ = datasets
    collator = Collator(tiny_config.data.pad_to_multiple)
    plain = DeterministicStream(tr, collator, 4, seed=3)
    workers = DeterministicStream(tr, collator, 4, seed=3, num_workers=1)
    resumed = None
    try:
        for step in range(14):
            length = 32 if step < 7 else 64  # a curriculum stage boundary
            a, b = plain.next_batch(length), workers.next_batch(length)
            for key in ("input_ids", "labels", "strand", "pos_input_ids"):
                assert torch.equal(a[key], b[key]), (step, key)
            if step == 9:  # interrupt the worker stream and resume it from its state
                state = workers.state_dict()
                workers.close()
                resumed = DeterministicStream(tr, collator, 4, seed=0, num_workers=1)
                resumed.load_state_dict(state)
                workers = resumed
        assert plain.state_dict() == workers.state_dict()
    finally:
        workers.close()


def test_exact_resume_with_dataloader_workers(tiny_config, datasets, tmp_path):
    """Interrupted training with workers ends bit-identical to uninterrupted training."""
    import hashlib

    from helix.model import HelixModel
    from helix.train.trainer import Trainer
    from helix.utils import seed_everything

    tr, va, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.data.num_workers = 1
    tiny_config.train.max_steps = 6
    tiny_config.train.eval_every = 10_000
    tiny_config.train.log_every = 10_000
    tiny_config.train.ckpt_every = 6

    def run(name, *, resume=False, until=None):
        tiny_config.run.run_name = name
        seed_everything(1337)
        model = HelixModel(tiny_config.model)
        Trainer(tiny_config, model, tr, va, base_dir=tmp_path).fit(resume=resume, until_step=until)
        digest = hashlib.sha256()
        for _, value in sorted(model.state_dict().items()):
            digest.update(value.detach().float().numpy().tobytes())
        return digest.hexdigest()

    full = run("full")
    run("cut", until=3)
    assert run("cut", resume=True) == full


# ---- NaN guard ---------------------------------------------------------------------------------------
def test_nan_guard_skips_the_whole_step(tiny_config, datasets, tmp_path, monkeypatch):
    from helix.model import HelixModel
    from helix.train.trainer import Trainer

    tr, va, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.train.grad_accum_steps = 2
    trainer = Trainer(tiny_config, HelixModel(tiny_config.model), tr, va, base_dir=tmp_path)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    real = trainer._forward_loss
    calls = {"n": 0}

    def poisoned(batch, grl, scales):
        lo, out = real(batch, grl, scales)
        calls["n"] += 1
        if calls["n"] == 2:
            lo.total = lo.total * float("nan")
        return lo, out

    monkeypatch.setattr(trainer, "_forward_loss", poisoned)
    metrics = trainer._optimizer_step(0)
    assert metrics["nan_skips"] == 1.0 and metrics["skipped_step"] == 1.0
    assert metrics["tokens"] == 0
    after = trainer.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert trainer.scheduler.last_epoch == 0


# ---- B7/B8: dtype resolution and evaluation autocast --------------------------------------------------
@pytest.mark.parametrize("capability,expected", [((7, 5), torch.float16), ((8, 0), torch.bfloat16)])
def test_auto_dtype_uses_bf16_only_on_sm80_and_newer(monkeypatch, capability, expected):
    from helix.utils import env

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    assert env.resolve_dtype(torch.device("cuda"), "auto") == expected
    assert env._cuda_supports_bf16() == (expected == torch.bfloat16)
    assert env.resolve_dtype(torch.device("cpu"), "auto") == torch.float32


def test_evaluation_autocast_is_cuda_only(model):
    from helix.utils.env import autocast_context, inference_autocast

    assert type(autocast_context("cpu", "bf16", cuda_only=True)).__name__ == "nullcontext"
    assert type(autocast_context("cpu", "bf16")).__name__ == "autocast"
    model.compute_dtype = "bf16"
    assert type(inference_autocast(model, "cpu")).__name__ == "nullcontext"
