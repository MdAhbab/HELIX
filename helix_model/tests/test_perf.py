"""Regression tests for the T4 speed work (../planning/archive/changes_perf.md).

The SSD-style selective scan and the tuned chunk-parallel recurrence against the
sequential reference, the memory-bounded (blockwise, recomputed) portable scan, the
stacked BiMamba directions, the single-call local attention, the fused-view encoder
pass, per-phase step timing, and the t4_ablation / g4_final speed defaults.
"""

from __future__ import annotations

import pytest
import torch

from helix.config.schema import BackboneConfig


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
    return [t.requires_grad_(True) for t in (u, delta, a_log, b, c, d)]


def _compare_with_reference(scan, length, *, strong=False, batch=2, d_inner=6, d_state=4):
    from helix.model.ssm import selective_scan_reference

    outputs, grads = [], []
    for fn in (selective_scan_reference, scan):
        u, delta, a_log, b, c, d = _scan_inputs(batch, length, d_inner, d_state, seed=length,
                                                strong=strong)
        y = fn(u, delta, -torch.exp(a_log), b, c, d)
        weights = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
        (y * weights).sum().backward()
        outputs.append(y.detach())
        grads.append(
            [torch.zeros_like(t) if t.grad is None else t.grad for t in (u, delta, a_log, b, c, d)]
        )
    assert torch.allclose(outputs[0], outputs[1], atol=1e-4, rtol=1e-4)
    for ref, new in zip(grads[0], grads[1], strict=True):
        assert torch.allclose(ref, new, atol=1e-4, rtol=1e-4)


# ---- SSD-style scan ------------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [16, 32, 64])
@pytest.mark.parametrize("length", [1, 5, 37, 64, 150, 200])
def test_ssd_scan_matches_reference_forward_and_backward(chunk, length):
    from helix.model.ssm import selective_scan_ssd

    # 37, 150 and 200 are not multiples of any chunk; 150 and 200 need carry recursion.
    _compare_with_reference(lambda *a: selective_scan_ssd(*a, chunk=chunk), length)


@pytest.mark.parametrize("chunk", [16, 32, 64])
def test_ssd_scan_is_exact_under_strong_decay(chunk):
    from helix.model.ssm import selective_scan_ssd

    # Segment sums, not prefix-sum differences: strong decay keeps 1e-4 agreement.
    _compare_with_reference(lambda *a: selective_scan_ssd(*a, chunk=chunk), 200, strong=True)


def test_ssd_scan_recurses_over_many_chunks():
    from helix.model.ssm import selective_scan_ssd

    # 1000 tokens at chunk 4: 250 chunks, carried through four recursion levels.
    _compare_with_reference(lambda *a: selective_scan_ssd(*a, chunk=4), 1000)


def test_ssd_scan_has_no_loop_over_positions():
    from torch.overrides import TorchFunctionMode

    from helix.model.ssm import selective_scan_ssd

    class Count(TorchFunctionMode):
        calls = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            Count.calls += 1
            return func(*args, **(kwargs or {}))

    counts = []
    for length in (64, 256):
        u, delta, a_log, b, c, d = _scan_inputs(1, length, 4, 2, seed=0)
        Count.calls = 0
        with Count():
            selective_scan_ssd(u, delta, -torch.exp(a_log), b, c, d, chunk=16)
        counts.append(Count.calls)
    # 4 chunks vs 16 chunks: one more carry level, not 4x the ops.
    assert counts[1] < counts[0] + 40


# ---- chunk-parallel recurrence ------------------------------------------------------------------
@pytest.mark.parametrize("length", [1, 37, 200, 1000])
def test_auto_chunked_scan_matches_reference(length):
    from helix.model.ssm import selective_scan_chunked

    _compare_with_reference(selective_scan_chunked, length)


def test_auto_chunk_tracks_sqrt_length():
    from helix.model.ssm import _auto_chunk

    assert [_auto_chunk(n) for n in (1, 50, 176, 680, 1024, 10_000)] == [8, 8, 16, 32, 32, 64]


# ---- memory-bounded portable scan ---------------------------------------------------------------
@pytest.mark.parametrize("method", ["chunked", "ssd"])
def test_memory_bounded_scan_is_exact_with_row_and_channel_blocks(monkeypatch, method):
    import helix.model.ssm as ssm

    monkeypatch.setattr(ssm, "SCAN_BLOCK_ELEMENTS", 64)  # forces 1 row x 1 channel blocks
    blocks = ssm._scan_blocks(method, (2, 150, 6, 4), None)
    assert len(blocks) == 12
    _compare_with_reference(
        lambda *a: ssm.selective_scan(*a, method=method, memory_bounded=True), 150
    )


@pytest.mark.parametrize("method", ["chunked", "ssd"])
def test_scan_blocks_respect_the_workspace_bound(monkeypatch, method):
    import helix.model.ssm as ssm

    monkeypatch.setattr(ssm, "SCAN_BLOCK_ELEMENTS", 1 << 20)
    shape = (32, 200, 512, 16)
    blocks = ssm._scan_blocks(method, shape, None)
    width = ssm.SSD_CHUNK if method == "ssd" else 1
    for rows, chans in blocks:
        elements = (rows.stop - rows.start) * (chans.stop - chans.start) * (200 + width) * width * 16
        assert elements <= 1 << 20
    covered = torch.zeros(32, 512, dtype=torch.int32)
    for rows, chans in blocks:
        covered[rows, chans] += 1
    assert torch.equal(covered, torch.ones_like(covered))  # an exact partition


def test_memory_bounded_scan_saves_only_its_inputs():
    from helix.model.ssm import selective_scan

    u, delta, a_log, b, c, d = _scan_inputs(2, 96, 8, 4, seed=0)
    saved: list[int] = []

    def pack(t):
        saved.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        selective_scan(u, delta, -torch.exp(a_log), b, c, d, memory_bounded=True)
    state_history = 2 * 96 * 8 * 4
    assert max(saved) < state_history  # nothing of size (B, L, D, N) is kept
    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        selective_scan(u, delta, -torch.exp(a_log), b, c, d, memory_bounded=False)
    assert max(saved) >= state_history


def test_selective_ssm_bounds_memory_only_on_cuda_and_without_checkpointing():
    from helix.model.backbone import HybridBackbone
    from helix.model.ssm import SelectiveSSM

    backbone = HybridBackbone(BackboneConfig(hidden_size=16, n_blocks=2, attn_every=0))
    ssms = [m for m in backbone.modules() if isinstance(m, SelectiveSSM)]
    assert ssms and all(m.memory_bounded for m in ssms)
    backbone.set_gradient_checkpointing(True)  # blocks are recomputed anyway
    assert not any(m.memory_bounded for m in ssms)
    backbone.set_gradient_checkpointing(False)
    assert all(m.memory_bounded for m in ssms)


def test_portable_scan_choice_reaches_the_mixer_and_matches():
    from helix.model.ssm import MambaMixer

    torch.manual_seed(0)
    chunked = MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="portable"))
    ssd = MambaMixer(BackboneConfig(hidden_size=16, ssm_backend="portable",
                                    ssm_portable_scan="ssd"))
    ssd.load_state_dict(chunked.state_dict())
    assert chunked.ssm.scan == "chunked" and ssd.ssm.scan == "ssd"
    x = torch.randn(2, 45, 16)
    assert torch.allclose(chunked(x), ssd(x), atol=1e-5)


def test_unknown_portable_scan_is_rejected():
    from helix.config.loader import load_config

    with pytest.raises(ValueError, match="ssm_portable_scan"):
        load_config("tiny", overrides={"model": {"backbone": {"ssm_portable_scan": "loop"}}})


# ---- BiMamba directions in one batch ------------------------------------------------------------
@pytest.mark.parametrize("masked", [True, False])
def test_bimamba_stacked_directions_match_two_calls(masked):
    from helix.model.ssm import BiMamba, _reverse_valid_prefix

    torch.manual_seed(0)
    bi = BiMamba(BackboneConfig(hidden_size=16, ssm_backend="portable"))
    x = torch.randn(3, 20, 16)
    mask = None
    if masked:
        mask = torch.ones(3, 20, dtype=torch.bool)
        mask[1, 12:] = False
        mask[2, 5:] = False
    calls = []
    hook = bi.mixer.register_forward_hook(lambda mod, inp, out: calls.append(inp[0].shape[0]))
    out = bi(x, mask)
    hook.remove()
    assert calls == [6]  # one mixer call over both directions
    xm = x if mask is None else x * mask.unsqueeze(-1)
    forward = bi.mixer(xm)
    reverse = _reverse_valid_prefix(bi.mixer(_reverse_valid_prefix(xm, mask)), mask)
    expected = 0.5 * (forward + reverse)
    if mask is not None:
        expected = expected * mask.unsqueeze(-1)
    assert torch.allclose(out, expected, atol=1e-6)


# ---- local attention ----------------------------------------------------------------------------
def test_local_attention_uses_one_sdpa_call_when_one_chunk_spans_the_sequence(monkeypatch):
    from helix.model.attention import MultiHeadSelfAttention

    real_sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def tracked(q, k, v, *args, **kwargs):
        calls.append(q.shape[-2])
        return real_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", tracked)
    cfg = {"hidden_size": 16, "attn_num_heads": 2, "attn_window": 8, "dropout": 0.0}
    single = MultiHeadSelfAttention(BackboneConfig(**cfg, attn_query_chunk_size=40)).eval()
    chunked = MultiHeadSelfAttention(BackboneConfig(**cfg, attn_query_chunk_size=4)).eval()
    chunked.load_state_dict(single.state_dict())
    x = torch.randn(3, 40, 16)
    mask = torch.ones(3, 40, dtype=torch.bool)
    mask[0, -7:] = False
    mask[1, 3:] = False
    out_single = single(x, mask)
    assert calls == [40]  # 40 <= 40 + 2 * 8: a single dense band-masked call
    calls.clear()
    out_chunked = chunked(x, mask)
    assert len(calls) == 10  # 40 > 4 + 2 * 8: query chunks of 4
    assert torch.allclose(out_single, out_chunked, atol=1e-6)
    assert torch.count_nonzero(out_single[0, -7:]) == 0 and torch.count_nonzero(out_single[1, 3:]) == 0


# ---- fused-view encoder pass --------------------------------------------------------------------
def _views_inputs(generator):
    def make(rows, width, lengths):
        ids = torch.randint(4, 8, (rows, width), generator=generator)
        ids[:, 0] = 1
        mask = torch.zeros(rows, width, dtype=torch.bool)
        for row, n in enumerate(lengths):
            ids[row, n - 1] = 2
            ids[row, n:] = 0
            mask[row, :n] = True
        return ids, mask

    ids, mask = make(3, 64, [64, 50, 33])
    pos_ids, pos_mask = make(3, 72, [70, 41, 72])
    return ids, mask, pos_ids, pos_mask


@pytest.mark.parametrize("rc_router", [False, True])
def test_forward_with_views_matches_separate_passes(tiny_config, rc_router):
    from helix.model import HelixModel
    from helix.train.rc_batch import reverse_complement_batch

    tiny_config.model.tokenizer.rc_symmetric_router = rc_router
    torch.manual_seed(0)
    model = HelixModel(tiny_config.model).eval()
    ids, mask, pos_ids, pos_mask = _views_inputs(torch.Generator().manual_seed(0))
    zeros, pos_zeros = torch.zeros_like(ids), torch.zeros_like(pos_ids)
    rc = reverse_complement_batch(
        {"input_ids": ids, "attention_mask": mask, "modality": zeros, "strand": zeros},
        torch.device("cpu"),
    )
    pos = {"input_ids": pos_ids, "attention_mask": pos_mask, "modality": pos_zeros,
           "strand": pos_zeros, "aux_tracks": None}
    with torch.no_grad():
        ref = model(ids, mask, zeros, zeros)
        ref_pos = model.embed_sequence(pos_ids, pos_mask, pos_zeros, pos_zeros, normalize=False)
        ref_rc = model.embed_sequence(rc["input_ids"], rc["attention_mask"], rc["modality"],
                                      rc["strand"], None, normalize=False)
        out, views = model.forward_with_views(ids, mask, zeros, zeros, None, views=[pos, rc])
    assert out.hidden.shape == ref.hidden.shape
    for name in ("hidden", "pooled", "mlm_logits", "embedding", "presence_logits",
                 "motif_activations"):
        assert torch.allclose(getattr(out, name), getattr(ref, name), atol=1e-5), name
    for name in ("boundary_prob", "boundaries", "seg_index", "n_segments", "boundary_rate"):
        assert torch.allclose(getattr(out.tokenizer, name).float(),
                              getattr(ref.tokenizer, name).float(), atol=1e-6), name
    assert torch.allclose(out.tokenizer.compression_ratio, ref.tokenizer.compression_ratio)
    for (pooled, raw), (ref_pooled, ref_raw) in zip(views, (ref_pos, ref_rc), strict=True):
        assert torch.allclose(pooled, ref_pooled, atol=1e-5)
        assert torch.allclose(raw, ref_raw, atol=1e-5)


def test_forward_with_views_falls_back_when_inputs_differ(tiny_config, monkeypatch):
    from helix.model import HelixModel

    torch.manual_seed(0)
    model = HelixModel(tiny_config.model).eval()
    ids, mask, pos_ids, pos_mask = _views_inputs(torch.Generator().manual_seed(1))
    encoded = []
    real = model._encode
    monkeypatch.setattr(model, "_encode", lambda *a: encoded.append(a[0].shape[0]) or real(*a))
    view = {"input_ids": pos_ids, "attention_mask": pos_mask, "modality": torch.zeros_like(pos_ids),
            "strand": None, "aux_tracks": None}
    with torch.no_grad():
        model.forward_with_views(ids, mask, torch.zeros_like(ids), None, None, views=[view])
        assert encoded == [6]  # same optional inputs: one stacked pass
        encoded.clear()
        view["strand"] = torch.zeros_like(pos_ids)  # the batch has no strand: separate passes
        model.forward_with_views(ids, mask, torch.zeros_like(ids), None, None, views=[view])
    assert encoded == [3, 3]


# ---- trainer: fused views and per-phase timing --------------------------------------------------
def _perf_trainer(tiny_config, datasets, tmp_path, name, **train):
    from helix.model import HelixModel
    from helix.train.trainer import Trainer
    from helix.utils import seed_everything

    tr, va, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.loss.lambda_rc = 0.05
    tiny_config.loss.lambda_nce = 0.2
    for key, value in train.items():
        setattr(tiny_config.train, key, value)
    tiny_config.run.run_name = name
    seed_everything(0)
    return Trainer(tiny_config, HelixModel(tiny_config.model), tr, va, base_dir=tmp_path)


@pytest.mark.parametrize("fuse", [True, False])
def test_log_steps_record_per_phase_times(tiny_config, datasets, tmp_path, fuse):
    trainer = _perf_trainer(tiny_config, datasets, tmp_path, f"phases{fuse}",
                            fuse_views=fuse, grad_accum_steps=2)
    assert trainer.use_positive and trainer.use_rc
    timed = trainer._optimizer_step(0, timed=True)
    untimed = trainer._optimizer_step(1)
    forward = ["fwd_views"] if fuse else ["fwd_main", "fwd_pos", "fwd_rc"]
    for phase in ("data", "loss", "bwd", "opt", *forward):
        assert timed[f"time_{phase}_s"] >= 0.0, phase
    assert timed["time_fwd_s"] == pytest.approx(sum(timed[f"time_{p}_s"] for p in forward))
    parts = sum(v for k, v in timed.items()
                if k.startswith("time_") and k not in ("time_fwd_s", "time_step_s"))
    assert parts == pytest.approx(timed["time_step_s"])
    assert timed["ssm_fused"] == 0.0  # CPU: portable route
    assert not any(k.startswith("time_") for k in untimed)
    assert all(torch.isfinite(torch.as_tensor(float(timed[k]))) for k in ("total", "rc", "nce"))


def test_fused_views_train_like_separate_passes(tiny_config, datasets, tmp_path):
    from helix.losses.composite import terms_to_floats

    losses = {}
    for fuse in (True, False):
        trainer = _perf_trainer(tiny_config, datasets, tmp_path, f"fuse{fuse}", fuse_views=fuse)
        trainer.model.eval()  # no dropout: the two paths compute the same function
        batch = trainer._to_device(trainer.stream.next_batch(64))
        lo, _ = trainer._forward_loss(batch, 0.0, {})
        losses[fuse] = terms_to_floats(lo.terms)
    assert {"total", "mlm", "nce", "rc", "ratio"} <= set(losses[False])
    assert set(losses[True]) == set(losses[False])
    for key, value in losses[False].items():
        assert losses[True][key] == pytest.approx(value, rel=1e-4, abs=1e-5), key


def test_fit_writes_phase_times_to_metrics_on_log_steps_only(tiny_config, datasets, tmp_path):
    import json

    trainer = _perf_trainer(tiny_config, datasets, tmp_path, "phase_log",
                            max_steps=4, log_every=2, eval_every=10_000, ckpt_every=10_000)
    trainer.curriculum.total_steps = trainer.total_steps = 4
    trainer.fit()
    rows = [json.loads(line) for line in
            (tmp_path / "results" / "runs" / "phase_log" / "metrics.jsonl").open()]
    train_rows = [row for row in rows if row["phase"] == "train"]
    assert [row["step"] for row in train_rows] == [0, 2]
    assert all("time_step_s" in row and "time_bwd_s" in row for row in train_rows)


# ---- speed defaults of the T4 and G4 profiles ---------------------------------------------------
def test_t4_profile_trains_one_32_sequence_micro_batch_with_checkpointing():
    from helix.config.loader import load_config

    cfg = load_config("t4_ablation")
    assert cfg.train.batch_size * cfg.train.grad_accum_steps == 32  # tokens per step unchanged
    assert (cfg.train.batch_size, cfg.train.grad_accum_steps) == (32, 1)
    # Probe v3: batch 32 without checkpointing runs out of a T4's 15 GB before the router
    # compresses; with it, peak VRAM is 7.5 GB.
    assert cfg.train.activation_checkpointing is True
    assert cfg.train.max_steps == sum(stage.steps for stage in cfg.curriculum)
    assert cfg.train.fuse_views is True
    assert cfg.data.num_workers == 4 and cfg.data.pin_memory is True
    # g4_final (96 GB) runs without checkpointing; the notebook's CHECKPOINTING switch only
    # turns it on, which keeps the model and curriculum so a run can still resume.
    g4 = load_config("g4_final")
    assert g4.profile == "g4_final" and g4.dtype == "bf16"
    assert (g4.train.batch_size, g4.train.grad_accum_steps) == (16, 2)
    assert g4.train.activation_checkpointing is False
    assert g4.train.max_steps == sum(stage.steps for stage in g4.curriculum)


def test_t4_profile_uses_the_pinned_dataloader_path(tiny_config, datasets, tmp_path, monkeypatch):
    import helix.train.stream as stream_module
    from helix.model import HelixModel
    from helix.train.trainer import Trainer

    seen = {}

    class FakeLoader:
        def __init__(self, dataset, **kwargs):
            seen.update(kwargs)

        def __iter__(self):
            return iter(())

    monkeypatch.setattr(stream_module, "DataLoader", FakeLoader)
    tr, va, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.data.num_workers = 4
    tiny_config.data.pin_memory = True
    trainer = Trainer(tiny_config, HelixModel(tiny_config.model), tr, va, base_dir=tmp_path)
    assert trainer.stream.num_workers == 4
    assert trainer.stream.pin_memory is False  # pinned memory only with a CUDA device
    trainer.stream._start_loader(64)
    assert seen["num_workers"] == 4 and seen["collate_fn"] is trainer.collator
    # What the trainer builds on a CUDA device (pin_memory and self.device.type == "cuda").
    cuda_stream = stream_module.DeterministicStream(
        tr, trainer.collator, 32, num_workers=4, pin_memory=True
    )
    cuda_stream._start_loader(64)
    assert seen["pin_memory"] is True and seen["num_workers"] == 4
