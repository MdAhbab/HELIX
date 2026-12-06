"""Typed configuration schema for HELIX.

Every knob the model, data pipeline, trainer, PEFT stack and evaluator read lives
here as a nested dataclass with sensible defaults. YAML profiles (``configs/*.yaml``)
only need to specify *deltas* from these defaults. The dataclasses are the single
source of truth: a resolved :class:`HelixConfig` is serialised verbatim into every
run directory so experiments are reproducible.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, is_dataclass
from typing import Any, get_args, get_origin, get_type_hints

from helix.vocab import VOCAB_SIZE, Modality, Strand

# =================================================================================
# Model sub-configs
# =================================================================================


@dataclass
class EmbeddingConfig:
    """Input representation: base + modality + strand (+ optional aligned tracks)."""

    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 256  # h0 of the embedding/motif-conv stage
    modality_size: int = Modality.SIZE
    strand_size: int = Strand.SIZE
    use_modality: bool = True
    use_strand: bool = True
    aux_track_dim: int = 0  # width of optional aligned auxiliary tracks (0 = none)
    dropout: float = 0.1
    padding_idx: int = 0


@dataclass
class MotifConvConfig:
    """Multi-scale depthwise-separable 1D convolution front end (widths span motifs)."""

    kernel_widths: list[int] = field(default_factory=lambda: [3, 5, 7, 11, 15])
    channels_per_width: int = 48  # channels emitted per kernel width, then concatenated
    dropout: float = 0.05
    activation: str = "relu"


@dataclass
class TokenizerConfig:
    """Differentiable dynamic-chunking (H-Net) tokenizer."""

    mode: str = "dynamic"  # dynamic | single_base | fixed_chunk (ablation baselines)
    target_compression: float = 6.0  # N in the ratio loss; targets rho ~= 6
    max_compression: float = 12.0  # safety ceiling before the router converges
    boundary_threshold: float = 0.5  # b_t = 1[p_t >= threshold]
    straight_through: bool = True  # hard forward boundary with soft router gradients
    use_gumbel: bool = False  # Gumbel-Softmax relaxation instead of plain STE
    gumbel_tau: float = 1.0
    use_rar: bool = False  # entropy-conditioned Region-Aware Ratio
    rar_entropy_low: float = 1.0  # bits; below -> compress harder
    rar_entropy_high: float = 1.8  # bits; above -> keep more tokens
    rar_threshold_delta: float = 0.1  # +/- applied to boundary_threshold
    # Odd, centred base-entropy window. Only A/C/G/T/U count; windows with fewer than
    # (rar_window + 1) // 2 valid bases keep the base threshold.
    rar_window: int = 17
    min_boundary_prob: float = 1e-4  # numeric floor for pooling weights
    upsample_smoothing: bool = True  # boundary-guided smoothing during expansion
    route_dim: int = 0  # projection dim for the boundary router (0 = hidden_size)
    two_stage: bool = False  # Large config: nucleotide -> segment -> region
    # Strand-symmetric router (dynamic mode): the reverse complement is routed with the
    # same weights and each edge's probability is averaged with its mirrored edge, so
    # the segmentation of RC(x) is exactly the mirror of the segmentation of x. Costs
    # one extra embedding, motif-conv, PWM and router pass; the backbone is unchanged.
    rc_symmetric_router: bool = False
    # Gate RC-symmetric routing to DNA rows only, preserving 5'->3' polarity for RNA.
    rc_symmetric_dna_only: bool = False
    # Bidirectional boundary-guided EMA during upsampling (forward + mirrored backward).
    bidirectional_upsample: bool = False
    # Add learned (distance-from-start, distance-from-end) intra-segment offset embeddings
    # before downsampling and after upsampling so chunks preserve nucleotide order.
    intra_segment_pos: bool = False
    max_intra_segment_pos: int = 32


@dataclass
class BackboneConfig:
    """Hybrid BiSSM + periodic compact-local/full attention backbone."""

    hidden_size: int = 256  # h of the backbone (may differ from embedding h0)
    n_blocks: int = 4
    attn_every: int = 4  # every k-th block is attention, the rest are BiMamba/SSM
    # State-space (Mamba) settings for the portable fallback and mamba-ssm.
    ssm_state_dim: int = 16
    ssm_conv_width: int = 4
    ssm_expand: int = 2
    ssm_backend: str = "auto"  # auto | portable | mamba
    # Portable (pure PyTorch) scan: chunked (chunk-parallel recurrence, least memory
    # traffic) | ssd (loop-free SSD-style decay matrices, fewer launches, more traffic).
    ssm_portable_scan: str = "chunked"
    # Attention settings.
    attn_num_heads: int = 4
    attn_window: int = 0  # 0 = full/global; >0 = sliding-window sparse attention
    attn_query_chunk_size: int = 128  # bounds peak local-attention workspace
    rope_theta: float = 10000.0
    # Shared block settings.
    mlp_ratio: float = 2.0  # SwiGLU inner ratio
    dropout: float = 0.1
    norm_eps: float = 1e-5
    norm_type: str = "layernorm"  # layernorm | rmsnorm
    qk_norm: bool = False  # RMSNorm on Q and K before RoPE for fp16/bf16 stability
    layer_scale_init: float = 0.0  # >0 enables per-channel LayerScale on mixer & MLP
    rc_equivariant: bool = False  # reserved; config loader rejects True


@dataclass
class MotifModuleConfig:
    """Interpretable motif bank + optional cross-attention into the backbone."""

    n_filters: int = 64  # K PWM-like filters
    filter_width: int = 15
    use_cross_attention: bool = True
    cross_attn_heads: int = 4
    condition_routing: bool = True  # add projected PWM activations into the boundary router
    segment_context: bool = True  # add segment-pooled PWM activations to each segment
    # How per-segment motif context enters the backbone: "mean" (legacy additive linear
    # projection of mean activations) or "max_mean_film" (bounded FiLM modulation from
    # concatenated log1p(max) and log1p(mean) segment activations).
    segment_context_mode: str = "mean"  # mean | max_mean_film
    # Score PWM filters on both forward and reverse-complement strands for DNA positions
    # (zero extra parameters), keeping forward-only for single-stranded RNA.
    dual_strand_dna: bool = False
    pwm_background: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    pwm_pseudocount: float = 0.01
    # PWM bank initialisation: random (default) or database (filter logits are the log
    # of database PPMs; see helix.model.motif_init). Files are MEME format; an entry
    # may be prefixed "dna:" or "rna:", otherwise ALPHABET= ACGU marks an RNA file.
    # Relative paths resolve against the working directory, then the helix_model root.
    init: str = "random"  # random | database
    init_motif_files: list[str] = field(default_factory=list)
    init_fraction: float = 1.0  # share of the filters primed from the database
    init_trainable: bool = True  # False freezes the filter logits after initialisation
    init_dna_fraction: float = 0.75  # DNA share of the primed filters (rest RNA)
    init_max_per_cluster: int = 2  # cap per TF family / RBP cluster (0 = no cap)
    # Optional TSV files "motif_id<TAB>cluster" (e.g. JASPAR TF families); motifs
    # without an entry fall back to their protein name as the cluster.
    init_cluster_files: list[str] = field(default_factory=list)
    # Column-shuffled PWM control: permutes motif columns per filter after database
    # selection, preserving exact base composition, column IC, and active motif span
    # while destroying biological sequence order.
    init_shuffle_columns: bool = False
    init_shuffle_seed: int = 17

    def __post_init__(self) -> None:
        if self.init not in {"random", "database"}:
            raise ValueError("motif_module.init must be 'random' or 'database'")
        if not 0.0 <= self.init_fraction <= 1.0:
            raise ValueError("motif_module.init_fraction must lie in [0, 1]")
        if not 0.0 <= self.init_dna_fraction <= 1.0:
            raise ValueError("motif_module.init_dna_fraction must lie in [0, 1]")
        if self.init == "database" and not self.init_motif_files:
            raise ValueError("motif_module.init=database needs init_motif_files")


@dataclass
class HeadsConfig:
    """Which output heads are attached and their key dimensions."""

    mlm: bool = True
    autoregressive: bool = False  # swappable causal head for generative use
    projection: bool = True  # contrastive projection head g(.)
    projection_dim: int = 128  # p
    domain_classifier: bool = True  # via gradient-reversal
    n_domains: int = 2
    rna_structure: bool = False  # base-pairing / secondary-structure aux head
    motif_presence: bool = True  # multi-label motif specialisation
    motif_presence_dim: int = 64  # usually == motif_module.n_filters
    sequence_classification: bool = False
    n_classes: int = 2
    token_classification: bool = False
    n_token_classes: int = 2
    regression: bool = False
    regression_dim: int = 1
    pooling: str = "mean"  # mean | cls | max
    dropout: float = 0.1
    # Latent prediction (loss.lambda_jepa): an MLP that maps context states of the
    # masked input to the stop-gradient states of the clean input.
    latent_predictor: bool = False
    # Per-base genomic region teacher (loss.lambda_region): classes of
    # helix.data.regions.REGION_CLASSES; 0 = no head.
    region_classes: int = 0


@dataclass
class ModelConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    motif_conv: MotifConvConfig = field(default_factory=MotifConvConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    motif_module: MotifModuleConfig = field(default_factory=MotifModuleConfig)
    heads: HeadsConfig = field(default_factory=HeadsConfig)
    local_reconstruction_skip: bool = True
    # Post-upsample base-resolution gated U-Net refiner (0 = legacy scalar-gated skip).
    local_refiner_layers: int = 0
    local_refiner_kernel: int = 7


# =================================================================================
# Data
# =================================================================================


@dataclass
class MaskingConfig:
    mlm_probability: float = 0.15
    mean_span_length: float = 3.0  # geometric span length for span masking
    max_span_length: int = 10
    mask_token_prob: float = 0.8  # of masked positions, fraction -> [MASK]
    random_token_prob: float = 0.1  # fraction -> random base
    # remaining fraction -> left unchanged


@dataclass
class AugmentationConfig:
    reverse_complement_prob: float = 0.5
    # Apply reverse-complement augmentation to DNA only, preserving 5'->3' RNA polarity.
    dna_only_reverse_complement: bool = False
    ortholog_positive_prob: float = 0.5
    mutation_prob: float = 0.0  # per-base substitution rate (conservative)
    indel_prob: float = 0.0
    feature_dropout_prob: float = 0.0  # drop aligned-track features


@dataclass
class DataConfig:
    max_length: int = 1024
    min_length: int = 16
    pad_to_multiple: int = 8
    aux_track_dim: int = 0  # synchronized from model.embedding.aux_track_dim
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    length_buckets: list[int] = field(default_factory=lambda: [128, 256, 512, 1024])
    num_workers: int = 0
    pin_memory: bool = False
    include_modalities: list[str] | None = None  # e.g. ["DNA"] for modality ablations
    # Splitting: group key for leakage-safe splits ("chromosome"|"species"|"homology"|None)
    split_group_key: str | None = None
    # Seed for the grouped split only. None falls back to the run seed, so seeded
    # replicate runs would otherwise train and test on different groups.
    split_seed: int | None = None
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    # Optional fixed assignment of group keys to splits, e.g.
    # {train: [homo_sapiens, rnacentral_multi], validation: [...], test: [...]}.
    # Keys are train/validation/test; the remaining groups are split by split_seed.
    split_pin: dict[str, list[str]] | None = None


# =================================================================================
# Losses
# =================================================================================


@dataclass
class LossConfig:
    # Composite weights lambda_1..lambda_6 (+ auxiliary rc/vicreg). MLM has weight 1.
    lambda_mlm: float = 1.0
    lambda_nce: float = 0.1
    lambda_supcon: float = 0.1
    lambda_dom: float = 0.1
    lambda_motif: float = 0.05
    lambda_ratio: float = 0.03
    lambda_struct: float = 0.0
    lambda_rc: float = 0.0
    # Compute RC consistency loss on DNA rows only (single-stranded RNA is directional).
    rc_dna_only: bool = False
    lambda_vicreg: float = 0.0
    # Non-contrastive alternatives to VICReg (LeJEPA-style): SIGReg pushes the raw
    # projector outputs of the batch and its positive view towards N(0, I); the
    # latent-prediction term predicts the clean input's encoder states from the
    # masked input's (needs heads.latent_predictor).
    lambda_sigreg: float = 0.0
    lambda_jepa: float = 0.0
    # Per-base genomic-region teacher on DNA windows annotated with meta["regions"]
    # (needs heads.region_classes); see helix.data.regions.
    lambda_region: float = 0.0
    # Term-specific hyper-parameters.
    nce_temperature: float = 0.1
    supcon_temperature: float = 0.1
    vicreg_sim_coeff: float = 25.0
    vicreg_std_coeff: float = 25.0
    vicreg_cov_coeff: float = 1.0
    # SIGReg (Balestriero & LeCun 2025): random unit directions per step, Epps-Pulley
    # statistic on a one-sided grid t in [0, sigreg_t_max] with sigreg_knots points.
    sigreg_slices: int = 256
    sigreg_knots: int = 17
    sigreg_t_max: float = 3.0
    # Share of the latent-prediction loss on the pooled (global) state; the rest is
    # on the masked positions.
    jepa_global_weight: float = 0.5
    grl_lambda_max: float = 1.0  # peak gradient-reversal strength
    grl_warmup_steps: int = 1000  # steps to anneal GRL strength 0 -> max
    conditional_alignment: bool = True  # class-conditional domain alignment
    # Ratio loss: False (H-Net) treats the hard-boundary fraction F as a constant and
    # sends the gradient through the mean probability G only. True restores the older
    # variant that also back-propagates through F via the straight-through gate.
    ratio_loss_ste_f: bool = False
    # Compute the compression-ratio loss independently on DNA and RNA tokens in each
    # batch (and average over active modalities), preventing DNA and RNA from drifting
    # apart in opposite directions when DNA uses RC-symmetric routing and RNA does not.
    per_modality_ratio_loss: bool = False
    # Weak motif-presence targets (used when curated labels are absent): in each
    # window, the k filters with the highest max activation are "present". 0 means
    # n_filters // 8.
    motif_weak_top_k: int = 0


# =================================================================================
# Curriculum
# =================================================================================


@dataclass
class CurriculumStage:
    name: str = "stage"
    max_length: int = 1024
    steps: int = 1000
    # Multiplicative overrides applied to the base loss weights during this stage.
    # e.g. {"lambda_nce": 0.0} disables InfoNCE while the tokenizer stabilises.
    loss_scales: dict[str, float] = field(default_factory=dict)
    grl_scale: float = 1.0


# =================================================================================
# Training
# =================================================================================


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1e-8
    fused: bool = True  # used only when supported (CUDA); ignored otherwise


@dataclass
class SchedulerConfig:
    name: str = "cosine"  # cosine | linear | constant | wsd
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1
    # name "wsd": continued pre-training with a re-warmed warmup-stable-decay schedule. Steps before
    # restart_step follow the original cosine (warmup_steps, decay to min_lr_ratio at base_total_steps),
    # so a resumed run keeps its logged LR history. From restart_step the multiplier rises linearly from
    # min_lr_ratio to peak_ratio over rewarm_steps, stays at peak_ratio, and decays linearly back to
    # min_lr_ratio over the last decay_steps steps of the run. Unused by the other schedules.
    restart_step: int = 0
    base_total_steps: int = 0
    rewarm_steps: int = 0
    peak_ratio: float = 1.0
    decay_steps: int = 0


@dataclass
class EarlyStoppingConfig:
    enabled: bool = False
    metric: str = "val/loss"
    mode: str = "min"  # min | max
    patience: int = 5


@dataclass
class TrainConfig:
    max_steps: int = 1000
    batch_size: int = 8
    grad_accum_steps: int = 1
    grad_clip: float = 1.0
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    activation_checkpointing: bool = False
    compile: bool = False
    # Encode the batch, its positive view and its reverse complement as one stacked
    # batch: one encoder pass instead of three, with the same per-row outputs (only the
    # dropout draws differ). False runs the passes separately, as before; so does
    # compile (the compiled graph is the main forward).
    fuse_views: bool = True
    log_every: int = 10
    eval_every: int = 200
    # Periodic validation during training: 0 scores the whole validation split; N > 0
    # scores N batches of evenly spaced records (a fixed subset). `helix validate`
    # always scores the whole split.
    val_max_batches: int = 0
    ckpt_every: int = 200
    keep_last_n: int = 3  # checkpoint retention
    nan_guard: bool = True


# =================================================================================
# PEFT / continual learning
# =================================================================================


@dataclass
class PeftConfig:
    mode: str = "isolated"  # isolated | shared | routed
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    # Leaf module names to wrap with LoRA: attention (qkv, proj), MLP (gate/up/down),
    # and SSM (in_proj, out_proj) projections. Matched by exact leaf name.
    target_modules: list[str] = field(
        default_factory=lambda: [
            "qkv", "proj", "gate_proj", "up_proj", "down_proj", "in_proj", "out_proj"
        ]
    )
    orthogonality_lambda: float = 0.1  # O-LoRA
    ewc_lambda: float = 0.0  # diagonal-Fisher EWC
    ewc_fisher_batches: int = 8
    replay_buffer_size: int = 0  # shared-mode reservoir capacity
    replay_batch: int = 0  # shared-mode rehearsal examples per update
    router: str = "known"  # known | learned (mixture-of-LoRA gate)


# =================================================================================
# Evaluation
# =================================================================================


@dataclass
class EvalConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["mcc", "macro_f1", "auroc", "accuracy"]
    )
    pooling: str = "mean"
    probe_max_steps: int = 500
    batch_size: int = 8
    compute_efficiency: bool = True
    # Reverse-complement and random-crop augmentation of downstream training
    # features (probes, LoRA, full fine-tuning, continual tasks). Off by default:
    # RC is not label-preserving for strand-specific tasks.
    train_augmentation: bool = False


# =================================================================================
# Run / top-level
# =================================================================================


@dataclass
class RunConfig:
    output_root: str = "results/runs"
    checkpoint_root: str = "checkpoints"
    run_name: str | None = None  # auto-generated when None
    tensorboard: bool = True
    wandb: bool = False
    wandb_project: str = "helix"


@dataclass
class HelixConfig:
    profile: str = "tiny"
    seed: int = 1337
    device: str = "auto"  # auto | cpu | cuda | mps
    dtype: str = "auto"  # auto | fp32 | bf16 | fp16
    deterministic: bool = True
    run: RunConfig = field(default_factory=RunConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    peft: PeftConfig = field(default_factory=PeftConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    curriculum: list[CurriculumStage] = field(default_factory=list)

    # ---- (de)serialisation ------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HelixConfig:
        return _from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# =================================================================================
# Generic strict dict -> dataclass construction
# =================================================================================


def _from_dict(cls: Any, data: Any) -> Any:
    """Recursively build a (possibly nested) dataclass from a plain dict.

    Strict: unknown keys raise ``ValueError`` so a typo in a YAML profile fails
    loudly instead of being silently ignored. Handles nested dataclasses,
    ``list[Dataclass]`` fields, and ``Optional`` types.
    """
    if not is_dataclass(cls):
        return data
    klass: Any = cls  # avoid mypy narrowing to DataclassInstance for construction
    if data is None:
        return klass()
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping to build {klass.__name__}, got {type(data)}")

    hints = get_type_hints(klass)
    known = {f.name for f in dataclasses.fields(klass)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(
            f"Unknown config key(s) for {klass.__name__}: {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )

    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(klass):
        if f.name not in data:
            continue
        raw = data[f.name]
        kwargs[f.name] = _coerce(hints.get(f.name, f.type), raw)
    return klass(**kwargs)


def _coerce(tp: Any, raw: Any) -> Any:
    """Coerce ``raw`` to the annotated type ``tp`` where it matters (dataclasses/lists)."""
    # Optional[X] / X | None: unwrap to the single non-None arg when unambiguous.
    if _is_union(tp):
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return _coerce(args[0], raw)
        return raw

    if is_dataclass(tp):
        return _from_dict(tp, raw)

    origin = get_origin(tp)
    if origin in (list, tuple) and raw is not None:
        elem_args = get_args(tp)
        elem_tp = elem_args[0] if elem_args else Any
        seq = [_coerce(elem_tp, item) for item in raw]
        return tuple(seq) if origin is tuple else seq

    return raw


def _is_union(tp: Any) -> bool:
    import types
    import typing

    return get_origin(tp) in (typing.Union, types.UnionType)
