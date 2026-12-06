"""The external-baseline model registry.

One :class:`ModelSpec` per ``--model`` name: the exact Hugging Face repository and the
pinned commit it was verified at, how the model is loaded, the tokenizer limits, and the
fine-tune recipe defaults. Revisions are pinned so a baseline run is reproducible even
when the upstream repository (and its ``trust_remote_code`` Python files) moves on.

Recipe defaults follow the model's own published fine-tuning setting where one exists
(DNABERT-2 GUE: 3e-5; HyenaDNA / Caduceus Genomic Benchmarks: 5e-4 to 1e-3). The
effective batch is 32 for every pretrained model (micro-batch x gradient accumulation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MODES = ("full", "lora", "head")

# Hugging Face revisions are 40-hex commit SHAs, queried 2026-10-24.
CODE_REVISIONS = {
    # darlednik/ICML-LDARNet: the repository that defines the LDARNet-2M architecture.
    "ldarnet": "0ab482be955fd3bbfba1e8c5c39535f858a5fa52",
}


@dataclass(frozen=True)
class ModelSpec:
    """Everything the runner needs to know about one baseline model."""

    key: str
    kind: str  # "cnn" | "hf" | "ldarnet" | "helix"
    family: str  # modality of the pretraining corpus: "dna" | "rna" | "joint" | "scratch"
    hf_id: str | None = None
    revision: str | None = None
    loader: str = ""  # how the encoder is obtained: see helix.baselines.hf
    trust_remote_code: bool = False
    # Tokenizer limits. ``max_tokens`` is the model's own maximum input length in tokens
    # (specials included); ``max_nt`` is the centre-crop applied to the nucleotide string
    # before tokenization so that over-long inputs are cropped the same way for every model.
    max_tokens: int = 0
    max_nt: int = 0
    # Fine-tune recipe.
    lr_full: float = 5e-5
    lr_lora: float = 2e-4
    lr_head: float = 1e-3
    batch_size: int = 16
    grad_accum: int = 2
    max_steps: int = 3000
    eval_every: int = 250
    patience: int = 5
    amp: bool = True  # fp16 autocast + GradScaler on CUDA; False = fp32 forward
    lora_targets: tuple[str, ...] = ()
    stack: str = "torch"  # python environment: "torch" | "hf4" (transformers<5) | "hf5" (multimolecule)
    needs_mamba: bool = False  # mamba-ssm CUDA kernels are required
    pip_requires: tuple[str, ...] = ()  # python modules that must import
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.grad_accum

    def lr_for(self, mode: str) -> float:
        return {"full": self.lr_full, "lora": self.lr_lora, "head": self.lr_head}[mode]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CNN = ModelSpec(
    key="cnn",
    kind="cnn",
    family="scratch",
    max_tokens=4096,
    max_nt=4096,
    lr_full=1e-3,
    batch_size=64,
    grad_accum=1,
    max_steps=3000,
    patience=6,
    notes="One-hot CNN trained from scratch; lr and dropout grid selected on validation MCC.",
)

MODELS: dict[str, ModelSpec] = {
    "cnn": CNN,
    "caduceus_ps": ModelSpec(
        key="caduceus_ps",
        kind="hf",
        family="dna",
        hf_id="kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
        stack="hf4",
        revision="d89eeb853136ea64da7feb3d0c8e909771b17ae6",
        loader="caduceus",
        trust_remote_code=True,
        max_tokens=131072,
        max_nt=131070,
        lr_full=2e-4,
        needs_mamba=True,
        pip_requires=("mamba_ssm",),
        # peft wraps in_proj/out_proj, but Mamba's fused kernel reads their ``.weight``
        # directly and bypasses the adapter. The runner verifies that LoRA parameters
        # receive gradients and falls back to ``head`` when they do not.
        lora_targets=("in_proj", "out_proj"),
        notes="RC-equivariant (RCPS) Mamba; both strand halves share one linear head. "
        "Needs a CUDA mamba-ssm build; cannot run on CPU.",
    ),
    "ntv2_50m": ModelSpec(
        key="ntv2_50m",
        kind="hf",
        family="dna",
        hf_id="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        stack="hf4",
        revision="81b29e5786726d891dbf929404ef20adca5b36f1",
        loader="esm_mlm",
        trust_remote_code=True,
        max_tokens=2048,
        max_nt=12282,
        lr_full=5e-5,
        lora_targets=("query", "key", "value"),
        notes="6-mer tokens, rotary ESM encoder. The remote code needs transformers<5.",
    ),
    "dnabert2": ModelSpec(
        key="dnabert2",
        kind="hf",
        family="dna",
        hf_id="zhihan1996/DNABERT-2-117M",
        stack="hf4",
        revision="7bce263b15377fc15361f52cfab88f8b586abda0",
        loader="auto_model",
        trust_remote_code=True,
        max_tokens=512,
        max_nt=2304,
        lr_full=3e-5,
        lora_targets=("Wqkv", "gated_layers", "wo"),
        notes="BPE tokens, ALiBi. Its Triton flash-attention path is disabled so the "
        "standard attention runs on a T4. The remote code needs transformers<5.",
    ),
    "hyenadna_small": ModelSpec(
        key="hyenadna_small",
        kind="hf",
        family="dna",
        hf_id="LongSafari/hyenadna-small-32k-seqlen-hf",
        stack="hf4",
        revision="8fe770c78eb13fe33bf81501612faeddf4d6f331",
        loader="hyena",
        trust_remote_code=True,
        max_tokens=32770,
        max_nt=32768,
        lr_full=5e-4,
        amp=False,  # cuFFT half precision needs power-of-two sizes; 3 M parameters, fp32 is cheap
        lora_targets=("in_proj", "out_proj"),
        notes="Pure PyTorch Hyena (FFT convolution); runs on CPU.",
    ),
    "ldarnet_2m": ModelSpec(
        key="ldarnet_2m",
        kind="ldarnet",
        family="dna",
        hf_id="darlednik/LDARNet-2M",
        revision="efbdfa8c623e96d22958c1c04da0387d29aff69d",
        loader="ldarnet",
        trust_remote_code=False,
        max_tokens=16384,
        max_nt=16384,
        lr_full=5e-4,
        amp=False,  # fp32: the Mamba-2 Triton kernels are least risky in fp32 on sm_75; 2 M parameters
        needs_mamba=True,
        pip_requires=("mamba_ssm", "einops", "optree"),
        lora_targets=("Wqkv",),  # the local-attention projection; Mamba-2 layers bypass adapters
        notes="H-Net style dynamic-chunking MLM (BiMamba-2 + local attention). The checkpoint "
        "is a bare .pt; the architecture comes from github.com/darlednik/ICML-LDARNet, which "
        "needs flash-attn (not supported on a T4: replaced by a torch shim) and mamba-ssm.",
        extra={"code_repo": "https://github.com/darlednik/ICML-LDARNet",
               "code_revision": CODE_REVISIONS["ldarnet"],
               "checkpoint_file": "model_ckpt_2m.pt"},
    ),
    "rinalmo_micro": ModelSpec(
        key="rinalmo_micro",
        kind="hf",
        family="rna",
        hf_id="multimolecule/rinalmo-micro",
        stack="hf5",
        revision="ad782877b5a334ebf7b6b9854a76837fabb25deb",
        loader="multimolecule",
        max_tokens=1024,
        max_nt=1022,
        lr_full=5e-5,
        lora_targets=("query", "key", "value"),
        pip_requires=("multimolecule",),
        notes="RNA, nucleotide tokens, rotary. Loaded through the multimolecule package.",
    ),
    "rnafm": ModelSpec(
        key="rnafm",
        kind="hf",
        family="rna",
        hf_id="multimolecule/rnafm",
        stack="hf5",
        revision="7d6e73ad3b48e042b378f9a788a56ccb4d573a27",
        loader="multimolecule",
        max_tokens=1024,
        max_nt=1022,
        lr_full=3e-5,
        lora_targets=("query", "key", "value"),
        pip_requires=("multimolecule",),
        notes="RNA-FM, nucleotide tokens. Loaded through the multimolecule package.",
    ),
}


# HELIX itself, fine-tuned by this runner with the baselines' protocol (the matched comparison).
# The weights are the T4 ablation pre-training runs (t4_ablation, 6000 steps, max_length 1024),
# found by run name under $HELIX_CHECKPOINTS (helix.baselines.helix_ckpt). lr 1e-4 is HELIX's own
# full fine-tune default (helix.eval.finetune.full_finetune), fixed before any of these runs.
def _helix_spec(
    key: str,
    run: str,
    notes: str,
    tag: str = "best",
    *,
    max_tokens: int = 1024,
    max_nt: int = 1022,
    batch_size: int = 16,
    grad_accum: int = 2,
    needs_mamba: bool = True,
    extra: dict[str, Any] | None = None,
) -> ModelSpec:
    merged_extra: dict[str, Any] = {"checkpoint_run": run, "checkpoint_tag": tag}
    if extra:
        merged_extra.update(extra)
    return ModelSpec(
        key=key,
        kind="helix",
        family="joint",
        loader="helix",
        stack="torch",
        max_tokens=max_tokens,
        max_nt=max_nt,
        lr_full=1e-4,
        batch_size=batch_size,
        grad_accum=grad_accum,
        needs_mamba=needs_mamba,
        pip_requires=("mamba_ssm",) if needs_mamba else (),
        notes=notes,
        extra=merged_extra,
    )


MODELS["helix_t4"] = _helix_spec(
    "helix_t4", "t4_ablation-ablation-full-seed0",
    "HELIX, T4 ablation 'full' pre-training (seed 0), best.pt.")
MODELS["helix_t4_novicreg"] = _helix_spec(
    "helix_t4_novicreg", "t4_ablation-ablation-no_vicreg-seed0",
    "HELIX, T4 ablation 'no_vicreg' pre-training (seed 0), best.pt.")
# The final model (Colab G4, config g4_final: width 384, 10 blocks, 22.9 M parameters, VICReg off,
# planned 41,000 steps with 4096 tokens from step 38,950; stopped at 40,000 when Colab ended the VM);
# the weights-only export of best.pt (step 40,000, best val at 39,999; sha256 c2d2a75a9e94).
# max_nt stays 1022 (min with max_length - 2), the panel crop of every model here.
MODELS["helix_g4_final"] = _helix_spec(
    "helix_g4_final", "helix-final-seed0",
    "HELIX final pre-training (Colab G4, g4_final, seed 0), best.pt (weights-only export).")
# Phase 2 (docs/PHASE2_PREREG.md): continued pre-training of helix-final-seed0 from step 40,000 to 74,000
# (re-warmed WSD LR, collaborator's Colab G4, 2026-11-08). Its best.pt never changed (no val total below
# phase 1's 1.3791), so the phase-2 model is the weights-only export of the final checkpoint (step 74,000,
# val total 1.3798; prereg deviation 3), renamed helix-final-seed0-p2__final.pt (sha256 54a701ca9ff0).
MODELS["helix_g4_p2"] = _helix_spec(
    "helix_g4_p2", "helix-final-seed0-p2",
    "HELIX phase 2 (continued pre-training to step 74,000; Colab G4, seed 0), "
    "final.pt (weights-only export).",
    tag="final")
# HELIX-v2 Wave 1 (T4 ablation, 6000 steps, seed 0; 2026-11-28): the three v2_full variants, for the
# Gate 1 fp16 fine-tune stability check (RMSNorm + QK-Norm + LayerScale vs the v1 divergence at lr 1e-3).
# Weights-only exports of best.pt (optimizer, scheduler, scaler, stream and RNG state dropped).
# v2_full_attn has attn_every 1 (no Mamba block); it still runs in the mamba environment group.
MODELS["helix_t4_v2"] = _helix_spec(
    "helix_t4_v2", "t4_ablation-ablation-v2_full-seed0",
    "HELIX-v2, T4 ablation 'v2_full' pre-training (hybrid, SIGReg; seed 0), best.pt (weights-only export).")
MODELS["helix_t4_v2_attn"] = _helix_spec(
    "helix_t4_v2_attn", "t4_ablation-ablation-v2_full_attn-seed0",
    "HELIX-v2, T4 ablation 'v2_full_attn' pre-training (attention only; seed 0), best.pt "
    "(weights-only export).")
MODELS["helix_t4_v2_jepa"] = _helix_spec(
    "helix_t4_v2_jepa", "t4_ablation-ablation-v2_full_jepa-seed0",
    "HELIX-v2, T4 ablation 'v2_full_jepa' pre-training (hybrid, SIGReg + JEPA; seed 0), best.pt "
    "(weights-only export).")
# HELIX-v2 flagship pre-training (Colab A100 40GB across two accounts via WSD continuation, config
# g4_helix_final_jepa: width 512, 12 blocks [8 BiMamba + 4 attention, window 256], 47.92 M parameters,
# dynamic chunking cr=4.0 with per-modality ratio loss & DNA-only RC router, 256 JASPAR+Ray2013 PWMs,
# lambda_sigreg=0.0, lambda_jepa=0.1; 65,000 steps / 2.78 B nucleotides with final 5% at 4,096 bp).
# Primary preregistered deliverable: final.pt (step 65,000, sha256 59c627d1a1c6). Check: best.pt
# (best val 1.3657 at step 64,999, sha256 b8c3463d9386).
MODELS["helix_final"] = _helix_spec(
    "helix_final", "helix-final-v2c-jepa-seed0",
    "HELIX-v2 flagship pre-training (Colab A100, g4_helix_final_jepa, 47.92 M params, 65k steps, seed 0), "
    "final.pt (weights-only export).",
    tag="final")
MODELS["helix_final_best"] = _helix_spec(
    "helix_final_best", "helix-final-v2c-jepa-seed0",
    "HELIX-v2 flagship pre-training (Colab A100, g4_helix_final_jepa, 47.92 M params, best @ 64,999, "
    "seed 0), best.pt (weights-only export).",
    tag="best")
MODELS["helix_final_r1p5"] = _helix_spec(
    "helix_final_r1p5", "helix-final-v2c-jepa-seed0",
    "HELIX-v2 flagship pre-training (final.pt) with resolution-adaptive target_ratio_override=1.5.",
    tag="final",
    batch_size=8,
    grad_accum=4,
    extra={"target_ratio_override": 1.5})

def get_spec(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown baseline model {key!r}; expected one of {sorted(MODELS)}") from None
