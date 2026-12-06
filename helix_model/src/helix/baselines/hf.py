"""Hugging Face encoders as fine-tunable linear-head sequence classifiers.

Every pretrained baseline is the model's own encoder (its own tokenizer, its own maximum
length) followed by masked mean pooling and one linear layer. Three modes:

``full``  every encoder weight is trained;
``lora``  rank-8 LoRA adapters on the attention / projection layers (peft), encoder frozen;
``head``  the encoder is frozen and only the linear head is trained (a linear probe).

``lora`` degrades to ``head`` when peft is not installed or the adapters would be inert
(Mamba's fused kernel reads ``in_proj.weight`` directly, which bypasses an adapter).

Optional dependencies (transformers, peft, multimolecule, mamba-ssm) are imported inside
the functions that need them, so importing this module needs only torch.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from helix.baselines.data import prep_sequence
from helix.baselines.registry import ModelSpec

LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
HEAD_DROPOUT = 0.1


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# DNABERT-2 ships a Triton flash-attention kernel (flash_attn_triton.py) that its remote code
# imports inside try/except ImportError and otherwise uses for attention. The kernel does not
# compile on a T4 with current Triton, and transformers' import check rejects the file when
# triton is missing. The standard workaround is to take Triton out of the picture; here the
# kernel file of a pinned local snapshot is replaced by a stub that raises ImportError, which
# makes the model use plain PyTorch attention.
TRITON_STUB = (
    "# Replaced by helix.baselines: makes DNABERT-2 use its PyTorch attention path.\n"
    'raise ImportError("Triton flash attention disabled by helix.baselines")\n'
)


def cache_root() -> Path:
    return Path(os.environ.get("HELIX_BASELINE_CACHE", Path.home() / ".cache" / "helix_baselines"))


def prepare_local_repo(spec: ModelSpec, patches: dict[str, str]) -> str:
    """Download ``spec``'s pinned snapshot to a local directory and overwrite ``patches``."""
    from huggingface_hub import snapshot_download

    assert spec.hf_id is not None
    root = cache_root() / spec.hf_id.replace("/", "__") / str(spec.revision)[:12]
    snapshot_download(spec.hf_id, revision=spec.revision, local_dir=str(root))
    for name, text in patches.items():
        (root / name).write_text(text, encoding="utf-8")
    return str(root)


def last_hidden_state(output: Any) -> torch.Tensor:
    """The (B, L, H) final hidden states of whatever an encoder returned."""
    if isinstance(output, torch.Tensor):
        return output
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is not None:
        return hidden
    first = output[0]
    if isinstance(first, (list, tuple)):
        first = first[-1]
    return first


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(torch.float32)
    return (hidden.float() * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class HFCollator:
    """Strings to ``{"input_ids", "attention_mask"}`` with the model's own tokenizer.

    Inputs are centre-cropped to ``spec.max_nt`` bases first (the same rule for every
    model), then tokenized with truncation at ``spec.max_tokens`` as a backstop. Tokenizers
    that return no attention mask (the character tokenizers) get ``ids != pad``.
    """

    def __init__(self, tokenizer: Any, spec: ModelSpec, alphabet: str):
        self.tokenizer = tokenizer
        self.spec = spec
        self.alphabet = alphabet
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def length(self, sequence: str) -> int:
        return min(len("".join(sequence.split())), self.spec.max_nt)

    def __call__(self, sequences: Sequence[str]) -> dict[str, torch.Tensor]:
        texts = [prep_sequence(s, self.alphabet, self.spec.max_nt) for s in sequences]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.spec.max_tokens, return_tensors="pt"
        )
        ids = encoded["input_ids"]
        mask = encoded.get("attention_mask") if hasattr(encoded, "get") else None
        if mask is None:
            mask = (ids != self.pad_id).long()
        return {"input_ids": ids, "attention_mask": mask}


class SequenceClassifier(nn.Module):
    """Encoder, masked mean pooling, dropout, one linear layer.

    ``kind`` selects how the encoder is called: the character models (``hyena``,
    ``caduceus``) take no attention mask, the BERT-like ones do. ``rcps`` marks Caduceus-PS,
    whose output has two channel halves (the sequence and its reverse complement); the two
    halves are pooled separately and share the linear head, and the logits are averaged,
    which is what the model's own ``CaduceusForSequenceClassification`` does.
    """

    def __init__(
        self,
        encoder: nn.Module,
        kind: str,
        hidden: int,
        n_classes: int,
        *,
        rcps: bool = False,
        dropout: float = HEAD_DROPOUT,
        encoder_grad: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.kind = kind
        self.hidden = hidden
        self.rcps = rcps
        self.encoder_grad = encoder_grad
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    def train(self, mode: bool = True) -> SequenceClassifier:
        super().train(mode)
        if not self.encoder_grad:
            self.encoder.eval()
        return self

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.kind in {"hyena", "caduceus"}:
            out = self.encoder(input_ids=input_ids)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return last_hidden_state(out)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with contextlib.nullcontext() if self.encoder_grad else torch.no_grad():
            hidden = self.encode(input_ids, attention_mask)
        if self.rcps:
            half = hidden.shape[-1] // 2
            forward_half = hidden[..., :half]
            rc_half = torch.flip(hidden[..., half:], dims=[1, 2])
            logits = (
                self.head(self.drop(masked_mean(forward_half, attention_mask)))
                + self.head(self.drop(masked_mean(rc_half, attention_mask)))
            ) / 2
            return logits
        return self.head(self.drop(masked_mean(hidden, attention_mask)))


@dataclass
class LoadedEncoder:
    encoder: nn.Module
    tokenizer: Any
    kind: str
    rcps: bool = False


def _auto_classes():
    try:
        from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The pretrained baselines need the `baselines` extra: "
            "pip install -e 'helix_model[baselines]' (transformers>=4.44,<5, peft)"
        ) from exc
    return AutoModel, AutoModelForMaskedLM, AutoTokenizer


# Weights a checkpoint may lack: the classifier pools hidden states itself (masked_mean), so the
# encoders' own pooler is never used. Any other missing weight would sit at its random init.
ALLOWED_MISSING = ("pooler.",)


def from_pretrained_checked(cls, name: str | None, key: str, **kwargs):
    """``cls.from_pretrained`` that refuses weights left at their random initialisation.

    transformers only warns about missing checkpoint weights. A mismatch of this kind once left
    17 Caduceus norm weights untrained without an error (another project; MLM accuracy 0.20
    instead of 0.60), so here any missing weight outside ALLOWED_MISSING stops the load.
    """
    if name is None:
        raise ValueError(f"{key}: no hf_id / local path to load")
    model, info = cls.from_pretrained(name, output_loading_info=True, **kwargs)
    missing = [k for k in info.get("missing_keys") or [] if not any(a in k for a in ALLOWED_MISSING)]
    if missing:
        raise RuntimeError(f"{key}: {len(missing)} weight(s) missing from the checkpoint would stay at "
                           f"their random init: {sorted(missing)[:8]}")
    return model


def load_encoder(spec: ModelSpec) -> LoadedEncoder:
    """Load the pretrained encoder and tokenizer of ``spec`` at its pinned revision."""
    AutoModel, AutoModelForMaskedLM, AutoTokenizer = _auto_classes()
    common: dict[str, Any] = {"revision": spec.revision}
    if spec.trust_remote_code:
        common["trust_remote_code"] = True
    if spec.loader == "multimolecule":
        if not module_available("multimolecule"):
            raise ImportError("rinalmo_micro / rnafm need `pip install multimolecule`")
        import multimolecule  # noqa: F401  (registers the model types with transformers)
    tokenizer = None if spec.loader == "auto_model" else AutoTokenizer.from_pretrained(spec.hf_id, **common)
    if spec.loader == "esm_mlm":
        model = from_pretrained_checked(AutoModelForMaskedLM, spec.hf_id, spec.key, **common)
        return LoadedEncoder(model.esm, tokenizer, "esm_mlm")
    if spec.loader == "auto_model":
        # DNABERT-2: load a local snapshot whose Triton kernel is stubbed out.
        local = prepare_local_repo(spec, {"flash_attn_triton.py": TRITON_STUB})
        local_common = {k: v for k, v in common.items() if k != "revision"}
        tokenizer = AutoTokenizer.from_pretrained(local, **local_common)
        model = from_pretrained_checked(AutoModel, local, spec.key, **local_common)
        module = sys.modules.get(type(model).__module__)
        if module is not None and getattr(module, "flash_attn_qkvpacked_func", None) is not None:
            vars(module)["flash_attn_qkvpacked_func"] = None  # belt and braces
        return LoadedEncoder(model, tokenizer, "auto_model")
    if spec.loader == "hyena":
        model = from_pretrained_checked(AutoModel, spec.hf_id, spec.key, **common)
        return LoadedEncoder(model, tokenizer, "hyena")
    if spec.loader == "caduceus":
        model = from_pretrained_checked(AutoModel, spec.hf_id, spec.key, **common)
        return LoadedEncoder(model, tokenizer, "caduceus", rcps=bool(getattr(model.config, "rcps", False)))
    if spec.loader == "multimolecule":
        model = from_pretrained_checked(AutoModel, spec.hf_id, spec.key, **common)
        return LoadedEncoder(model, tokenizer, "multimolecule")
    raise ValueError(f"{spec.key}: unknown loader {spec.loader!r}")


def apply_lora(encoder: nn.Module, targets: Sequence[str]) -> int:
    """Inject LoRA adapters into ``encoder`` in place; freeze everything else.

    Returns the number of trainable adapter parameters. Raises when no module matched.
    """
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=list(targets), bias="none",
    )
    inject_adapter_in_model(config, encoder)
    count = 0
    for name, parameter in encoder.named_parameters():
        parameter.requires_grad = "lora_" in name
        count += parameter.numel() if parameter.requires_grad else 0
    if count == 0:
        raise ValueError(f"LoRA targets {list(targets)} matched no module of the encoder")
    return count


def freeze(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def adapters_are_live(model: nn.Module, batch: dict[str, torch.Tensor]) -> bool:
    """True when one backward pass gives the LoRA ``B`` matrices a non-zero gradient.

    ``B`` starts at zero, so a live adapter gets a gradient on ``B`` (the gradient on ``A``
    is zero at initialisation). An adapter whose layer is bypassed (a fused kernel reading
    ``.weight``) gets none.
    """
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(**batch)
    logits.float().sum().backward()
    live = any(
        p.grad is not None and bool(p.grad.abs().sum() > 0)
        for name, p in model.named_parameters()
        if "lora_B" in name
    )
    model.zero_grad(set_to_none=True)
    return live


def probe_hidden_size(loaded: LoadedEncoder, collate, device: torch.device | str | None = None) -> int:
    """Width of the encoder output, measured on a tiny batch (and halved for RCPS).

    Runs on ``device``: the Mamba encoders (Caduceus, LDARNet) use Triton kernels that reject
    CPU tensors ("Pointer argument (at 0) cannot be accessed from Triton", ext b03 v1).
    """
    batch = collate(["ACGTACGTACGTACGTACGT", "ACGTACGTACGT"])
    if device is not None:
        loaded.encoder.to(device)
        batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        encoder = loaded.encoder.eval()
        if loaded.kind in {"hyena", "caduceus"}:
            out = encoder(input_ids=batch["input_ids"])
        else:
            out = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    width = int(last_hidden_state(out).shape[-1])
    return width // 2 if loaded.rcps else width
