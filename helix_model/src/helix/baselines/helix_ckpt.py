"""HELIX itself as a model of the external-baseline runner (the matched fine-tuning comparison).

A HELIX pre-training checkpoint (``<run>/best.pt``, written by ``helix train``) is rebuilt from
the config saved inside it and loaded strictly, so no weight is left at its random init. The
runner then fine-tunes it with exactly the protocol of every other baseline: the same train loop,
recipe fields, early stopping on validation MCC, masked-mean pooling of the final hidden states,
dropout and one linear head, and the same centre crop (:func:`helix.baselines.data.prep_sequence`).

Inputs follow HELIX's pre-training convention: ``[CLS] bases [SEP]`` over HELIX's base vocabulary,
a per-position modality track (the task's modality) and a strand track (the task's strand,
"unknown" for strand-less tasks), zero-padded like :class:`helix.data.collate.Collator`. RNA tasks
are written with U, as in the pre-training corpus (``scripts/prepare_joint_corpus.py`` maps T to U
for RNA sources); several evaluation files store RNA with T.

The checkpoint is looked up by run name under ``$HELIX_CHECKPOINTS`` (else ``/kaggle/input``), as
``<run>/<tag>.pt`` or ``<run>__<tag>.pt``.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from helix.baselines.data import TaskData, prep_sequence
from helix.baselines.hf import LoadedEncoder
from helix.baselines.registry import ModelSpec
from helix.data.encoding import encode_sequence
from helix.vocab import CLS_ID, PAD_ID, SEP_ID, Modality, Strand

DEFAULT_ROOTS = ("/kaggle/input",)


def find_checkpoint(run: str, tag: str = "best", roots: Sequence[str | Path] | None = None) -> Path:
    """The ``<tag>.pt`` of pre-training run ``run`` under the first root that holds it."""
    if roots is None:
        env = os.environ.get("HELIX_CHECKPOINTS")
        roots = [env] if env else list(DEFAULT_ROOTS)
    names = (f"{run}/{tag}.pt", f"{run}__{tag}.pt")
    for root in roots:
        base = Path(root)
        if not base.exists():
            continue
        for name in names:
            direct = base / name
            if direct.is_file():
                return direct
        for name in names:
            found = sorted(p for p in base.rglob(Path(name).name) if p.as_posix().endswith(name))
            if found:
                return found[0]
    raise FileNotFoundError(f"HELIX checkpoint {names} not found under {list(roots)} (set HELIX_CHECKPOINTS)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class HelixCollator:
    """Strings to ``{"input_ids", "attention_mask"}`` in HELIX's vocabulary, with [CLS]/[SEP]."""

    def __init__(self, max_nt: int, alphabet: str, pad_to_multiple: int = 1):
        self.max_nt = max_nt
        self.alphabet = alphabet
        self.pad_to_multiple = max(1, int(pad_to_multiple))

    def length(self, sequence: str) -> int:
        return min(len("".join(sequence.split())), self.max_nt)

    def __call__(self, sequences: Sequence[str]) -> dict[str, torch.Tensor]:
        arrays = []
        for sequence in sequences:
            base = encode_sequence(prep_sequence(sequence, self.alphabet, self.max_nt))
            arrays.append(np.concatenate([[CLS_ID], base, [SEP_ID]]).astype(np.int64))
        width = max(len(a) for a in arrays)
        width = -(-width // self.pad_to_multiple) * self.pad_to_multiple
        ids = torch.full((len(arrays), width), PAD_ID, dtype=torch.long)
        for row, array in enumerate(arrays):
            ids[row, : len(array)] = torch.from_numpy(array)
        return {"input_ids": ids, "attention_mask": ids.ne(PAD_ID).long()}


class HelixEncoder(nn.Module):
    """``HelixModel`` called the way the runner calls every encoder: (input_ids, attention_mask).

    Returns the (B, L, H) hidden states at base resolution (after the dynamic-chunking
    reconstruction), zero at padding. The modality and strand tracks are the task's.
    """

    def __init__(self, model: nn.Module, modality: int, strand: int):
        super().__init__()
        self.model = model
        self.modality = int(modality)
        self.strand = int(strand)
        self.checkpoint_info: dict[str, Any] = {}

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.bool()
        zeros = torch.zeros_like(input_ids)
        modality = torch.where(mask, torch.full_like(input_ids, self.modality), zeros)
        strand = torch.where(mask, torch.full_like(input_ids, self.strand), zeros)
        return self.model._encode(input_ids, mask, modality, strand, None)["hidden"]


def task_strand(task: TaskData) -> int:
    """The most common strand id among the task's training records."""
    counts = Counter(Strand.from_str(record.strand) for record in task.train)
    return counts.most_common(1)[0][0] if counts else Strand.UNKNOWN


def load_helix(spec: ModelSpec, task: TaskData) -> tuple[LoadedEncoder, HelixCollator]:
    """Rebuild a HELIX checkpoint (strict load) and return it with its collator."""
    from helix.build import build_model
    from helix.config.schema import HelixConfig
    from helix.utils.env import has_mamba_ssm

    run = spec.extra.get("checkpoint_run", spec.key)
    tag = spec.extra.get("checkpoint_tag", "best")
    explicit_path = spec.extra.get("checkpoint_path")
    path = Path(explicit_path) if explicit_path else find_checkpoint(run, tag)
    # Our own checkpoint (a private dataset): weights_only=False restores its plain-dict config
    # and RNG state, as CheckpointManager.load_payload does.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = HelixConfig.from_dict(payload["config"])
    backend = cfg.model.backbone.ssm_backend
    notes = []
    if backend == "mamba" and not (torch.cuda.is_available() and has_mamba_ssm()):
        # Only a local CPU test gets here: on Kaggle the job needs mamba-ssm (spec.needs_mamba)
        # and is skipped without it. The portable scan computes the same function.
        cfg.model.backbone.ssm_backend = "portable"
        notes.append("ssm_backend mamba unavailable here: portable scan")
    model = build_model(cfg, initialize_motifs=False)
    model.load_state_dict(payload["model"], strict=True)
    ratio_override = spec.extra.get("target_ratio_override")
    if ratio_override is not None:
        model.tokenizer.target_ratio_override = float(ratio_override)
        notes.append(f"target_ratio_override={float(ratio_override):g}")
    freeze_router = bool(spec.extra.get("freeze_router", False))
    if freeze_router:
        for param in (model.tokenizer.w_q.parameters(), model.tokenizer.w_k.parameters()):
            for tensor in param:
                tensor.requires_grad_(False)
        notes.append("freeze_router=True")
    if spec.extra.get("gradient_checkpointing"):
        model.set_gradient_checkpointing(True)
        notes.append("gradient_checkpointing=True")
    alphabet = "RNA" if task.modality.upper() == "RNA" else "DNA"
    if spec.max_nt and spec.extra.get("allow_length_extrapolation"):
        max_nt = int(spec.max_nt)
        if max_nt > cfg.data.max_length - 2:
            notes.append(f"length_extrapolation: max_nt={max_nt} > pretrain={cfg.data.max_length - 2}")
    else:
        max_nt = min(spec.max_nt, cfg.data.max_length - 2) if spec.max_nt else cfg.data.max_length - 2
    encoder = HelixEncoder(model, Modality.from_str(task.modality), task_strand(task))
    encoder.checkpoint_info = {
        "run": run, "tag": tag, "file": path.name, "sha256": sha256_file(path),
        "step": (payload.get("train_state") or {}).get("step"), "helix_version": payload.get("helix_version"),
        "ssm_backend": cfg.model.backbone.ssm_backend, "max_length": cfg.data.max_length,
        "effective_max_nt": max_nt,
        "target_ratio_override": model.tokenizer.target_ratio_override,
        "freeze_router": freeze_router,
        "alphabet": alphabet, "modality_id": encoder.modality, "strand_id": encoder.strand, "notes": notes,
    }
    collate = HelixCollator(max_nt, alphabet, cfg.data.pad_to_multiple)
    return LoadedEncoder(encoder, None, "helix"), collate
