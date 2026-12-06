"""Batch collation: pad variable-length examples and assemble tensor batches.

The collate never assumes optional keys are present (motif labels, positive views),
so the same collator serves pre-training, probing and fine-tuning. Padding length is
rounded up to ``pad_to_multiple`` which helps tensor-core / SSM kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from helix.data.masking import IGNORE_INDEX
from helix.vocab import PAD_ID


def _round_up(x: int, multiple: int) -> int:
    if multiple <= 1:
        return x
    return ((x + multiple - 1) // multiple) * multiple


def _pad_stack(
    arrays: list[np.ndarray], pad_value: int, to_multiple: int
) -> torch.Tensor:
    lengths = [a.shape[0] for a in arrays]
    max_len = _round_up(max(lengths), to_multiple)
    out = np.full((len(arrays), max_len), pad_value, dtype=np.int64)
    for i, a in enumerate(arrays):
        out[i, : a.shape[0]] = a
    return torch.from_numpy(out)


def _pad_stack_features(
    arrays: list[np.ndarray], to_multiple: int
) -> torch.Tensor:
    lengths = [a.shape[0] for a in arrays]
    max_len = _round_up(max(lengths), to_multiple)
    width = max(a.shape[1] for a in arrays)
    out = np.zeros((len(arrays), max_len, width), dtype=np.float32)
    for i, array in enumerate(arrays):
        out[i, : array.shape[0], : array.shape[1]] = array
    return torch.from_numpy(out)


class Collator:
    def __init__(self, pad_to_multiple: int = 8):
        self.pad_to_multiple = pad_to_multiple

    def __call__(self, batch: list[dict]) -> dict[str, Any]:
        m = self.pad_to_multiple
        input_ids = _pad_stack([b["input_ids"] for b in batch], PAD_ID, m)
        attention_mask = input_ids.ne(PAD_ID)
        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": _pad_stack([b["labels"] for b in batch], IGNORE_INDEX, m),
            "modality": _pad_stack([b["modality"] for b in batch], 0, m),
            "strand": _pad_stack([b["strand"] for b in batch], 0, m),
            "domain": torch.tensor([b["domain"] for b in batch], dtype=torch.long),
            "function": torch.tensor([b["function"] for b in batch], dtype=torch.long),
            "has_function": torch.tensor(
                [b["has_function"] for b in batch], dtype=torch.bool
            ),
            "record_ids": [b.get("record_id", f"idx{i}") for i, b in enumerate(batch)],
            "source_splits": [b.get("source_split") for b in batch],
            "ortholog_groups": [b.get("ortholog_group") for b in batch],
            "metadata": [b.get("metadata", {}) for b in batch],
        }

        if any("motif_labels" in b for b in batch):
            width = max(
                b["motif_labels"].shape[0] for b in batch if "motif_labels" in b
            )
            out["motif_labels"] = torch.from_numpy(
                np.stack(
                    [
                        b.get("motif_labels", np.zeros(width, dtype=np.float32))
                        for b in batch
                    ]
                )
            ).float()
            out["has_motif_labels"] = torch.tensor(
                ["motif_labels" in b for b in batch], dtype=torch.bool
            )

        if any("structure" in b for b in batch):
            structures = [
                b.get(
                    "structure",
                    np.full(len(b["input_ids"]), IGNORE_INDEX, dtype=np.int64),
                )
                for b in batch
            ]
            out["structure"] = _pad_stack(structures, IGNORE_INDEX, m)

        if any("regions" in b for b in batch):
            regions = [
                b.get("regions", np.full(len(b["input_ids"]), IGNORE_INDEX, dtype=np.int64))
                for b in batch
            ]
            out["regions"] = _pad_stack(regions, IGNORE_INDEX, m)

        if any("aux_tracks" in b for b in batch):
            width = max(
                b["aux_tracks"].shape[1] for b in batch if "aux_tracks" in b
            )
            aux = [
                b.get(
                    "aux_tracks",
                    np.zeros((len(b["input_ids"]), width), dtype=np.float32),
                )
                for b in batch
            ]
            out["aux_tracks"] = _pad_stack_features(aux, m)

        if all("pos_input_ids" in b for b in batch):
            pos_ids = _pad_stack([b["pos_input_ids"] for b in batch], PAD_ID, m)
            out["pos_input_ids"] = pos_ids
            out["pos_attention_mask"] = pos_ids.ne(PAD_ID)
            out["pos_modality"] = _pad_stack([b["pos_modality"] for b in batch], 0, m)
            out["pos_strand"] = _pad_stack([b["pos_strand"] for b in batch], 0, m)
            out["positive_kinds"] = [
                b.get("positive_kind", "augmentation") for b in batch
            ]
            out["positive_record_ids"] = [
                b.get("positive_record_id") for b in batch
            ]
            if any("pos_aux_tracks" in b for b in batch):
                width = max(
                    b["pos_aux_tracks"].shape[1]
                    for b in batch
                    if "pos_aux_tracks" in b
                )
                pos_aux = [
                    b.get(
                        "pos_aux_tracks",
                        np.zeros((len(b["pos_input_ids"]), width), dtype=np.float32),
                    )
                    for b in batch
                ]
                out["pos_aux_tracks"] = _pad_stack_features(pos_aux, m)

        return out
