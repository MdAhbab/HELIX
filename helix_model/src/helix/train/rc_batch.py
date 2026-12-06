"""Batched reverse-complement of a collated batch, for the RC-consistency loss.

Reverse-complements the base region of each sequence: every valid position except a
leading ``[CLS]`` and a trailing ``[SEP]``, so a row that has lost its ``[SEP]`` still
has its last base flipped. Specials and padding stay in place. The per-modality
complement (DNA or RNA) comes from a lookup table, and the strand marker of those
positions is flipped (``+`` <-> ``-``, unknown stays unknown, as in the dataset's RC
augmentation). Everything is a gather plus table lookups on the batch's device, so
no host round trip is needed; only invoked when ``lambda_rc > 0``. The gather itself
lives in :func:`helix.model.rc.reverse_complement_view`, which the strand-symmetric
router shares.
"""

from __future__ import annotations

import torch

from helix.model.rc import complement_table, reverse_complement_view, strand_flip_table

# Row 0: DNA complement, row 1: RNA complement; specials map to themselves.
_COMPLEMENT = complement_table()
# FORWARD <-> REVERSE; UNKNOWN unchanged.
_STRAND_FLIP = strand_flip_table()


def reverse_complement_batch(batch: dict, device: torch.device) -> dict:
    modality = batch.get("modality")
    strand = batch.get("strand")
    aux_tracks = batch.get("aux_tracks")
    view = reverse_complement_view(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        modality.to(device) if modality is not None else None,
        strand.to(device) if strand is not None else None,
        aux_tracks.to(device) if aux_tracks is not None else None,
        complement=_COMPLEMENT.to(device),
        strand_flip=_STRAND_FLIP.to(device),
    )
    return {
        "input_ids": view.input_ids,
        "attention_mask": view.attention_mask,
        "modality": view.modality,
        "strand": view.strand,
        "aux_tracks": view.aux_tracks,
    }
