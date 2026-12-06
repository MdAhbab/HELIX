"""Reverse complement of collated token batches, on the batch's device.

The base region of each row is every valid position except a leading ``[CLS]`` and a
trailing ``[SEP]``, so a row that has lost its ``[SEP]`` still has its last base
flipped. Specials and padding stay in place. The per-modality complement (DNA or RNA)
comes from a lookup table and the strand marker is flipped (``+`` <-> ``-``, unknown
stays unknown). Everything is a gather plus table lookups, with no host round trip.

The view also carries the **edge mirror map** used by the strand-symmetric router.
Edge ``t`` is the gap between positions ``t - 1`` and ``t``; ``p_t`` is the
probability that position ``t`` opens a segment. With a base region ``[s, e)``
(``s = 1`` after ``[CLS]``, ``e`` the exclusive end), position ``t`` of the region
maps to ``s + e - 1 - t``. The gap between ``t - 1`` and ``t`` therefore maps to the
gap between ``s + e - 1 - t`` and ``s + e - t``, which is edge ``s + e - t`` of the
reverse complement. The map is an involution. Edge 0 (the start of the row) and the
implicit edge after the last valid position mirror each other and are always
boundaries; an edge whose mirror falls on either of them has no partner (``-1``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from helix.vocab import CLS_ID, SEP_ID, VOCAB_SIZE, Modality, Strand, complement_id


def complement_table() -> torch.Tensor:
    """``(2, VOCAB_SIZE)`` long: row 0 is the DNA complement, row 1 the RNA one."""
    return torch.tensor(
        [[complement_id(i, rna=rna) for i in range(VOCAB_SIZE)] for rna in (False, True)],
        dtype=torch.long,
    )


def strand_flip_table() -> torch.Tensor:
    """FORWARD <-> REVERSE; UNKNOWN unchanged."""
    return torch.tensor([Strand.REVERSE, Strand.FORWARD, Strand.UNKNOWN], dtype=torch.long)


@dataclass
class ReverseComplementView:
    input_ids: torch.Tensor  # (B, L)
    attention_mask: torch.Tensor  # (B, L), unchanged
    modality: torch.Tensor | None  # (B, L), unchanged (constant along a row)
    strand: torch.Tensor | None  # (B, L)
    aux_tracks: torch.Tensor | None  # (B, L, D), reversed with the bases
    index: torch.Tensor  # (B, L) long: RC position i reads forward position index[i]
    region: torch.Tensor  # (B, L) bool: the flipped base region
    edge_partner: torch.Tensor  # (B, L) long: mirrored edge on the RC strand, -1 if none


def reverse_complement_view(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    modality: torch.Tensor | None = None,
    strand: torch.Tensor | None = None,
    aux_tracks: torch.Tensor | None = None,
    *,
    flip_special_strand: bool = False,
    complement: torch.Tensor | None = None,
    strand_flip: torch.Tensor | None = None,
) -> ReverseComplementView:
    """Reverse-complement a batch and return the position and edge mirror maps.

    ``flip_special_strand`` also flips the strand marker of ``[CLS]``/``[SEP]``. The
    dataset's RC augmentation gives every position of a row the flipped strand, so
    with this switch the view equals the dataset's reverse complement and applying
    it twice restores the input exactly. ``complement`` and ``strand_flip`` are the
    lookup tables already on the right device (they are built when omitted).
    """
    device = input_ids.device
    mask = attention_mask.bool()
    length = input_ids.shape[1]
    lengths = mask.sum(dim=1, keepdim=True)  # (B, 1)
    last = input_ids.gather(1, (lengths - 1).clamp_min(0))
    start = input_ids[:, :1].eq(CLS_ID).long()  # skip a leading [CLS]
    end = lengths - (last.eq(SEP_ID) & lengths.gt(0)).long()  # exclusive; skip [SEP]
    positions = torch.arange(length, device=device).unsqueeze(0)
    region = (positions >= start) & (positions < end)
    index = torch.where(region, start + end - 1 - positions, positions)

    reversed_ids = input_ids.gather(1, index)
    if modality is not None:
        is_rna = modality.gather(1, index).eq(Modality.RNA).long()
    else:
        is_rna = torch.zeros_like(reversed_ids)
    table = complement if complement is not None else complement_table().to(device)
    ids = torch.where(region, table[is_rna, reversed_ids], input_ids)

    strand_out = None
    if strand is not None:
        flip = strand_flip if strand_flip is not None else strand_flip_table().to(device)
        flipped = flip[strand.gather(1, index).clamp(0, Strand.SIZE - 1)]
        strand_out = torch.where(region, flipped, strand)
        if flip_special_strand:
            specials = mask & ~region
            strand_out = torch.where(specials, flip[strand.clamp(0, Strand.SIZE - 1)], strand_out)

    aux_out = None
    if aux_tracks is not None:
        aux_out = aux_tracks.gather(1, index.unsqueeze(-1).expand_as(aux_tracks))

    partner = start + end - positions
    has_partner = mask & (partner >= 1) & (partner <= lengths - 1)
    edge_partner = torch.where(has_partner, partner, torch.full_like(partner, -1))
    return ReverseComplementView(
        input_ids=ids,
        attention_mask=attention_mask,
        modality=modality,
        strand=strand_out,
        aux_tracks=aux_out,
        index=index,
        region=region,
        edge_partner=edge_partner,
    )
