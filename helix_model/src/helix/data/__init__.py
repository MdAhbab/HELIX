"""Data layer: schema, encoding, masking, augmentation, datasets, splits, adapters."""

from __future__ import annotations

from helix.data.collate import Collator
from helix.data.dataset import MLM_IGNORE_INDEX, HelixDataset, LabelVocab
from helix.data.encoding import (
    decode_ids,
    encode_sequence,
    one_hot_acgt,
    reverse_complement_ids,
)
from helix.data.masking import IGNORE_INDEX, span_mask
from helix.data.pipeline import (
    build_dataloader,
    build_datasets,
    compute_split_stats,
    load_records,
    prepare_synthetic,
)
from helix.data.schema import SequenceRecord, read_jsonl, write_jsonl
from helix.data.splits import grouped_split, split_stats
from helix.data.synthetic import SyntheticSpec, generate_synthetic_records

__all__ = [
    "Collator",
    "HelixDataset",
    "IGNORE_INDEX",
    "LabelVocab",
    "MLM_IGNORE_INDEX",
    "SequenceRecord",
    "SyntheticSpec",
    "build_dataloader",
    "build_datasets",
    "compute_split_stats",
    "decode_ids",
    "encode_sequence",
    "generate_synthetic_records",
    "grouped_split",
    "load_records",
    "one_hot_acgt",
    "prepare_synthetic",
    "read_jsonl",
    "reverse_complement_ids",
    "span_mask",
    "split_stats",
    "write_jsonl",
]
