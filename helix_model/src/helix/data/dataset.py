"""Map-style dataset turning :class:`SequenceRecord`s into model-ready tensors.

Responsibilities:
    * crop to the current length (the curriculum stage length during training) with a
      seeded random start,
    * add ``[CLS]``/``[SEP]`` and build per-position modality/strand id tracks,
    * apply training-time reverse-complement augmentation,
    * span-mask for the MLM objective,
    * optionally emit a function-preserving *positive view* for the contrastive loss,
    * resolve domain/function string labels to integer ids via shared vocabularies.

Determinism: every example draws from a NumPy generator seeded by ``(base_seed, idx,
epoch)`` so cropping/masking/augmentation are reproducible yet vary across epochs, and
the exact stream can be restored on resume. The training stream indexes the dataset
with ``(idx, epoch, max_length)`` keys, so each example is a pure function of its key
and the seed, and DataLoader workers need no shared mutable state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch.utils.data import Dataset

from helix.config.schema import DataConfig
from helix.data.augment import make_positive_view
from helix.data.encoding import encode_sequence
from helix.data.masking import IGNORE_INDEX, span_mask
from helix.data.regions import decode_runs
from helix.data.schema import SequenceRecord
from helix.vocab import CLS_ID, SEP_ID, Modality, Strand


class LabelVocab:
    """Bidirectional string<->id map with a reserved ``unknown`` id at 0."""

    def __init__(self, unknown: str = "<unk>"):
        self.unknown = unknown
        self._to_id: dict[str, int] = {unknown: 0}
        self._to_str: list[str] = [unknown]

    def add(self, label: str | int | None) -> int:
        if label is None:
            return 0
        key = str(label)
        if key not in self._to_id:
            self._to_id[key] = len(self._to_str)
            self._to_str.append(key)
        return self._to_id[key]

    def get(self, label: str | int | None) -> int:
        if label is None:
            return 0
        return self._to_id.get(str(label), 0)

    def __len__(self) -> int:
        return len(self._to_str)

    @classmethod
    def build(cls, values) -> LabelVocab:
        v = cls()
        for x in values:
            v.add(x)
        return v

    @classmethod
    def build_sorted(cls, values) -> LabelVocab:
        """Build with ids in a fixed label order instead of first appearance.

        Integer-like labels sort numerically, others as strings, so label ``"1"``
        always gets the higher id in a ``"0"``/``"1"`` task. Binary AUPRC scores the
        higher id as the positive class, so first-appearance order could silently
        report the negative class.
        """
        unique = {str(x) for x in values if x is not None}
        if unique and all(_is_int_like(x) for x in unique):
            ordered = sorted(unique, key=int)
        else:
            ordered = sorted(unique)
        return cls.build(ordered)


def _is_int_like(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return True


@dataclass
class DatasetOutputs:
    """Documentation of the per-example dict keys produced by ``__getitem__``."""

    input_ids: np.ndarray  # (L,)
    labels: np.ndarray  # (L,) MLM targets, IGNORE_INDEX off-mask
    modality: np.ndarray  # (L,)
    strand: np.ndarray  # (L,)
    domain: int
    function: int  # -1 when absent
    has_function: bool


def _flip_strand(strand: int) -> int:
    """Strand of the reverse complement: ``+`` <-> ``-``; unknown stays unknown.

    Mapping UNKNOWN to FORWARD would mark exactly the RC-augmented windows of
    strand-less data, letting the model tell augmented copies apart.
    """
    if strand == Strand.FORWARD:
        return Strand.REVERSE
    if strand == Strand.REVERSE:
        return Strand.FORWARD
    return strand


class HelixDataset(Dataset):
    def __init__(
        self,
        records: list[SequenceRecord],
        config: DataConfig,
        *,
        training: bool = True,
        seed: int = 0,
        domain_vocab: LabelVocab | None = None,
        function_vocab: LabelVocab | None = None,
        emit_positive: bool = False,
        n_motif_types: int = 0,
        apply_masking: bool = True,
        augment: bool | None = None,
    ):
        self.config = config
        self.training = training
        # Random crop start and reverse-complement augmentation. Defaults to
        # ``training``; downstream workflows switch it off for their training split.
        self.augment = training if augment is None else augment
        # Crop length for plain indexing; the training stream passes it per key.
        self.max_length = config.max_length
        self.base_seed = seed
        self.emit_positive = emit_positive
        # MLM span masking is for pre-training and MLM validation only. Downstream
        # probes, fine-tuning, LOSO, continual, and motif workflows must see clean input.
        self.apply_masking = apply_masking
        self.n_motif_types = n_motif_types
        self.epoch = 0

        # Filter out sequences below the minimum length up front.
        self.records = [r for r in records if len(r) >= config.min_length]
        self._ortholog_records: dict[str, list[SequenceRecord]] = {}
        for record in self.records:
            if record.ortholog_group:
                self._ortholog_records.setdefault(record.ortholog_group, []).append(record)

        # Domain label = species, falling back to condition then "unknown".
        self.domain_vocab = domain_vocab or LabelVocab.build(
            self._domain_key(r) for r in self.records
        )
        self.function_vocab = function_vocab or LabelVocab.build_sorted(
            r.function_label for r in self.records if r.function_label is not None
        )

    # ---- helpers ----------------------------------------------------------------
    @staticmethod
    def _domain_key(rec: SequenceRecord) -> str:
        return rec.species or rec.condition or "unknown"

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def set_max_length(self, max_length: int | None) -> None:
        """Crop length for plain integer indexing (``None`` restores the config value)."""
        self.max_length = self.config.max_length if max_length is None else int(max_length)

    def _rng(self, idx: int, epoch: int) -> np.random.Generator:
        # Distinct, reproducible stream per (seed, epoch, idx).
        return np.random.default_rng((self.base_seed, epoch, idx))

    def __len__(self) -> int:
        return len(self.records)

    def _window(
        self, base_ids: np.ndarray, rng: np.random.Generator, max_length: int
    ) -> tuple[np.ndarray, int, int]:
        budget = max(self.config.min_length, max_length - 2)  # room for CLS/SEP
        if base_ids.shape[0] <= budget:
            return base_ids, 0, base_ids.shape[0]
        start = int(rng.integers(0, base_ids.shape[0] - budget + 1)) if self.augment else 0
        return base_ids[start : start + budget], start, start + budget

    def _wrap(self, base_ids: np.ndarray, modality: int, strand: int):
        """Add [CLS]/[SEP] and build modality/strand tracks; return (ids, mod, strand, maskable)."""
        n = base_ids.shape[0]
        ids = np.empty(n + 2, dtype=np.int64)
        ids[0] = CLS_ID
        ids[1:-1] = base_ids
        ids[-1] = SEP_ID
        mod = np.full(n + 2, modality, dtype=np.int64)
        st = np.full(n + 2, strand, dtype=np.int64)
        maskable = np.zeros(n + 2, dtype=bool)
        maskable[1:-1] = True
        return ids, mod, st, maskable

    def _aligned_aux(
        self,
        rec: SequenceRecord,
        start: int,
        end: int,
        wrapped_length: int,
        *,
        reverse: bool = False,
    ) -> np.ndarray | None:
        dim = self.config.aux_track_dim
        if dim <= 0:
            return None
        values = np.zeros((end - start, dim), dtype=np.float32)
        if rec.aux_tracks:
            for j, key in enumerate(sorted(rec.aux_tracks)[:dim]):
                track = np.asarray(rec.aux_tracks[key], dtype=np.float32)
                stop = min(end, track.shape[0])
                if stop > start:
                    values[: stop - start, j] = track[start:stop]
        if reverse:
            values = values[::-1].copy()
        wrapped = np.zeros((wrapped_length, dim), dtype=np.float32)
        wrapped[1 : 1 + values.shape[0]] = values
        return wrapped

    @staticmethod
    def _aligned_structure(
        rec: SequenceRecord,
        start: int,
        end: int,
        wrapped_length: int,
        *,
        reverse: bool = False,
    ) -> np.ndarray | None:
        if rec.structure is None:
            return None
        labels = np.asarray(rec.structure, dtype=np.int64)
        wrapped = np.full(wrapped_length, IGNORE_INDEX, dtype=np.int64)
        stop = min(end, labels.shape[0])
        if stop > start:
            values = labels[start:stop]
            if reverse:
                values = values[::-1].copy()
            wrapped[1 : 1 + stop - start] = values
        return wrapped

    @staticmethod
    def _aligned_regions(
        rec: SequenceRecord,
        start: int,
        end: int,
        wrapped_length: int,
        *,
        reverse: bool = False,
    ) -> np.ndarray | None:
        """Region-teacher labels of the window (``meta["regions"]`` run-length list)."""
        runs = rec.meta.get("regions") if rec.meta else None
        if not runs:
            return None
        labels = decode_runs(runs, len(rec.sequence))
        if labels is None:  # runs that do not cover the record are ignored
            return None
        values = labels[start:end]
        if reverse:  # strand-agnostic labels: the reverse complement only reverses them
            values = values[::-1].copy()
        wrapped = np.full(wrapped_length, IGNORE_INDEX, dtype=np.int64)
        wrapped[1 : 1 + values.shape[0]] = values
        return wrapped

    def _ortholog_positive(
        self, rec: SequenceRecord, rng: np.random.Generator
    ) -> SequenceRecord | None:
        if not rec.ortholog_group:
            return None
        candidates = [r for r in self._ortholog_records.get(rec.ortholog_group, []) if r is not rec]
        if not candidates:
            return None
        return candidates[int(rng.integers(0, len(candidates)))]

    def __getitem__(self, key: int | tuple[int, int, int]) -> dict:
        """Build one example. ``key`` is an index, or ``(index, epoch, max_length)``.

        A plain index uses :attr:`epoch` and :attr:`max_length`. A record longer than
        the crop length is cut to one window of that length, whose start is drawn from
        the example's generator when :attr:`augment` is set and is 0 otherwise.
        """
        if isinstance(key, tuple):
            idx, epoch, max_length = (int(v) for v in key)
        else:
            idx, epoch, max_length = int(key), self.epoch, self.max_length
        rec = self.records[idx]
        rng = self._rng(idx, epoch)
        modality = Modality.from_str(rec.modality)
        strand = Strand.from_str(rec.strand)
        rna = modality == Modality.RNA

        # RNA is read in the U alphabet of the pre-training corpus (prepare_joint_corpus maps T to U for
        # RNA sources). Several evaluation files store RNA with T (BEACON ncRNA, most of Rfam); read
        # verbatim those were out-of-vocabulary for the RNA modality (found 2026-11-03).
        base_ids = encode_sequence(rec.sequence, to_rna=rna)
        base_ids, window_start, window_end = self._window(base_ids, rng, max_length)

        # Primary-view reverse-complement augmentation (augmenting datasets only).
        cur_strand = strand
        reverse_augmented = False
        allow_rc = (not self.config.augmentation.dna_only_reverse_complement) or (not rna)
        if (
            self.augment
            and allow_rc
            and rng.random() < self.config.augmentation.reverse_complement_prob
        ):
            from helix.data.augment import reverse_complement

            base_ids = reverse_complement(base_ids, rna=rna)
            cur_strand = _flip_strand(strand)
            reverse_augmented = True

        ids, mod, st, maskable = self._wrap(base_ids, modality, cur_strand)
        if self.apply_masking:
            mask_modality = "RNA" if rna else ("DNA" if modality == Modality.DNA else None)
            corrupted, labels = span_mask(
                ids, self.config.masking, rng, maskable=maskable, modality=mask_modality
            )
        else:
            corrupted = ids.copy()
            labels = np.full(ids.shape[0], IGNORE_INDEX, dtype=np.int64)

        out: dict = {
            "input_ids": corrupted,
            "labels": labels,
            "modality": mod,
            "strand": st,
            "domain": self.domain_vocab.get(self._domain_key(rec)),
            "function": self.function_vocab.get(rec.function_label) - 1
            if rec.function_label is not None
            else -1,
            "has_function": rec.function_label is not None,
            "record_id": rec.record_id or f"idx{idx}",
            "source_split": rec.meta.get("source_split"),
            "ortholog_group": rec.ortholog_group,
            "metadata": {
                **rec.meta,
                "species": rec.species,
                "condition": rec.condition,
                "chrom": rec.chrom,
                "start": rec.start,
                "end": rec.end,
                "window_start": window_start,
                "window_end": window_end,
                "reverse_complement_augmented": reverse_augmented,
            },
        }
        aux = self._aligned_aux(
            rec,
            window_start,
            window_end,
            len(ids),
            reverse=reverse_augmented,
        )
        if aux is not None:
            out["aux_tracks"] = aux
        structure = self._aligned_structure(
            rec,
            window_start,
            window_end,
            len(ids),
            reverse=reverse_augmented,
        )
        # The reverse complement of an RNA is another molecule with another fold, so its
        # window keeps no structure labels.
        if structure is not None and not (rna and reverse_augmented):
            out["structure"] = structure
        regions = self._aligned_regions(
            rec, window_start, window_end, len(ids), reverse=reverse_augmented
        )
        if regions is not None:
            out["regions"] = regions

        if self.n_motif_types > 0 and rec.motif_labels is not None:
            multi_hot = np.zeros(self.n_motif_types, dtype=np.float32)
            for m in rec.motif_labels:
                if 0 <= m < self.n_motif_types:
                    multi_hot[m] = 1.0
            out["motif_labels"] = multi_hot

        if self.emit_positive:
            pos_rec = None
            if rng.random() < self.config.augmentation.ortholog_positive_prob:
                pos_rec = self._ortholog_positive(rec, rng)
            if pos_rec is not None:
                pos_modality = Modality.from_str(pos_rec.modality)
                pos_strand = Strand.from_str(pos_rec.strand)
                pos_base, pos_start, pos_end = self._window(
                    encode_sequence(pos_rec.sequence, to_rna=pos_modality == Modality.RNA), rng, max_length
                )
                p_ids, p_mod, p_st, _ = self._wrap(
                    pos_base, pos_modality, pos_strand
                )
                pos_aux = self._aligned_aux(pos_rec, pos_start, pos_end, len(p_ids))
                out["positive_kind"] = "ortholog"
                out["positive_record_id"] = pos_rec.record_id
            else:
                coding = bool(rec.meta.get("coding", False))
                pos_base, pos_rced = make_positive_view(
                    base_ids, self.config.augmentation, rng, rna=rna, coding=coding
                )
                pos_strand = _flip_strand(cur_strand) if pos_rced else cur_strand
                p_ids, p_mod, p_st, _ = self._wrap(pos_base, modality, pos_strand)
                pos_aux = None
                out["positive_kind"] = "augmentation"
            out["pos_input_ids"] = p_ids
            out["pos_modality"] = p_mod
            out["pos_strand"] = p_st
            if pos_aux is not None:
                out["pos_aux_tracks"] = pos_aux

        return out

    # ---- convenience for the trainer -------------------------------------------
    @property
    def num_domains(self) -> int:
        return len(self.domain_vocab)

    @property
    def num_functions(self) -> int:
        # -1 for the reserved unknown slot (function ids are shifted down by 1).
        return max(1, len(self.function_vocab) - 1)


# Re-export for callers that only need the ignore index.
MLM_IGNORE_INDEX = IGNORE_INDEX
