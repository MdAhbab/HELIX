"""Top-level HELIX model: the full hourglass encoder + heads.

Data flow:

    input_ids
      -> embedding (base + modality + strand)                    (B, L, h0)
      -> motif-conv front end  ------------------------------.   (B, L, h0)
      -> dynamic-chunk tokenizer (down-sample)               |   (B, M, h0)
      -> project to backbone width + PWM activation context  |   (B, M, h)
      -> hybrid BiMamba/attention backbone                   |   (B, M, h)
      -> boundary-guided expansion + local residual          |   (B, L, h)
      -> heads (MLM / projection / domain / structure / ...) |
    one-hot bases ----------------------------------> motif module (PWM bank)

``forward`` returns a :class:`HelixOutput` bundling everything the composite loss and
the evaluators need. ``embed_sequence`` runs only the encoder + projection (used for
the contrastive positive view and for probing). ``forward_with_views`` does both in a
single encoder pass over the batch and its extra views stacked along the batch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import ModelConfig
from helix.model.backbone import HybridBackbone
from helix.model.embeddings import HelixEmbedding
from helix.model.heads import HelixHeads, pool_hidden
from helix.model.motif_conv import MotifConv, local_base_entropy
from helix.model.motif_module import MotifModule
from helix.model.norm import build_norm
from helix.model.rc import complement_table, reverse_complement_view, strand_flip_table
from helix.model.refiner import LocalRefiner
from helix.model.tokenizer import DynamicChunkTokenizer, RouterMirror, TokenizerOutput
from helix.vocab import A_ID, C_ID, G_ID, PAD_ID, T_ID, U_ID, VOCAB_SIZE, Modality

# Per-position inputs of the encoder, in ``_encode`` argument order.
_VIEW_KEYS = ("input_ids", "attention_mask", "modality", "strand", "aux_tracks")
# TokenizerOutput fields at base resolution (B, L); the rest are per row or per segment.
_BASE_FIELDS = (
    "boundary_prob",
    "boundaries",
    "boundary_gate",
    "seg_index",
    "input_mask",
    "intra_left",
    "intra_right",
)


@dataclass
class HelixOutput:
    hidden: torch.Tensor  # (B, L, h) up-sampled base-resolution states
    pooled: torch.Tensor  # (B, h) pooled representation
    tokenizer: TokenizerOutput
    mlm_logits: torch.Tensor | None = None
    ar_logits: torch.Tensor | None = None
    embedding: torch.Tensor | None = None  # (B, p) L2-normalised contrastive projection z
    projection: torch.Tensor | None = None  # (B, p) raw projector output (VICReg)
    domain_logits: torch.Tensor | None = None
    presence_logits: torch.Tensor | None = None
    motif_activations: torch.Tensor | None = None  # (B, L, K)
    motif_scores: torch.Tensor | None = None  # (B, L, K)
    struct_logits: torch.Tensor | None = None
    seq_logits: torch.Tensor | None = None
    token_logits: torch.Tensor | None = None
    regression: torch.Tensor | None = None
    latent_tokens: torch.Tensor | None = None  # (B, L, h) predictor on ``hidden``
    latent_global: torch.Tensor | None = None  # (B, h) predictor on ``pooled``
    region_logits: torch.Tensor | None = None  # (B, L, n_region_classes)


class HelixModel(nn.Module):
    # The run's HelixConfig.dtype; evaluation autocasts with it on CUDA (set by
    # helix.build.build_model and the trainer).
    compute_dtype: str = "auto"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        h0 = config.embedding.hidden_size
        h = config.backbone.hidden_size

        self.embedding = HelixEmbedding(config.embedding)
        self.motif_conv = MotifConv(config.motif_conv, h0)
        self.tokenizer = DynamicChunkTokenizer(config.tokenizer, h0)
        self.in_proj = nn.Linear(h0, h) if h0 != h else nn.Identity()
        self.motif_module = MotifModule(
            config.motif_module, h, config.heads.motif_presence_dim
        )
        self.motif_to_local = nn.Linear(config.motif_module.n_filters, h0, bias=False)
        self.motif_route_norm = nn.LayerNorm(h0)
        self.backbone = HybridBackbone(config.backbone)
        self.local_skip = (
            nn.Linear(h0, h, bias=False) if config.local_reconstruction_skip else None
        )
        if config.local_refiner_layers > 0:
            self.local_skip_gate: nn.Parameter | None = None
            self.local_refiner: LocalRefiner | None = LocalRefiner(
                h,
                n_layers=config.local_refiner_layers,
                kernel_size=config.local_refiner_kernel,
                norm_type=config.backbone.norm_type,
                eps=config.backbone.norm_eps,
                dropout=config.backbone.dropout,
                layer_scale_init=config.backbone.layer_scale_init or 0.1,
            )
        else:
            self.local_skip_gate = nn.Parameter(torch.tensor(0.0))
            self.local_refiner = None
        if config.tokenizer.intra_segment_pos:
            self.up_pos_left: nn.Embedding | None = nn.Embedding(
                config.tokenizer.max_intra_segment_pos, h
            )
            self.up_pos_right: nn.Embedding | None = nn.Embedding(
                config.tokenizer.max_intra_segment_pos, h
            )
            nn.init.normal_(self.up_pos_left.weight, std=0.02)
            nn.init.normal_(self.up_pos_right.weight, std=0.02)
        else:
            self.up_pos_left = None
            self.up_pos_right = None
        self.reconstruction_norm = build_norm(
            h, config.backbone.norm_type, config.backbone.norm_eps
        )
        self.heads = HelixHeads(config.heads, h, config.embedding.vocab_size)

        # id -> ACGT channel map (T and U share channel 3; N/specials -> -1).
        id_to_acgt = torch.full((VOCAB_SIZE,), -1, dtype=torch.long)
        id_to_acgt[A_ID], id_to_acgt[C_ID], id_to_acgt[G_ID] = 0, 1, 2
        id_to_acgt[T_ID], id_to_acgt[U_ID] = 3, 3
        self.register_buffer("id_to_acgt", id_to_acgt, persistent=False)
        # Lookup tables for the strand-symmetric router's reverse-complement pass.
        self.register_buffer("rc_complement", complement_table(), persistent=False)
        self.register_buffer("rc_strand_flip", strand_flip_table(), persistent=False)

    # ---- helpers ----------------------------------------------------------------
    def one_hot_acgt(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Differentiation-free (B, L, 4) one-hot for the PWM motif bank."""
        ch = self.id_to_acgt[input_ids]  # type: ignore[index]  # (B, L) in {-1,0,1,2,3}
        valid = (ch >= 0).unsqueeze(-1).float()
        oh = input_ids.new_zeros(*input_ids.shape, 4, dtype=torch.float32)
        oh.scatter_(2, ch.clamp_min(0).unsqueeze(-1), valid)
        return oh

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.backbone.set_gradient_checkpointing(enabled)

    def _route_features(
        self, h0: torch.Tensor, motif_a: torch.Tensor | None
    ) -> torch.Tensor:
        """Router input: local features, plus projected PWM activations when conditioned."""
        if self.config.motif_module.condition_routing and motif_a is not None:
            motif_context = self.motif_to_local(torch.log1p(motif_a))
            return self.motif_route_norm(h0 + motif_context)
        return h0

    def _mirror_route_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None,
        strand: torch.Tensor | None,
        aux_tracks: torch.Tensor | None,
    ) -> RouterMirror:
        """Route features of the reverse complement, for the strand-symmetric router.

        The reverse complement is the dataset's: bases flipped and complemented per
        modality, every strand marker flipped. It goes through the same embedding,
        motif convolution and (when routing is motif-conditioned) PWM bank as the
        forward strand, with the same weights. Nothing else runs on it; the backbone
        only ever sees the forward strand's segments.
        """
        view = reverse_complement_view(
            input_ids,
            attention_mask,
            modality,
            strand,
            aux_tracks,
            flip_special_strand=True,
            complement=self.rc_complement,  # type: ignore[arg-type]
            strand_flip=self.rc_strand_flip,  # type: ignore[arg-type]
        )
        mask = attention_mask.bool()
        e = self.embedding(view.input_ids, view.modality, view.strand, view.aux_tracks)
        h0 = self.motif_conv(e, mask)
        motif_a = (
            self.motif_module.activations(
                self.one_hot_acgt(view.input_ids), mask, view.modality
            )
            if self.config.motif_module.condition_routing
            else None
        )
        apply_mask = None
        if self.config.tokenizer.rc_symmetric_dna_only and modality is not None:
            apply_mask = (modality.eq(Modality.DNA) & mask).any(dim=1)
        return RouterMirror(
            features=self._route_features(h0, motif_a),
            partner=view.edge_partner,
            apply_mask=apply_mask,
        )

    # ---- encoder ---------------------------------------------------------------
    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None,
        strand: torch.Tensor | None,
        aux_tracks: torch.Tensor | None = None,
    ) -> dict:
        mask = attention_mask.bool()
        e = self.embedding(input_ids, modality, strand, aux_tracks)
        h0 = self.motif_conv(e, mask)

        one_hot = self.one_hot_acgt(input_ids)
        motif_a, motif_s, presence = self.motif_module(one_hot, mask, modality)
        route_features = self._route_features(h0, motif_a)
        local_entropy = (
            local_base_entropy(one_hot, self.config.tokenizer.rar_window)
            if self.config.tokenizer.use_rar
            else None
        )
        mirror = None
        tok_cfg = self.config.tokenizer
        if tok_cfg.rc_symmetric_router and tok_cfg.mode == "dynamic":
            mirror = self._mirror_route_inputs(
                input_ids, attention_mask, modality, strand, aux_tracks
            )
        tok = self.tokenizer(route_features, mask, local_entropy, mirror)

        seg = self.in_proj(tok.segments)  # (B, M, h)
        if self.config.motif_module.segment_context:
            seg = self.motif_module.apply_segment_context(seg, motif_a, tok.seg_index, mask)
        seg = seg + self.motif_module.cross_attention(seg, motif_a, mask)
        seg = seg * tok.segment_mask.unsqueeze(-1).to(seg.dtype)

        seg_out = self.backbone(seg, tok.segment_mask)
        hidden = self.tokenizer.upsample(seg_out, tok.boundary_prob, tok.seg_index, mask)
        if (
            self.up_pos_left is not None
            and self.up_pos_right is not None
            and tok.intra_left is not None
            and tok.intra_right is not None
        ):
            hidden = hidden + self.up_pos_left(tok.intra_left) + self.up_pos_right(tok.intra_right)
        if self.local_refiner is not None:
            local_feat = self.local_skip(h0) if self.local_skip is not None else None
            hidden = self.local_refiner(hidden, local_feat, mask)
            hidden = self.reconstruction_norm(hidden)
        else:
            if self.local_skip is not None:
                assert self.local_skip_gate is not None
                hidden = hidden + torch.sigmoid(self.local_skip_gate) * self.local_skip(h0)
            hidden = self.reconstruction_norm(hidden)
        hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)

        pooled = pool_hidden(hidden, mask, self.config.heads.pooling)
        return {
            "hidden": hidden,
            "pooled": pooled,
            "tok": tok,
            "motif_a": motif_a,
            "motif_s": motif_s,
            "presence": presence,
            "mask": mask,
        }

    def embed_sequence(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None = None,
        strand: torch.Tensor | None = None,
        aux_tracks: torch.Tensor | None = None,
        *,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (pooled, projected z). Cheap path for positives / probing.

        ``normalize=False`` returns the raw projector output instead of unit-norm z.
        """
        enc = self._encode(input_ids, attention_mask, modality, strand, aux_tracks)
        head = self.heads.projection
        if head is None:
            return enc["pooled"], None
        z = head(enc["pooled"]) if normalize else head.project(enc["pooled"])
        return enc["pooled"], z

    @torch.no_grad()
    def latent_targets(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None = None,
        strand: torch.Tensor | None = None,
        aux_tracks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stop-gradient (hidden, pooled) of a clean input: the latent-prediction targets."""
        enc = self._encode(input_ids, attention_mask, modality, strand, aux_tracks)
        return enc["hidden"], enc["pooled"]

    # ---- full forward ----------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None = None,
        strand: torch.Tensor | None = None,
        aux_tracks: torch.Tensor | None = None,
        grl_lambda: float = 0.0,
    ) -> HelixOutput:
        enc = self._encode(input_ids, attention_mask, modality, strand, aux_tracks)
        return self._heads(enc, grl_lambda)

    def _heads(self, enc: dict, grl_lambda: float) -> HelixOutput:
        hidden, pooled = enc["hidden"], enc["pooled"]
        H = self.heads

        out = HelixOutput(
            hidden=hidden,
            pooled=pooled,
            tokenizer=enc["tok"],
            motif_activations=enc["motif_a"],
            motif_scores=enc["motif_s"],
            # heads.motif_presence=False (the no_motif_bank ablation) removes the
            # presence readout; the PWM bank still feeds routing and cross-attention.
            presence_logits=enc["presence"] if self.config.heads.motif_presence else None,
        )
        if H.mlm is not None:
            out.mlm_logits = H.mlm(hidden)
        if H.ar is not None:
            out.ar_logits = H.ar(hidden)
        if H.projection is not None:
            out.projection = H.projection.project(pooled)
            out.embedding = F.normalize(out.projection, dim=-1)
        if H.domain is not None:
            out.domain_logits = H.domain(pooled, grl_lambda)
        if H.rna_structure is not None:
            out.struct_logits = H.rna_structure(hidden)
        if H.seq_cls is not None:
            out.seq_logits = H.seq_cls(pooled)
        if H.token_cls is not None:
            out.token_logits = H.token_cls(hidden)
        if H.regression is not None:
            out.regression = H.regression(pooled)
        if H.latent_predictor is not None:
            out.latent_tokens = H.latent_predictor(hidden)
            out.latent_global = H.latent_predictor(pooled)
        if H.region is not None:
            out.region_logits = H.region(hidden)
        return out

    # ---- one encoder pass for the batch and its views ---------------------------
    def forward_with_views(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        modality: torch.Tensor | None = None,
        strand: torch.Tensor | None = None,
        aux_tracks: torch.Tensor | None = None,
        grl_lambda: float = 0.0,
        views: Sequence[Mapping[str, torch.Tensor | None]] = (),
    ) -> tuple[HelixOutput, list[tuple[torch.Tensor, torch.Tensor | None]]]:
        """``forward`` on the batch plus ``embed_sequence(normalize=False)`` on each view.

        ``views`` are batches with the ``_encode`` keys (``input_ids``,
        ``attention_mask``, ``modality``, ``strand``, ``aux_tracks``). The batch and the
        views are right-padded to a common length, stacked along the batch and encoded
        in **one** pass, which divides the encoder's kernel launches (and its one host
        sync) by the number of views + 1. Every encoder stage is row-independent and
        padding-independent, so each row gets what its own pass would give; only the
        dropout and Gumbel draws differ, being drawn for the stacked batch. Each view
        returns ``(pooled, raw projection)``. The main output is trimmed back to the
        batch's own length, except the per-segment ``tokenizer.segments`` and
        ``segment_mask``, which keep the stacked segment count (``segment_mask`` marks
        the real segments). Views whose optional inputs differ from the batch's (one
        has ``aux_tracks``, the other not) fall back to separate passes.
        """
        if not views:
            out = self.forward(
                input_ids, attention_mask, modality, strand, aux_tracks, grl_lambda=grl_lambda
            )
            return out, []
        main = dict(zip(_VIEW_KEYS, (input_ids, attention_mask, modality, strand, aux_tracks),
                        strict=True))
        parts = [main, *({k: view.get(k) for k in _VIEW_KEYS} for view in views)]
        embedded: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        if not _stackable(parts):
            out = self.forward(
                input_ids, attention_mask, modality, strand, aux_tracks, grl_lambda=grl_lambda
            )
            for part in parts[1:]:
                ids, mask, *rest = (part[k] for k in _VIEW_KEYS)
                assert ids is not None and mask is not None
                embedded.append(self.embed_sequence(ids, mask, *rest, normalize=False))
            return out, embedded
        stacked = _stack_parts(parts)
        enc = self._encode(
            stacked["input_ids"], stacked["attention_mask"], stacked["modality"],
            stacked["strand"], stacked["aux_tracks"],
        )
        b_size, length = input_ids.shape
        out = self._heads(_slice_encoding(enc, slice(0, b_size), length), grl_lambda)
        head = self.heads.projection
        start = b_size
        for part in parts[1:]:
            stop = start + _rows(part)
            pooled = enc["pooled"][start:stop]
            embedded.append((pooled, head.project(pooled) if head is not None else None))
            start = stop
        return out, embedded

    # ---- introspection ---------------------------------------------------------
    def num_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def parameter_summary(self) -> dict[str, int]:
        return {
            "total": self.num_parameters(),
            "trainable": self.num_parameters(trainable_only=True),
            "embedding": sum(p.numel() for p in self.embedding.parameters()),
            "motif_conv": sum(p.numel() for p in self.motif_conv.parameters()),
            "tokenizer": sum(p.numel() for p in self.tokenizer.parameters()),
            "motif_module": sum(p.numel() for p in self.motif_module.parameters()),
            "backbone": sum(p.numel() for p in self.backbone.parameters()),
            "local_refiner": (
                sum(p.numel() for p in self.local_refiner.parameters())
                if self.local_refiner is not None
                else 0
            ),
            "heads": sum(p.numel() for p in self.heads.parameters()),
            "projections": (
                sum(p.numel() for p in self.in_proj.parameters())
                + sum(p.numel() for p in self.motif_to_local.parameters())
                + sum(p.numel() for p in self.motif_route_norm.parameters())
                + (sum(p.numel() for p in self.local_skip.parameters()) if self.local_skip else 0)
                + (self.local_skip_gate.numel() if self.local_skip_gate is not None else 0)
                + (sum(p.numel() for p in self.up_pos_left.parameters()) if self.up_pos_left else 0)
                + (sum(p.numel() for p in self.up_pos_right.parameters()) if self.up_pos_right else 0)
                + sum(p.numel() for p in self.reconstruction_norm.parameters())
            ),
        }


def _rows(part: Mapping[str, torch.Tensor | None]) -> int:
    ids = part["input_ids"]
    assert ids is not None
    return ids.shape[0]


def _stackable(parts: list[dict]) -> bool:
    """Whether the batches carry the same optional inputs (and aux-track width)."""
    first = parts[0]
    for part in parts[1:]:
        if any((part[key] is None) != (first[key] is None) for key in _VIEW_KEYS):
            return False
        aux = first["aux_tracks"]
        if aux is not None and part["aux_tracks"].shape[-1] != aux.shape[-1]:
            return False
    return True


def _stack_parts(parts: list[dict]) -> dict:
    """Right-pad every batch to the longest one and concatenate along the batch."""
    length = max(part["input_ids"].shape[1] for part in parts)
    pad_values = {"input_ids": PAD_ID, "attention_mask": 0, "modality": 0, "strand": 0}
    stacked: dict = {}
    for key in _VIEW_KEYS:
        if parts[0][key] is None:
            stacked[key] = None
            continue
        tensors = []
        for part in parts:
            value = part[key].to(parts[0][key].dtype)
            pad = length - value.shape[1]
            if pad and key == "aux_tracks":
                value = F.pad(value, (0, 0, 0, pad))
            elif pad:
                value = F.pad(value, (0, pad), value=pad_values[key])
            tensors.append(value)
        stacked[key] = torch.cat(tensors, dim=0)
    return stacked


def _slice_encoding(enc: dict, rows: slice, length: int) -> dict:
    """Rows ``rows`` of a stacked ``_encode`` result, trimmed to ``length`` positions."""
    tok: TokenizerOutput = enc["tok"]
    updates = {}
    for name in tok.__dataclass_fields__:
        value = getattr(tok, name)
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            value = value[rows]
            updates[name] = value[:, :length] if name in _BASE_FIELDS else value
    sliced = replace(tok, **updates)
    valid = sliced.input_mask.sum(dim=1).float()
    sliced.compression_ratio = (valid / sliced.n_segments.float()).mean()

    def cut(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value[rows, :length]

    return {
        "hidden": enc["hidden"][rows, :length],
        "pooled": enc["pooled"][rows],
        "tok": sliced,
        "motif_a": cut(enc["motif_a"]),
        "motif_s": cut(enc["motif_s"]),
        "presence": enc["presence"][rows],
        "mask": enc["mask"][rows, :length],
    }
