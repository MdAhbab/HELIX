"""Canonical nucleotide vocabulary and modality/strand markers.

HELIX uses a single small vocabulary shared by DNA and RNA. Crucially, RNA ``U``
is kept *distinct* from DNA ``T`` (LucaOne-style) so the model can tell the two
nucleic acids apart from the tokens alone, while modality and strand are carried in
separate learned embedding tables rather than folded into the base vocabulary.

Token id layout (kept stable; checkpoints depend on it)::

    0 [PAD]   4 A    8 U
    1 [CLS]   5 C    9 N
    2 [SEP]   6 G
    3 [MASK]  7 T

This module holds *pure constants only* (no torch) so it can be imported by both
the config and data layers without cycles. Tensor encoding lives in
``helix.data.encoding``.
"""

from __future__ import annotations

# ---- Special tokens -------------------------------------------------------------
PAD_TOKEN = "[PAD]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
MASK_TOKEN = "[MASK]"

SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN)

# ---- Nucleotide bases -----------------------------------------------------------
# Order matters: ids are assigned after the special tokens, in this order.
BASES: tuple[str, ...] = ("A", "C", "G", "T", "U", "N")

# Full ordered vocabulary.
VOCAB: tuple[str, ...] = SPECIAL_TOKENS + BASES

TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {i: tok for tok, i in TOKEN_TO_ID.items()}

PAD_ID = TOKEN_TO_ID[PAD_TOKEN]
CLS_ID = TOKEN_TO_ID[CLS_TOKEN]
SEP_ID = TOKEN_TO_ID[SEP_TOKEN]
MASK_ID = TOKEN_TO_ID[MASK_TOKEN]

VOCAB_SIZE = len(VOCAB)

# Ids that are nucleotides (valid MLM prediction targets / valid to mask).
BASE_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[b] for b in BASES)
A_ID, C_ID, G_ID, T_ID, U_ID, N_ID = BASE_IDS

# ---- Reverse-complement map (over token ids) ------------------------------------
# Watson-Crick complements. T<->A, U<->A on the RNA track (handled by modality at
# call sites), G<->C, N<->N. Because T and U are distinct tokens we provide both a
# DNA and an RNA complement; ``complement_id`` picks per-modality.
_DNA_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C", "U": "A", "N": "N"}
_RNA_COMPLEMENT = {"A": "U", "U": "A", "C": "G", "G": "C", "T": "A", "N": "N"}


def complement_id(token_id: int, *, rna: bool = False) -> int:
    """Return the complement token id for a base id (specials map to themselves)."""
    tok = ID_TO_TOKEN.get(token_id)
    if tok is None or tok in SPECIAL_TOKENS:
        return token_id
    table = _RNA_COMPLEMENT if rna else _DNA_COMPLEMENT
    return TOKEN_TO_ID[table[tok]]


# ---- Modality and strand markers (separate embedding tables) --------------------
class Modality:
    DNA = 0
    RNA = 1
    UNKNOWN = 2
    SIZE = 3

    _NAMES = {DNA: "DNA", RNA: "RNA", UNKNOWN: "UNK"}

    @classmethod
    def from_str(cls, s: str | None) -> int:
        if s is None:
            return cls.UNKNOWN
        key = s.strip().upper()
        return {"DNA": cls.DNA, "RNA": cls.RNA}.get(key, cls.UNKNOWN)

    @classmethod
    def name(cls, value: int) -> str:
        return cls._NAMES.get(value, "UNK")


class Strand:
    FORWARD = 0
    REVERSE = 1
    UNKNOWN = 2
    SIZE = 3

    _NAMES = {FORWARD: "+", REVERSE: "-", UNKNOWN: "."}

    @classmethod
    def from_str(cls, s: str | None) -> int:
        if s is None:
            return cls.UNKNOWN
        key = s.strip()
        return {"+": cls.FORWARD, "-": cls.REVERSE, "forward": cls.FORWARD,
                "reverse": cls.REVERSE}.get(key, cls.UNKNOWN)

    @classmethod
    def name(cls, value: int) -> str:
        return cls._NAMES.get(value, ".")


def is_base_id(token_id: int) -> bool:
    """Whether a token id denotes an actual nucleotide (not a special token)."""
    return token_id in BASE_IDS
