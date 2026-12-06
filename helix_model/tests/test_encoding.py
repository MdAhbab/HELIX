"""Encoding, reverse-complement, and one-hot behaviour."""

from __future__ import annotations

import numpy as np

from helix.data.encoding import (
    decode_ids,
    encode_sequence,
    one_hot_acgt,
    reverse_complement_ids,
)
from helix.vocab import T_ID, U_ID


def test_encode_decode_roundtrip():
    seq = "ACGTUNacgtun"
    ids = encode_sequence(seq)
    assert decode_ids(ids) == "ACGTUNACGTUN"


def test_rna_u_distinct_from_dna_t():
    assert encode_sequence("T")[0] == T_ID
    assert encode_sequence("U")[0] == U_ID
    assert T_ID != U_ID


def test_reverse_complement_involution():
    ids = encode_sequence("ACGTACGGT")
    rc = reverse_complement_ids(ids)
    rc_rc = reverse_complement_ids(rc)
    assert np.array_equal(ids, rc_rc)


def test_reverse_complement_known():
    assert decode_ids(reverse_complement_ids(encode_sequence("AACG"))) == "CGTT"
    # RNA path uses U instead of T.
    assert decode_ids(reverse_complement_ids(encode_sequence("AACG"), rna=True)) == "CGUU"


def test_one_hot_shapes_and_u_folds_to_t():
    oh = one_hot_acgt(encode_sequence("ACGTUN"))
    assert oh.shape == (6, 4)
    # A,C,G,T one-hot rows; U folds to T channel (index 3); N is all-zero.
    assert oh[3, 3] == 1.0 and oh[4, 3] == 1.0  # T and U both channel 3
    assert oh[5].sum() == 0.0  # N contributes nothing


def test_unknown_chars_map_to_n():
    ids = encode_sequence("ACXZ")
    assert decode_ids(ids) == "ACNN"


def test_dataset_reads_rna_records_in_the_u_alphabet(tiny_config):
    """An RNA record stored with T (as in BEACON / Rfam files) is read as U, like the pre-training
    corpus; DNA keeps T."""
    from helix.data.dataset import HelixDataset
    from helix.data.schema import SequenceRecord

    t_seq = "ACGTTGCA" * 5
    u_seq = t_seq.replace("T", "U")
    recs = [SequenceRecord(sequence=t_seq, modality="RNA"), SequenceRecord(sequence=u_seq, modality="RNA"),
            SequenceRecord(sequence=t_seq, modality="DNA")]
    ds = HelixDataset(recs, tiny_config.data, training=False, apply_masking=False, augment=False)
    assert len(ds) == 3
    rna_t, rna_u, dna = (ds[i]["input_ids"][1:-1] for i in range(3))  # drop [CLS]/[SEP]
    assert rna_t.tolist() == rna_u.tolist() == encode_sequence(u_seq).tolist()
    assert dna.tolist() == encode_sequence(t_seq).tolist()
    assert U_ID in rna_t.tolist() and T_ID not in rna_t.tolist() and T_ID in dna.tolist()
