# Data contract

Every sample is a [`SequenceRecord`](../src/helix/data/schema.py). One schema serves
pre-training, probing, and benchmarks; optional fields degrade gracefully.

| Field | Type | Meaning |
|---|---|---|
| `sequence` | str | A/C/G/T/U/N (case-insensitive). RNA `U` kept distinct from DNA `T`. |
| `modality` | `"DNA"`/`"RNA"`/None | Selects the modality embedding and RC alphabet. |
| `strand` | `"+"`/`"-"`/None | Strand embedding; flipped on reverse-complement. |
| `species` | str/None | Domain label (nuisance) and a split-group key. |
| `condition` | str/None | Assay/condition; fallback domain label. |
| `function_label` | str/int/None | Supervised-contrast / classification target. None disables SupCon for the row. |
| `ortholog_group` | str/None | Cross-species positives share a group. |
| `chrom`,`start`,`end` | str/int/None | Coordinates; enable chromosome-grouped splits. |
| `aux_tracks` | dict[str, list[float]]/None | Per-base aligned signals (conservation, accessibility, probing reactivity). |
| `structure` | list[int]/None | Per-base RNA structure labels (auxiliary head). |
| `motif_labels` | list[int]/None | Multi-hot motif presence targets. |
| `record_id` | str/None | Stable id for provenance and predictions. |

## Storage layout

```
data/
├── raw/         # immutable downloads (FASTA/FASTQ/CSV/Parquet), never edited
├── interim/     # normalised intermediates
├── processed/   # model-ready JSONL of SequenceRecords
└── manifests/   # small JSON provenance (URL, license, version, sha256, split stats)
```

Payloads are git-ignored; manifests and schemas are committed.

## Leakage-safe splits

`grouped_split(records, group_key, ...)` assigns *entire groups*
(chromosome/species/homology) to a single split, so records of one group never
straddle a boundary. Fractions count groups, not records. The shuffle uses
`data.split_seed` when set (0 in `research_16gb`), otherwise the run seed.
`split_stats(...)` reports group overlaps (must be 0) and is asserted in
`tests/test_masking_splits.py`.

`data.split_pin` (default `None`) fixes chosen groups to a split before the shuffle,
for example `{train: [homo_sapiens_GRCh38, mus_musculus_GRCm39]}`. Pinned groups are
removed from the permuted list; validation and test sizes still come from the total
group count, filled from the unpinned remainder. A pin fails if a key is absent from
the data, is pinned twice, or names an unknown split. With `None` the split is
identical to the one made before the option existed. The pin is recorded in the split
statistics.

`build_datasets` fails closed instead of making a degenerate split: every record
must carry the configured group field (`species`, `chrom`, or `ortholog_group`),
and a validation or test split with a non-zero fraction must not come out empty.
(Before, missing species merged into one `unknown` group and missing chromosome or
homology ids became one group per record.)

If any record carries `meta["source_split"]` of `train`, `validation`/`dev`, or
`test`, that partition is kept and is not shuffled again. A missing label mixed
into such a file is an error. Leave-one-species-out uses the same rule inside the
training species: every in-domain record must have `ortholog_group` or `chrom`.

**Rfam.** Rfam has no official partition and its FASTA has no species, so the
adapter writes a fixed partition (`split_protocol: rfam_family_homology_clusters_v1`,
or `..._v2_capped` when families are capped; the default is 2,000 records per family,
chosen as whole clusters in seeded order, with the cap, pool size, and each family's
largest-cluster fraction recorded in the manifest).
The grouping key is the within-family homology cluster, `meta["rfam_cluster"]` =
`<family>:<cluster>`: single-linkage clusters of family members that share an exact
substring of at least 28 nt (detected through shared (21, 8) minimizers) or are
identical. Whole clusters are assigned per family (10% of clusters to validation,
10% to test, at least one each, seed 0), so every family appears in every split for
family classification while near-identical members never straddle a boundary. A
family with fewer than three clusters is refused. Grouping by family or clan was
rejected because it would put each label in a single split. Distant homologs in
different clusters can still be split apart.

## Decontamination

`helix_model/scripts/decontaminate.py` removes pretraining records that contain at
least half (`--min-containment 0.5`) of the distinct canonical 31-mers (`--k 31`,
both strands, U equal to T) of any evaluation sequence in the validation, test, and
unspecified partitions of the given evaluation JSONL files (`--eval-splits` adds
`train`). Each evaluation file must exist with its manifest. The output corpus gets
its own manifest whose `extra.decontamination` block records the input and
evaluation hashes, parameters, removed count, and the SHA-256 of the removed-id
file (`*.removed.jsonl`, one row per removed record with the matched evaluation
record). A window that holds less than half of an evaluation sequence is not removed
on its own, but corpus windows do not overlap, so an evaluation sequence cut by a
window boundary can fall below the threshold in both halves. Consecutive corpus lines
from the same source record whose coordinates touch are therefore also scored as one
span (including the k-mers across the cut); when the threshold is reached only in the
union, both windows are removed (reason `straddle`). The corpus is read as a stream.
Windows are scored in vectorized batches (about 22 Mbp/s of CPU time per core after the
index is built), and the result equals a pure-Python reference on randomized input.

`aux_tracks`, `structure`, `motif_labels`, `source_split`, `ortholog_group`, and
`meta` are collated into the training batch. The embedding, structure head, and
motif head consume the first three; the others stay with the example for prediction
provenance.

Span masking for MLM is applied only to pretraining and to MLM validation/final-test.
Downstream workflows (benchmark, eval, LOSO, continual, motif export and
validation, classical baselines) build their datasets with `apply_masking=False`.
`N` positions are never MLM targets. Random replacements use the record's modality
(ACGT for DNA, ACGU for RNA), and so do the substitutions and insertions of the
augmentation views.

## Ingestion & public adapters

- Generic readers: `ingest.read_fasta/read_fastq/read_csv/read_parquet/load_any`.
- Adapters (`data/adapters.py`): `prepare_gue`, `prepare_genomic_benchmark`,
  `prepare_rfam_family`, `prepare_rfam_families`, `prepare_beacon`, `prepare_nt`
  (the 18 revised Nucleotide Transformer tasks), plus Hugging Face download helpers. Each writes a processed JSONL and a manifest with the
  license, content hash, and source checksums. Hugging Face loads use pinned
  revisions (`PINNED_REVISIONS`) recorded in `extra.source_revision`; Rfam is pinned
  to release 15.1. HTTP downloads write a temporary file with a timeout and
  `os.replace` it into place, and a 0-byte or truncated file is fetched again.
  JSONL and manifests are written with `\n` on every OS. Downloads are **not** run by CI.
  Fixture tests cover local GUE tables, Genomic Benchmarks class folders, Rfam
  FASTA, BEACON classification/dot-bracket tables, and Nucleotide Transformer
  CSV/parquet tables.
- Synthetic data is never the silent fallback. `load_records` raises unless a JSONL
  path is given or `synthetic=True` is passed. Evaluation refuses a checkpoint with
  no dataset hashes or with hashes that do not match the loaded corpus.

## Synthetic corpus

`generate_synthetic_records(SyntheticSpec(...))` plants consensus motifs whose
presence determines the `function_label`, while `species` injects a base-composition
nuisance. This gives MLM, motif-presence, supervised-contrast, and domain-adversarial
terms real signal to fit on CPU in seconds — used by all tests and the smoke workflow.
