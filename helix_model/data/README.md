# Data Directory

Immutable genomic inputs and derived benchmark datasets. Large sequence payloads are git-ignored; provenance manifests and source registries are tracked in git and archived on Zenodo.

- `raw/`: Immutable downloaded archives (FASTA/FASTQ/CSV/Parquet, git-ignored).
- `interim/`: Normalized intermediate files (git-ignored).
- `processed/`: Canonical `SequenceRecord` JSONL payloads (git-ignored).
- `manifests/`: 57 small JSON provenance manifests recording source URLs, pinned Hugging Face commits, licenses, SHA-256 checksums, and official partition counts (tracked).
- `pretrain_sources.json`: Exact 115-source, 39-species pretraining registry (38 DNA assemblies and 77 cDNA/ncRNA collections).
- `eval_extra_sources.json`: Pinned benchmark dataset revisions.

See [`../docs/data_contract.md`](../docs/data_contract.md) for the canonical `SequenceRecord` schema, Rfam homology-cluster splitting, and 31-mer decontamination rules.

## Preparing Public Benchmarks

Benchmark adapters preserve official train/validation/test splits without reshuffling:

```bash
helix prepare --source gue --task prom_core_all --out helix_model/data
helix prepare --source genomic_benchmarks --task human_nontata_promoters --out helix_model/data
helix prepare --source nt --task splice_sites_all --out helix_model/data
helix prepare --source beacon --task noncoding_rna_family --out helix_model/data
helix prepare --source rfam --task RF00001,RF00005 --out helix_model/data
```

## Building and Decontaminating the Joint Pretraining Corpus

```bash
python helix_model/scripts/prepare_joint_corpus.py \
  --sources helix_model/data/pretrain_sources.json \
  --out helix_model/data/processed/joint_dna_rna_pretrain_v1.jsonl \
  --manifest-out helix_model/data/manifests/joint_dna_rna_pretrain_v1.json \
  --window 4094 --stride 4094 --max-n-fraction 0.05 --sample-seed 0

python helix_model/scripts/decontaminate.py \
  --corpus helix_model/data/processed/joint_dna_rna_pretrain_v1.jsonl \
  --eval-dir helix_model/data/processed \
  --out helix_model/data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl \
  --k 31 --min-containment 0.5
```
