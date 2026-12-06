# `helix`: Motif-Conditioned Dynamic Compression for Joint DNA and RNA Sequence Modeling

The `helix` Python package implements the HELIX model architecture, pretraining and fine-tuning engines, benchmark adapters, representation diagnostics, and motif export tools. See the [repository README](../README.md) for verified benchmark results, Zenodo checkpoint instructions, and end-to-end reproduction commands.

## Architecture Modules (`src/helix/`)

- `model/embeddings.py`: Unified DNA/RNA base (`A, C, G, T, U, N`), modality, and strand embeddings.
- `model/motif_conv.py`: Multi-scale depthwise-separable convolutional front end (widths 3, 5, 7, 11, 15).
- `model/motif_init.py` & `interpret/`: 256 trainable log-odds PWM filters primed from JASPAR 2024 and Ray2013, with dual-strand scanning on DNA, directional scanning on RNA, gradient attribution, and MEME export (`filters.meme`, `seqlets.meme`).
- `model/tokenizer.py`: Modality-conditional dynamic-chunking boundary router (exact reverse-complement symmetry on DNA, directional polarity on RNA), confidence-weighted chunk pooling, Max+Mean PWM FiLM modulation, intra-segment offset embeddings, post-pretraining compression override `r`, and bidirectional boundary-EMA expansion with a width-7 gated U-Net refiner.
- `model/backbone.py`, `model/ssm.py`, `model/attention.py`: Hybrid bidirectional Mamba and rotary local-attention blocks with RMSNorm, QK-Norm, LayerScale, and SwiGLU feed-forward layers.
- `train/`: Deterministic data stream with exact cursor/RNG checkpointing, WSD learning-rate schedule, span-MLM, stop-gradient latent JEPA, weak motif prediction, and per-modality ratio losses.
- `baselines/`: Unified fine-tuning and evaluation harness covering HELIX, DNABERT-2, Caduceus-PS, LDARNet, NT-v2-50M, HyenaDNA, One-hot CNN, RNA-FM, and RiNALMo.
- `eval/`: Linear probes, matched fine-tuning metrics (MCC, AUROC, Macro-F1, R^2, Spearman, Pearson, RMSE), seven representation diagnostic suites, and throughput/VRAM profiling.
- `peft/`: LoRA continual-learning adapters with isolated, shared, and gated expert routing.

## Key Configuration Profiles (`configs/`)

| Profile | Blocks (BiMamba + Local Attn) | Width | Max Length | Parameters | Role |
|---|---:|---:|---:|---:|---|
| `g4_helix_final_jepa` | 12 (8 + 4) | 512 | 4,096 | 47.92M | Flagship HELIX-Final encoder (+JEPA, `N = 4`, no SIGReg) |
| `g4_helix_final` | 12 (8 + 4) | 512 | 4,096 | 47.90M | MLM-only reference at flagship scale |
| `g4_final` / `research_16gb` | 10 (8 + 2) | 384 | 4,096 | 22.90M | HELIX-v1 reference architecture |
| `t4_ablation` | 6 (4 + 2) | 384 | 1,024 | ~11M | Controlled single-GPU T4 ablation screening |
| `tiny` | 2 (1 + 1) | 64 | 128 | 0.15M | CPU unit tests and smoke verification |

## Installation and Verification

```bash
pip install -e "helix_model[dev]"
helix env
pytest -q helix_model/tests
python helix_model/scripts/smoke.py --steps 20
```

## Documentation

- [`docs/model_card.md`](docs/model_card.md): Architecture summary, intended use, and scope limits.
- [`docs/data_card.md`](docs/data_card.md): Pretraining corpus, benchmark adapters, and splitting policy.
- [`docs/data_contract.md`](docs/data_contract.md): Canonical `SequenceRecord` schema, Rfam clustering, and 31-mer decontamination.
- [`docs/reproducibility.md`](docs/reproducibility.md): Deterministic resume guarantees and canonical result schema.

## Responsible Use

HELIX is an open research encoder intended for biological sequence analysis, regulatory prediction, and motif discovery. It is not a clinical or diagnostic device, and generative design of hazardous biological sequences is strictly out of scope.
