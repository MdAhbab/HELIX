# HELIX: Motif-Conditioned Dynamic Compression for Joint DNA and RNA Sequence Modeling

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](helix_model/pyproject.toml)

**HELIX** is a 47.92M-parameter joint DNA and RNA sequence encoder built on motif-conditioned dynamic compression. It encodes double-stranded DNA and single-stranded RNA in one unified vocabulary while keeping thymine (`T`) and uracil (`U`) distinct, enforcing exact reverse-complement symmetry on DNA, preserving 5'-to-3' polarity on RNA, and allowing post-pretraining control over token granularity via an inference or fine-tuning compression override (`r`).

---

## Architecture Overview

```text
Nucleotide sequence (DNA T / RNA U, up to 4,096 bp)
  ├──► Base + Modality + Strand embeddings (d = 512)
  │      └──► Multi-scale depthwise-separable Conv1D front end (widths 3, 5, 7, 11, 15)
  ├──► 256 Trainable Log-Odds PWMs (192 JASPAR 2024 + 64 Ray2013, width 15)
  │      └──► Dual-strand max on DNA; 5'-to-3' directional scan on RNA
  ▼
Modality-Conditional Dynamic Chunking Router (target N = 4, ceiling 12x, entropy-aware)
  ├──► Exact reverse-complement boundary mirror symmetry on DNA (F1 = 1.000)
  └──► Directional 5'-to-3' routing on RNA (F1 = 0.281)
  ▼
Confidence-Weighted Chunk Pooling + Max+Mean PWM FiLM Modulation + Intra-Segment Offsets
  ▼
12-Block Hybrid Backbone (d = 512, RMSNorm, QK-Norm, LayerScale 0.1, SwiGLU 2.67x)
  └──► 8 Parameter-Tied Bidirectional Mamba Blocks + 4 Rotary Local-Attention Blocks (half-window 256)
  ▼
Bidirectional Boundary-EMA Expansion + Gated Skip + Width-7 Convolutional U-Net Refiner
  ▼
Pretraining Objective: Span-MLM + Stop-Gradient Latent JEPA + Weak Motif Prediction + Per-Modality Ratio Loss
```

Key design properties, validated across 80 controlled single-GPU T4 ablations (including a 3-seed column-shuffled PWM control):

- **Unified DNA/RNA vocabulary with biophysical symmetry:** Enforces exact mirror equivariance on DNA boundaries (`F1 = 1.000`, pooled cosine `0.908`) while preserving RNA 5'-to-3' polarity (`F1 = 0.281`, pooled cosine `0.426`). After fine-tuning, HELIX achieves the highest forward-versus-RC prediction correlation among all non-RCPS baselines on DeepSTARR (`r = 0.896` and `0.954`) while letting directional promoters learn 5'-to-3' strand orientation.
- **Trainable database-primed motif bank:** 256 width-15 log-odds PWMs initialized from JASPAR 2024 (75%) and Ray2013 RNAcompete (25%) modulate segments via bounded Max+Mean FiLM; `255 / 256` filters remain active and export seqlet motifs in MEME format. Permuting columns within initialized PWMs (preserving exact per-filter IC, base composition, and width) lowers 6,000-step 18-task probe MCC from `0.525 ± 0.004` to `0.520 ± 0.003` (`-0.006` overall, `-0.010` on RNA; 3 seeds).
- **Latent pretraining without dispersion losses:** HELIX trains with span-MLM and stop-gradient latent JEPA, omitting VICReg, SIGReg, and InfoNCE. Its embedding effective rank is roughly three times that of an internal 22.9M InfoNCE/LayerNorm ablation (`190.6` vs `64.9` on BEACON ncRNA).
- **Post-pretraining resolution control:** An override knob `r` trades compression for finer base resolution at inference or fine-tuning time without further pretraining. Across 3 seeds, validation selects `r = 1.5` on every BEACON ncRNA seed (`0.940 -> 0.957` MCC) and lifts 4-assay regression mean `R^2` to `0.535`.

---

## Benchmark Results

HELIX (`helix-final-v2c-jepa-seed0`, `47,918,377` parameters) was pretrained for `65,000` steps (`2,780,182,089` nucleotides) on 115 sources: genomic DNA, cDNA, and ncRNA for 38 multi-kingdom species from Ensembl 116 and Ensembl Genomes 63 (38 DNA and 76 RNA sources), plus the multi-species RNAcentral active set (release 28). Every window was screened by canonical 31-mer containment against all evaluation benchmarks.

### 1. Held-Out Pretraining, Frozen Probe, and Inference Efficiency

| Metric | Value | Notes |
|---|---|---|
| Held-out species `final_test` MLM loss | `1.2582` (`41.17%` acc) | fp32, motif loss `0.2972`, total `1.3738` |
| 18-task frozen linear probe MCC (`final.pt`, fp32) | **`0.5719`** | dedup `0.5663`, DNA-16 `0.5401`, RNA-2 `0.8258`, fp16 `0.5704` |
| Frozen probe gain over 22.9M InfoNCE/LN ablation (`0.5217`) | **`+0.0502`** | `best.pt` matches `final.pt` (`0.5719`, delta `0.0000`) |
| Tesla T4 fp16 throughput (`L = 1,024`, batch 8) | `55,796` bases/s | `146.5` ms latency, `0.664` GB peak VRAM |
| Tesla T4 fp16 throughput (`L = 4,096`, batch 8) | `57,536` bases/s | `569.2` ms latency, `1.695` GB peak VRAM |

### 2. Eighteen-Task Matched Fine-Tuning (Official Test MCC)

All models trained under the same 3,000-step T4 fp16 recipe (`batch = 32`), with tuning budgets disclosed: HELIX chose its learning rate per task on validation MCC and ran three seeds; the 22.9M InfoNCE/LN ablation used the same grid at seed 0; each pretrained external baseline ran once at one default learning rate; the one-hot CNN used a 2 x 2 grid of learning rate and dropout over three seeds. Paired deltas and two-sided Wilcoxon `p`-values compare HELIX (3-seed mean) against each baseline on shared tasks.

| Model | Params | All-18 Mean | DNA-16 Mean | RNA-2 Mean | Paired Delta | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|
| **HELIX (3-seed)** | **47.9M** | **0.7229** | **0.6931** | **0.9612** | - | - |
| HELIX (seed 0) | 47.9M | 0.7301 | 0.7009 | 0.9641 | - | - |
| InfoNCE/LN Abl. (40k) | 22.9M | 0.6767 | 0.6431 | 0.9458 | `+0.0462` | `0.0003` |
| DNABERT-2 | 117.0M | 0.7554 | 0.7300 | 0.9589 | `-0.0325` | `0.0056` |
| Caduceus-PS (17 tasks)* | 7.7M | 0.7477 | 0.7250 | 0.9175 | `-0.0150` | `0.0887` |
| LDARNet-2M | 2.5M | 0.7333 | 0.7056 | 0.9545 | `-0.0103` | `0.1674` |
| NT-v2-50M | 55.9M | 0.7114 | 0.6851 | 0.9219 | `+0.0115` | `0.6705` |
| One-hot CNN | 0.5M | 0.6957 | 0.6608 | 0.9749 | `+0.0272` | `0.0665` |
| HyenaDNA-S | 4.1M | 0.6104 | 0.5894 | 0.7783 | `+0.1126` | `< 1e-4` |
| RNA-FM (RNA-only) | 99.5M | - | - | 0.9784 | `-0.0172` | n/a |
| RiNALMo (RNA-only) | 33.5M | - | - | 0.9775 | `-0.0163` | n/a |

*\*Caduceus-PS ran out of memory on `dummy_mouse_enhancers_ensembl` (evaluated on 17 tasks).*

### 3. Continuous Regulatory Regression (Matched 3-Seed Validation-Selected LR Search, Test R^2)

All seven fine-tuned models ran a matched 3-seed validation learning-rate search (1,200 steps with early stopping, selecting per seed on validation Spearman `rho`): HELIX searched `{1e-4, 3e-4}`; DNABERT-2 and NT-v2-50M searched `{3e-5, 1e-4, 3e-4}`; LDARNet-2M, HyenaDNA-S, One-hot CNN, and Caduceus-PS searched `{1e-4, 3e-4, 1e-3}`.

| Model | 4-Assay Mean | BEACON APA (RNA) | BEACON MRL (RNA) | DeepSTARR Dev (DNA) | DeepSTARR HK (DNA) |
|---|---:|---:|---:|---:|---:|
| **HELIX (Val-Selected `r`)** | **0.535** | `0.783 ± 0.026` | **`0.689 ± 0.012`** | `0.228 ± 0.007` | `0.440 ± 0.004` |
| **HELIX (Natural)** | 0.528 | **`0.789 ± 0.016`** | `0.674 ± 0.027` | `0.225 ± 0.008` | `0.425 ± 0.026` |
| LDARNet-2M | 0.510 | `0.733 ± 0.016` | `0.680 ± 0.017` | **`0.240 ± 0.017`** | `0.385 ± 0.004` |
| DNABERT-2 | 0.499 | `0.701 ± 0.024` | `0.658 ± 0.014` | `0.197 ± 0.028` | **`0.442 ± 0.019`** |
| NT-v2-50M | 0.469 | `0.773 ± 0.012` | `0.574 ± 0.010` | `0.180 ± 0.020` | `0.350 ± 0.004` |
| HyenaDNA-S | 0.461 | `0.741 ± 0.006` | `0.619 ± 0.010` | `0.174 ± 0.017` | `0.309 ± 0.011` |
| One-hot CNN | 0.419 | `0.681 ± 0.019` | `0.613 ± 0.024` | `0.165 ± 0.005` | `0.218 ± 0.011` |
| Caduceus-PS | 0.413 | `0.720 ± 0.028` | `0.334 ± 0.017` | `0.202 ± 0.001` | `0.395 ± 0.017` |

### 4. Multi-Seed Resolution Adaptation, Long Context, and Post-FT Strand Consistency

- **BEACON ncRNA (`max_nt = 1,022`, 3 seeds):** Validation selects `r = 1.5` on all 3 seeds, lifting test MCC from `0.940 ± 0.004` (natural) to **`0.957 ± 0.005`** (`+0.017`), matching RiNALMo (`0.958`) and exceeding the CNN (`0.953`).
- **Native 4,094-bp mouse enhancers (`dummy_mouse_enhancers_ensembl`, 3 seeds):** Extending context from 1,022-bp truncation (`0.558 ± 0.028` natural) to 4,094 bp raises natural-routing test MCC by **`+0.055`** to `0.613 ± 0.009` (`r = 1.5`: `0.616 ± 0.032`, `r = 4.0`: `0.590 ± 0.021`). Test-time RC averaging further lifts 4,094-bp mouse enhancers from `0.640` to `0.662` (`+0.023`).
- **Post-fine-tuning reverse-complement consistency (75 fine-tuned checkpoints):** On DeepSTARR Dev and HK, HELIX leads all non-RCPS baselines in forward-versus-RC prediction Pearson correlation (`r = 0.896` and `0.954`, vs `0.837 / 0.898` for DNABERT-2 and `0.693 / 0.800` for NT-v2-50M; algebraic RCPS Caduceus-PS achieves `0.9999 / 0.9998`). Across 5 strand-symmetric DNA classification tasks, HELIX averages `r = 0.895` and `9.9%` flips, while on directional non-TATA promoters RC averaging degrades every non-RCPS model (`HELIX -0.112`), confirming task-appropriate strand polarity learning.

---

## Installation and Quickstart

HELIX requires Python 3.10+ and PyTorch 2.2+. All core modules and unit tests run on CPU without custom CUDA kernels (falling back automatically from fused `mamba-ssm` to a chunked portable PyTorch selective scan).

```bash
git clone https://github.com/MdAhbab/HELIX.git
cd HELIX

python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -e "helix_model[dev]"
```

Optional extras:

```bash
pip install -e "helix_model[data,interpret,logging]"  # Dataset adapters, motif logos, TensorBoard/W&B
pip install -e "helix_model[baselines]"               # DNA external baselines (transformers<5)
# Optional CUDA-accelerated Mamba kernels (build against installed PyTorch):
pip install --no-build-isolation mamba-ssm causal-conv1d
```

Verify installation and run the synthetic CPU smoke pipeline:

```bash
helix env
pytest -q helix_model/tests
python helix_model/scripts/smoke.py --steps 20
```

---

## Pretrained Checkpoints and Zenodo Archive

Pretrained weights, exported MEME motifs (`filters.meme`, `seqlets.meme`), full training logs, corpus decontamination and 57 benchmark manifests, and canonical evaluation records are archived on Zenodo under Apache 2.0 (see `README_ZENODO.md` and `SHA256SUMS.txt` in the Zenodo release).

After downloading and verifying `SHA256SUMS.txt`:

```python
import torch
from helix.build import build_model
from helix.config.schema import HelixConfig

payload = torch.load(
    "checkpoints/helix-final-v2c-jepa-seed0__final.pt",
    map_location="cpu",
    weights_only=False,
)
cfg = HelixConfig.from_dict(payload["config"])
cfg.model.backbone.ssm_backend = "auto"  # uses fused mamba-ssm on CUDA if available, else portable scan
model = build_model(cfg, initialize_motifs=False)
model.load_state_dict(payload["model"], strict=True)
model.eval()
```

---

## Reproducing Pretraining, Evaluation, and Paper Artifacts

```bash
# 1. Prepare public downstream benchmarks (writes processed JSONL + SHA-256 manifests)
helix prepare --source gue --task prom_core_all --out helix_model/data
helix prepare --source genomic_benchmarks --task human_nontata_promoters --out helix_model/data
helix prepare --source nt --task splice_sites_all --out helix_model/data
helix prepare --source beacon --task noncoding_rna_family --out helix_model/data
helix prepare --source rfam --task RF00001,RF00005 --out helix_model/data

# 2. Build and 31-mer decontaminate the 115-source joint corpus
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

# 3. Pretrain HELIX (47.92M params, WSD + 4,096-bp extension)
helix train --config g4_helix_final_jepa \
  --data helix_model/data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl \
  --run-name helix-final-v2c-jepa-seed0 --steps 65000

# 4. Evaluate held-out species perplexity, frozen probes, and export MEME motifs
helix validate --config g4_helix_final_jepa --run-name helix-final-v2c-jepa-seed0 --tag final
helix final-test --config g4_helix_final_jepa --run-name helix-final-v2c-jepa-seed0 --tag final
helix motif-export --config g4_helix_final_jepa --run-name helix-final-v2c-jepa-seed0 --tag final

# 5. Matched fine-tuning (HELIX and external baselines)
python -m helix.baselines --help

# 6. Aggregate canonical results and rebuild manuscript figures/tables
python cloud/aggregate_phase4_master.py
python cloud/build_ismb_figures_and_tables.py
python cloud/build_ismb_fig5.py
python cloud/build_ismb_supplementary.py
```

---

## Repository Structure

```text
HELIX/
├── README.md                                 # Project overview, benchmark results, and reproduction guide
├── CITATION.cff                              # Citation metadata
├── LICENSE                                   # Apache License 2.0
├── helix_model/                              # Installable `helix` Python package
│   ├── pyproject.toml                        # Package metadata, dependencies, ruff/mypy/pytest config
│   ├── configs/                              # YAML profiles (g4_helix_final_jepa, g4_v2_medium, t4_ablation, tiny, ...)
│   ├── data/
│   │   ├── pretrain_sources.json             # 115-source corpus registry (38 species + RNAcentral) with URLs and licenses
│   │   ├── eval_extra_sources.json           # Pinned Hugging Face benchmark dataset commits
│   │   └── manifests/                        # Pretraining decontamination + 57 benchmark manifests (SHA-256 and counts)
│   ├── docs/                                 # Model card, data card, data contract, and reproducibility guarantees
│   ├── scripts/                              # Corpus construction, 31-mer decontamination, smoke test, table scripts
│   ├── src/helix/                            # Core encoder, router, PWM bank, training, PEFT, eval, baselines, CLI
│   └── tests/                                # Unit and integration test suite
└── cloud/                                    # Reproducible runners, analysis, and manuscript figure/table builders
    ├── aggregate_phase4_master.py            # Aggregates canonical evaluation reports into master JSON/Markdown
    ├── analyze_ablations.py                  # Statistical analysis across controlled T4 ablations
    ├── build_ismb_figures_and_tables.py      # Generates vector manuscript figures from canonical JSON outputs
    ├── build_ismb_fig5.py                    # Generates per-task delta, SNP sensitivity, and PWM seqlet logo figure
    ├── build_ismb_svg_diagrams.py            # Generates architecture and graphical abstract vector diagrams
    ├── build_ismb_supplementary.py           # Generates Supplementary Information tables from canonical JSON
    ├── colab/                                # A100/G4 pretraining driver and notebook
    └── kaggle/                               # Self-contained evaluation, baseline, ablation, and diagnostic runners
```

---

## Citation

If you use HELIX in your research, please cite:

```bibtex
@inproceedings{khan2027helix,
  title     = {HELIX: Motif-Conditioned Dynamic Compression for Joint DNA and RNA Sequence Modeling},
  author    = {Khan, Md Ahbab Hamid and Azim, Riasat},
  booktitle = {Bioinformatics (ISMB Proceedings)},
  year      = {2027},
  url       = {https://github.com/MdAhbab/HELIX}
}
```

---

## License

Source code is released under the [Apache License 2.0](LICENSE). Pretraining genomes, transcriptomes, and downstream benchmark datasets retain their respective upstream licenses as recorded in [`helix_model/data/pretrain_sources.json`](helix_model/data/pretrain_sources.json) and [`helix_model/data/manifests/`](helix_model/data/manifests/).
