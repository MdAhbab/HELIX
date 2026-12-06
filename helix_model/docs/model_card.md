# Model Card: HELIX

## Overview

HELIX (`helix-final-v2c-jepa-seed0`) is a 47,918,377-parameter joint DNA and RNA sequence encoder built on motif-conditioned dynamic compression. It encodes genomic DNA and RNA transcripts in a single shared vocabulary while keeping thymine (`T`) and uracil (`U`) distinct, enforcing exact reverse-complement symmetry on DNA, and preserving 5'-to-3' polarity on RNA.

## Intended Use

- **Primary use:** Sequence representation learning, regulatory classification, quantitative regulatory regression (polyadenylation, translation efficiency, enhancer activity), motif discovery, and single-base variant sensitivity analysis across DNA and RNA inputs up to 4,096 bp.
- **Secondary use:** Post-pretraining resolution adaptation via the compression override knob `r` and parameter-efficient fine-tuning via LoRA adapters.

## Out-of-Scope and Limitations

- **Context horizon:** Pretrained up to 4,096 bp (`61,750` steps at 1,024 bp followed by `3,250` steps at 4,096 bp). Distal regulatory interactions beyond 4 kb are outside scope.
- **Pretraining seed count:** The 65,000-step pretraining run used one seed (`seed0`); statistical uncertainty is characterized via 3-seed downstream fine-tuning and multi-seed T4 ablation cohorts (80 runs total).
- **Half-precision learning rates:** RMSNorm, QK-Norm, and LayerScale stabilize fp16 fine-tuning at `1e-4` and `3e-4` across all 18 classification tasks, while `1e-3` still diverges on 11 of 18 tasks.
- **Unsupervised corpus labels:** The pretraining corpus carries no functional or structural annotations, so supervised alignment, continual adapters, and explicit RNA secondary-structure losses stayed inactive during pretraining.
- **Safety:** Not a clinical or diagnostic device. Generative design of hazardous biological sequences is out of scope.

## Architecture Summary

- **Input and PWM bank:** Base + modality + strand embeddings (`d = 512`), 5 parallel depthwise-separable convolutions (widths 3, 5, 7, 11, 15), and 256 trainable width-15 log-odds PWM filters initialized from JASPAR 2024 (75%) and Ray2013 RNAcompete (25%).
- **Modality-conditional router:** Dynamic chunking targeting `N = 4` (ceiling `12x`, entropy-aware threshold shift) with exact DNA reverse-complement mirror symmetrization (`F1 = 1.000`) and directional RNA routing (`F1 = 0.281`).
- **Backbone and expansion:** 12 pre-normalized residual blocks (`d = 512`: 8 bidirectional Mamba blocks + 4 eight-head rotary local-attention blocks with window 256, RMSNorm, QK-Norm, LayerScale 0.1, SwiGLU 2.67x), followed by bidirectional boundary-EMA expansion, gated skip merge, and a width-7 gated convolutional U-Net refiner.
- **Pretraining objective:** Span-MLM (`15%` masking, geometric mean span 3) + stop-gradient latent JEPA (`lambda = 0.1`) + weak motif loss (`lambda = 0.05`) + per-modality compression ratio loss (`lambda = 0.1`). VICReg and SIGReg were removed after controlled ablations showed embedding rank collapse.

## Training Data

Pretrained for 65,000 steps (`2,780,182,089` nucleotides) on 115 sources: genomic DNA, cDNA, and ncRNA for 38 multi-kingdom species from Ensembl 116 and Ensembl Genomes 63 (38 DNA and 76 RNA sources), plus the multi-species RNAcentral active set (release 28), recorded in [`data/pretrain_sources.json`](../data/pretrain_sources.json). Windows are non-overlapping 4,094-bp segments, exactly deduplicated, and audited against all evaluation suites via canonical 31-mer containment (discarding windows sharing >= 50% distinct 31-mers). Whole species are withheld for validation and test perplexity.

## Summary Metrics

- **Held-out species `final_test` (fp32):** MLM loss `1.2582` (`41.17%` accuracy), motif loss `0.2972`.
- **18-task frozen linear probe MCC (fp32):** `0.5719` (deduplicated `0.5663`, DNA-16 `0.5401`, RNA-2 `0.8258`).
- **18-task 3-seed fine-tuning MCC:** `0.7229` (`+0.0462` vs 22.9M InfoNCE/LN ablation, Wilcoxon `p = 0.0003`). Pretrained baselines ran one seed at a default learning rate; DNABERT-2 scores higher (`0.755`, `p = 0.0056`).
- **4 continuous regression assays (matched 3-seed validation-selected LR search across 7 models):** HELIX leads 4-assay mean test `R^2` at `0.528` (natural) and `0.535` (val-selected `r`) ahead of LDARNet-2M (`0.510`) and DNABERT-2 (`0.499`). Natural routing: BEACON APA `0.789 ± 0.016`, BEACON MRL `0.674 ± 0.027`, DeepSTARR Dev `0.225 ± 0.008`, DeepSTARR HK `0.425 ± 0.026`.
- **Multi-seed resolution adaptation & 4,094-bp context (3 seeds):** BEACON ncRNA rises from `0.940 ± 0.004` (natural) to `0.957 ± 0.005` (`r = 1.5` selected on 3/3 seeds). Native 4,094-bp mouse enhancers rise from `0.558 ± 0.028` (1,022-bp truncation) to `0.613 ± 0.009` natural (`+0.055`).
- **Post-fine-tuning reverse-complement consistency:** Highest forward-vs-RC prediction correlation among non-RCPS baselines on DeepSTARR (`r = 0.896` and `0.954`); `r = 0.895` and `9.9%` flips across 5 strand-symmetric DNA classification tasks.
- **Column-shuffled PWM control (6,000 steps, 3 seeds):** Real PWMs `0.525 ± 0.004` vs column-shuffled PWMs `0.520 ± 0.003` (`+0.006` overall, `+0.010` on RNA).
- **Motifs:** `255 / 256` active filters exported in MEME format (`filters.meme`, `seqlets.meme`).
