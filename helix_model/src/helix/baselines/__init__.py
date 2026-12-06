"""External-baseline fine-tuning on HELIX's prepared evaluation sets.

A tuned one-hot CNN trained from scratch, and pretrained Hugging Face models (Caduceus-PS,
Nucleotide Transformer v2 50M, DNABERT-2, HyenaDNA, LDARNet-2M, RiNALMo-micro, RNA-FM)
fine-tuned with a linear head, all scored on the official test split and on the
deduplicated test split. Run with ``python -m helix.baselines --help``.

Importing this package pulls in only the registry; torch, scikit-learn, transformers and
peft are imported by the modules that need them.
"""

from helix.baselines.registry import MODELS, MODES, ModelSpec, get_spec

__all__ = ["MODELS", "MODES", "ModelSpec", "get_spec"]
