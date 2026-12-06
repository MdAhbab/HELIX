"""HELIX: a joint DNA/RNA genomic foundation model.

HELIX is a hierarchical, efficient, local-motif-aware, invariant and extensible
foundation model that processes DNA and RNA under a single unified backbone. The
package implements the architecture described in ``paper/main.tex`` (beside this repository):

    embeddings -> multi-scale motif convolutions -> differentiable dynamic-chunking
    tokenizer (H-Net) -> hybrid BiMamba/SSM + periodic sparse attention backbone ->
    boundary-guided expansion + local residual -> multi-task heads

together with the composite pre-training objective, exact-resume trainer,
LoRA-based continual learning, evaluation suite, and motif interpretability.

The public surface is intentionally small; import submodules directly for the rest.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
