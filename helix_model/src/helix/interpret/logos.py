"""Optional sequence-logo rendering for exported PWMs.

Uses ``logomaker`` when installed (proper letter glyphs), else falls back to a
matplotlib heatmap of the PWM, else no-ops. Logos are a convenience artifact; the
MEME files and metrics are the primary, dependency-free outputs.
"""

from __future__ import annotations

from pathlib import Path

from helix.interpret.pwm import PWM


def save_logo(pwm: PWM, path: str | Path) -> bool:
    """Render a sequence logo for ``pwm`` to ``path``. Returns True if written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import logomaker  # type: ignore
        import matplotlib.pyplot as plt
        import pandas as pd

        ic = pwm.information_content()
        df = pd.DataFrame(pwm.probs * ic[:, None], columns=list("ACGT"))
        fig, ax = plt.subplots(figsize=(max(2, pwm.probs.shape[0] * 0.3), 2))
        logomaker.Logo(df, ax=ax)
        ax.set_title(pwm.name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return True
    except Exception:
        return _heatmap_fallback(pwm, path)


def _heatmap_fallback(pwm: PWM, path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(max(2, pwm.probs.shape[0] * 0.3), 1.6))
        ax.imshow(pwm.probs.T, aspect="auto", cmap="viridis")
        ax.set_yticks(range(4))
        ax.set_yticklabels(list("ACGT"))
        ax.set_xlabel("position")
        ax.set_title(pwm.name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return True
    except Exception:
        return False
