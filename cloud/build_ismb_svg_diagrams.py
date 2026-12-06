#!/usr/bin/env python3
"""Build ultra-visual, pictogram-rich, minimal-text SVG + PDF vector diagrams for HELIX:
1. graphical_abstract.svg / graphical_abstract.pdf (high-efficiency 3-zone visual story)
2. helix_architecture.svg / helix_architecture.pdf (rich visual tensor/kernel/matrix/wave glyphs, minimal text)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle, Arc
import numpy as np

NAVY = "#1B365D"
NAVY_LIGHT = "#E8EEF6"
TEAL = "#0D7C8C"
TEAL_LIGHT = "#E6F4F6"
AMBER = "#C87A0A"
AMBER_LIGHT = "#FEF5E7"
CORAL = "#C04830"
CORAL_LIGHT = "#FDEEEB"
SLATE_BG = "#F8FAFC"
SLATE_BORDER = "#CBD5E1"
CHARCOAL = "#0F172A"
MUTED = "#475569"
WHITE = "#FFFFFF"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def rbox(ax, x, y, w, h, fc=WHITE, ec=SLATE_BORDER, lw=1.1, r=0.14, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.6, ls="-", style="-|>", rad=0.0, z=6):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=11, linewidth=lw, linestyle=ls,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=z,
    )
    ax.add_patch(a)
    return a


def draw_dna_helix(ax, cx, cy, w=1.9, h=0.62):
    t = np.linspace(0, 2.0 * np.pi, 120)
    xs = cx - w / 2 + (t / (2.0 * np.pi)) * w
    y1 = cy + (h / 2) * np.sin(t)
    y2 = cy - (h / 2) * np.sin(t)
    for ti in np.linspace(0.25, 2.0 * np.pi - 0.25, 11):
        xi = cx - w / 2 + (ti / (2.0 * np.pi)) * w
        ya = cy + (h / 2) * np.sin(ti)
        yb = cy - (h / 2) * np.sin(ti)
        ax.plot([xi, xi], [ya, yb], color=TEAL, lw=1.4, alpha=0.75, zorder=3)
    ax.plot(xs, y1, color=NAVY, lw=2.6, solid_capstyle="round", zorder=4)
    ax.plot(xs, y2, color=TEAL, lw=2.6, solid_capstyle="round", zorder=4)


def draw_rna_hairpin(ax, cx, cy, h=0.95):
    stem_h = h * 0.56
    r = h * 0.23
    gap = 0.23
    base_y = cy - h / 2
    ax.plot([cx - gap - 0.24, cx - gap], [base_y, base_y], color=AMBER, lw=2.5, solid_capstyle="round", zorder=4)
    ax.plot([cx + gap, cx + gap + 0.24], [base_y, base_y], color=AMBER, lw=2.5, solid_capstyle="round", zorder=4)
    ax.plot([cx - gap, cx - gap], [base_y, base_y + stem_h], color=AMBER, lw=2.5, solid_capstyle="round", zorder=4)
    ax.plot([cx + gap, cx + gap], [base_y, base_y + stem_h], color=AMBER, lw=2.5, solid_capstyle="round", zorder=4)
    ang = np.linspace(-0.22 * np.pi, 1.22 * np.pi, 80)
    lx = cx + (r * 1.15) * np.cos(ang)
    ly = (base_y + stem_h + r * 0.65) + r * np.sin(ang)
    ax.plot(lx, ly, color=AMBER, lw=2.5, solid_capstyle="round", zorder=4)
    for frac in [0.16, 0.36, 0.56, 0.76, 0.94]:
        yy = base_y + frac * stem_h
        ax.plot([cx - gap + 0.04, cx + gap - 0.04], [yy, yy], color=CORAL, lw=1.4, alpha=0.85, zorder=3)


def draw_seq_strip(ax, x0, y0, w, h, bases, colors, z=4, font_size=7.0):
    n = len(bases)
    bw = w / n
    for i, (b, col) in enumerate(zip(bases, colors)):
        rbox(ax, x0 + i * bw + 0.015, y0, bw - 0.03, h, fc=col, ec=WHITE, lw=0.6, r=0.04, z=z)
        if b:
            ax.text(x0 + (i + 0.5) * bw, y0 + h / 2, b, ha="center", va="center",
                    fontsize=font_size, fontweight="bold", color=WHITE, zorder=z + 1)


def draw_motif_logo(ax, cx, cy, w=1.8, h=0.58):
    letters = [("T", 0.48, CORAL), ("A", 0.94, TEAL), ("C", 0.82, NAVY),
               ("G", 0.98, AMBER), ("G", 0.76, AMBER), ("T", 0.62, CORAL)]
    step = w / len(letters)
    x0 = cx - w / 2
    ax.plot([x0 - 0.04, x0 + w + 0.04], [cy - h / 2, cy - h / 2], color=MUTED, lw=0.9, zorder=3)
    for i, (ch, ht, col) in enumerate(letters):
        xi = x0 + (i + 0.5) * step
        bh = ht * h
        rbox(ax, xi - step * 0.36, cy - h / 2 + 0.015, step * 0.72, bh, fc=col, ec=WHITE, lw=0.5, r=0.04, z=4)
        ax.text(xi, cy - h / 2 + bh / 2 + 0.01, ch, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=WHITE, zorder=5)


def draw_tensor_grid(ax, x0, y0, w, h, rows=6, cols=4, base_col=NAVY, z=4):
    cw, rh = w / cols, h / rows
    rng = np.random.default_rng(7)
    vals = rng.uniform(0.22, 0.92, size=(rows, cols))
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle(
                (x0 + c * cw, y0 + r * rh), cw - 0.015, rh - 0.015,
                facecolor=base_col, alpha=float(vals[r, c]), edgecolor=WHITE, lw=0.4, zorder=z,
            ))


def draw_banded_attn_grid(ax, x0, y0, size, n=7, z=4):
    cell = size / n
    for r in range(n):
        for c in range(n):
            dist = abs(r - c)
            if dist <= 1:
                fc, al = WHITE, 0.95 if dist == 0 else 0.55
            elif dist == 2:
                fc, al = WHITE, 0.22
            else:
                fc, al = NAVY, 0.25
            ax.add_patch(Rectangle(
                (x0 + c * cell, y0 + (n - 1 - r) * cell), cell - 0.01, cell - 0.01,
                facecolor=fc, alpha=al, edgecolor="none", zorder=z,
            ))


def draw_ssm_wave(ax, x0, y0, w, h, z=4):
    xs = np.linspace(x0, x0 + w, 60)
    y_mid = y0 + h / 2
    y_top = y_mid + 0.28 * h * np.sin(np.linspace(0, 3 * np.pi, 60))
    ax.plot(xs, y_top + 0.14 * h, color="#93C5FD", lw=1.6, zorder=z)
    ax.plot(xs, - (y_top - y_mid) + y_mid - 0.14 * h, color="#FCD34D", lw=1.6, zorder=z)
    arrow(ax, x0, y_mid + 0.16 * h, x0 + w, y_mid + 0.16 * h, color=WHITE, lw=1.1, z=z + 1)
    arrow(ax, x0 + w, y_mid - 0.16 * h, x0, y_mid - 0.16 * h, color="#FDE68A", lw=1.1, z=z + 1)


def draw_slider(ax, x0, x1, y, frac=0.38, z=4):
    rbox(ax, x0, y - 0.055, x1 - x0, 0.11, fc=SLATE_BORDER, ec=MUTED, lw=0.7, r=0.055, z=z)
    rbox(ax, x0, y - 0.055, (x1 - x0) * frac, 0.11, fc=TEAL, ec=TEAL, lw=0.7, r=0.055, z=z + 1)
    ax.add_patch(Circle((x0 + (x1 - x0) * frac, y), 0.11, facecolor=NAVY, edgecolor=WHITE, lw=1.4, zorder=z + 2))


def draw_hourglass(ax, cx, cy, w=0.58, h=0.80, z=4):
    top = Polygon([[cx - w / 2, cy + h / 2], [cx + w / 2, cy + h / 2], [cx, cy + 0.03]],
                  closed=True, facecolor=TEAL_LIGHT, edgecolor=NAVY, lw=1.6, zorder=z)
    bot = Polygon([[cx, cy - 0.03], [cx + w / 2, cy - h / 2], [cx - w / 2, cy - h / 2]],
                  closed=True, facecolor=TEAL, edgecolor=NAVY, lw=1.6, alpha=0.9, zorder=z)
    ax.add_patch(top)
    ax.add_patch(bot)
    ax.plot([cx - w * 0.56, cx + w * 0.56], [cy + h / 2, cy + h / 2], color=NAVY, lw=2.0, zorder=z + 1)
    ax.plot([cx - w * 0.56, cx + w * 0.56], [cy - h / 2, cy - h / 2], color=NAVY, lw=2.0, zorder=z + 1)


def build_graphical_abstract(out_dir: Path) -> None:
    """Compact, ultra-visual, low-text 3-zone Graphical Abstract (no redundant title banner
    so it sits cleanly beneath OUP Bioinformatics's centered 'Graphical Abstract' heading)."""
    fig, ax = plt.subplots(figsize=(13.6, 4.65), dpi=300)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 4.68)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    # 3 Clean Symmetric Zones
    zones = [
        (0.24, 2.74, "1. Joint Input"),
        (3.38, 6.32, "2. HELIX Core (47.9M | 2.78B nt)"),
        (10.10, 3.26, "3. Key Outcomes"),
    ]
    for x, w, title in zones:
        rbox(ax, x, 0.18, w, 4.34, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.16, z=1)
        ax.text(x + w / 2, 4.24, title, fontsize=10.0, fontweight="bold", color=CHARCOAL, ha="center", va="center", zorder=3)
        ax.plot([x + 0.18, x + w - 0.18], [4.00, 4.00], color=SLATE_BORDER, lw=0.9, zorder=2)

    arrow(ax, 2.98, 2.34, 3.38, 2.34, color=NAVY, lw=2.0)
    arrow(ax, 9.70, 2.34, 10.10, 2.34, color=NAVY, lw=2.0)

    # --- ZONE 1: Visual DNA + RNA Pictograms ---
    cx1 = 0.32 + 2.70 / 2
    draw_dna_helix(ax, cx1, 3.40, w=1.82, h=0.56)
    ax.text(cx1, 2.90, "DNA (A C G T)", fontsize=8.8, fontweight="bold", color=NAVY, ha="center")
    arrow(ax, cx1 - 0.55, 2.72, cx1 + 0.55, 2.72, color=TEAL, lw=1.3, style="<->")
    ax.text(cx1, 2.55, "RC-Symmetric", fontsize=7.2, color=TEAL, fontweight="bold", ha="center")

    draw_rna_hairpin(ax, cx1, 1.80, h=0.82)
    ax.text(cx1, 1.18, "RNA (A C G U)", fontsize=8.8, fontweight="bold", color=AMBER, ha="center")
    arrow(ax, cx1 - 0.52, 1.00, cx1 + 0.52, 1.00, color=AMBER, lw=1.3, style="-|>")
    ax.text(cx1, 0.83, "5'→3' Polar", fontsize=7.2, color=AMBER, fontweight="bold", ha="center")

    # Sequence tiles bar at bottom
    draw_seq_strip(ax, 0.56, 0.40, 2.22, 0.28, ["A", "C", "G", "T", "U", "G", "A", "C"],
                   [TEAL, NAVY, AMBER, CORAL, "#EA580C", AMBER, TEAL, NAVY], font_size=6.8)

    # --- ZONE 2: Ultra-Visual Hourglass Core ---
    # 2A: Motif + Dynamic Slicer (left half of Zone 2)
    draw_motif_logo(ax, 4.72, 3.48, w=1.88, h=0.58)
    ax.text(4.72, 3.00, "256 Trainable PWMs", fontsize=8.2, fontweight="bold", color=CHARCOAL, ha="center")
    arrow(ax, 4.72, 2.88, 4.72, 2.56, color=AMBER, lw=1.4)

    # Long strip -> cut lines -> compressed blocks pictogram
    draw_seq_strip(ax, 3.68, 2.26, 2.08, 0.24, [""] * 10,
                   [NAVY, NAVY, TEAL, TEAL, TEAL, AMBER, CORAL, CORAL, NAVY, NAVY], z=4)
    for cx_cut in [4.10, 4.72, 4.93, 5.34]:
        ax.plot([cx_cut, cx_cut], [2.14, 2.60], color=CORAL, lw=1.3, ls="--", zorder=5)
    arrow(ax, 4.72, 2.12, 4.72, 1.82, color=CORAL, lw=1.4)
    # Variable-length chunks
    cur_x = 3.88
    for cw, col in [(0.36, NAVY), (0.50, TEAL), (0.24, AMBER), (0.34, CORAL), (0.34, NAVY)]:
        rbox(ax, cur_x, 1.50, cw - 0.03, 0.26, fc=col, ec=WHITE, lw=0.6, r=0.05, z=4)
        cur_x += cw
    ax.text(4.72, 1.24, "DNA 1.9×  |  RNA 5.7×", fontsize=7.8, fontweight="bold", color=NAVY, ha="center")
    draw_slider(ax, 3.92, 5.52, 0.88, frac=0.40)
    ax.text(4.72, 0.54, "Resolution Knob (r)", fontsize=7.6, fontweight="bold", color=CHARCOAL, ha="center")

    arrow(ax, 5.76, 1.63, 6.26, 2.38, color=NAVY, lw=1.6)

    # 2B: Hybrid Backbone (middle of Zone 2)
    rbox(ax, 6.28, 1.20, 1.72, 2.50, fc=WHITE, ec=NAVY, lw=1.1, ls="--", r=0.12, z=2)
    rbox(ax, 6.44, 2.86, 1.40, 0.64, fc=NAVY, ec=NAVY, lw=0.9, r=0.08, z=3)
    draw_ssm_wave(ax, 6.56, 3.10, 1.16, 0.30, z=4)
    ax.text(7.14, 2.98, "8× BiMamba", fontsize=7.4, fontweight="bold", color=WHITE, ha="center", zorder=5)

    rbox(ax, 6.44, 1.88, 1.40, 0.78, fc=TEAL, ec=TEAL, lw=0.9, r=0.08, z=3)
    draw_banded_attn_grid(ax, 6.55, 2.02, 0.48, n=6, z=4)
    ax.text(7.42, 2.27, "4× Local\nAttn", fontsize=7.4, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)
    ax.text(7.14, 1.48, "[2 Mamba + 1 Attn] ×4", fontsize=6.7, fontweight="bold", color=NAVY, ha="center")
    arrow(ax, 7.14, 2.86, 7.14, 2.66, color=NAVY, lw=1.2)

    # 2C: JEPA + Hourglass Refiner (right of Zone 2)
    rbox(ax, 8.38, 2.86, 1.08, 0.86, fc=AMBER_LIGHT, ec=AMBER, lw=1.2, r=0.10, z=3)
    # Mini twin-circle JEPA glyph
    ax.add_patch(Circle((8.70, 3.44), 0.14, fc=AMBER, ec=WHITE, lw=1.0, zorder=4))
    ax.add_patch(Circle((9.14, 3.44), 0.14, fc=NAVY, ec=WHITE, lw=1.0, zorder=4))
    arrow(ax, 8.84, 3.44, 9.00, 3.44, color=CHARCOAL, lw=1.1, z=5)
    ax.text(8.92, 3.08, "Latent JEPA", fontsize=7.2, fontweight="bold", color=CHARCOAL, ha="center", zorder=5)
    arrow(ax, 8.00, 3.20, 8.38, 3.28, color=CORAL, lw=1.3, ls="--")

    draw_hourglass(ax, 8.92, 1.80, w=0.58, h=0.76, z=4)
    ax.text(8.92, 1.12, "Hourglass +\nGated Refiner", fontsize=7.2, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    arrow(ax, 8.00, 2.15, 8.58, 1.84, color=TEAL, lw=1.5)

    # --- ZONE 3: High-Impact KPI Cards ---
    kpis = [
        (3.16, NAVY, NAVY_LIGHT, "0.723", "18-Task FT MCC", "bars"),
        (2.24, TEAL, TEAL_LIGHT, "0.535 R²", "4-Assay Reg (3-Seed)", "scatter"),
        (1.32, AMBER, AMBER_LIGHT, "1.7 GB", "4,096-bp Inference", "ribbon"),
        (0.40, CORAL, CORAL_LIGHT, "1.00 F1", "DNA RC Symmetry", "mirror"),
    ]
    for cy_b, col, bg, big, sub, icon in kpis:
        rbox(ax, 10.26, cy_b, 2.84, 0.78, fc=WHITE, ec=SLATE_BORDER, lw=1.0, r=0.10, z=3)
        rbox(ax, 10.36, cy_b + 0.10, 0.58, 0.58, fc=bg, ec=col, lw=0.9, r=0.08, z=4)
        icx, icy = 10.65, cy_b + 0.39
        if icon == "bars":
            for k, bh_i in enumerate([0.14, 0.24, 0.32, 0.40]):
                rbox(ax, 10.44 + k * 0.11, cy_b + 0.17, 0.08, bh_i, fc=col if k < 3 else CORAL, ec="none", r=0.01, z=5)
        elif icon == "scatter":
            ax.plot([10.44, 10.86], [cy_b + 0.19, cy_b + 0.59], color=col, lw=1.6, zorder=5)
            for px, py in [(10.48, 0.24), (10.58, 0.32), (10.68, 0.43), (10.80, 0.54)]:
                ax.scatter([px], [cy_b + py], s=12, color=CORAL, zorder=6)
        elif icon == "ribbon":
            rbox(ax, 10.42, icy - 0.07, 0.46, 0.14, fc=AMBER, ec=NAVY, lw=0.8, r=0.04, z=5)
            ax.text(icx, icy + 0.17, "4k bp", fontsize=6.5, fontweight="bold", color=NAVY, ha="center", zorder=6)
        elif icon == "mirror":
            ax.plot([icx, icx], [cy_b + 0.18, cy_b + 0.60], color=MUTED, lw=0.9, ls="--", zorder=5)
            ax.plot([icx - 0.17, icx - 0.04], [icy + 0.10, icy + 0.10], color=NAVY, lw=2.2, zorder=5)
            ax.plot([icx + 0.04, icx + 0.17], [icy + 0.10, icy + 0.10], color=CORAL, lw=2.2, zorder=5)
            ax.plot([icx - 0.17, icx - 0.04], [icy - 0.10, icy - 0.10], color=TEAL, lw=2.2, zorder=5)
            ax.plot([icx + 0.04, icx + 0.17], [icy - 0.10, icy - 0.10], color=TEAL, lw=2.2, zorder=5)

        ax.text(11.10, cy_b + 0.50, big, fontsize=12.5, fontweight="bold", color=col, ha="left", va="center", zorder=5)
        ax.text(11.10, cy_b + 0.21, sub, fontsize=7.6, fontweight="bold", color=CHARCOAL, ha="left", va="center", zorder=5)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out_dir / f"graphical_abstract.{ext}", bbox_inches="tight", dpi=300, facecolor=WHITE)
    plt.close(fig)


def build_architecture_diagram(out_dir: Path) -> None:
    """Pictogram-first, visual-tensor HELIX Model Architecture Schematic (minimal text)."""
    fig, ax = plt.subplots(figsize=(15.2, 6.8), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    # Top Base-Resolution Skip Connection
    ax.plot([3.32, 3.32, 12.14, 12.14], [4.45, 6.26, 6.26, 3.74], color=NAVY, lw=1.8, zorder=5)
    arrow(ax, 12.14, 3.80, 12.14, 3.55, color=NAVY, lw=1.8)
    rbox(ax, 6.45, 6.08, 2.55, 0.36, fc=NAVY_LIGHT, ec=NAVY, lw=0.9, r=0.08, z=6)
    ax.text(7.725, 6.26, "Base Skip  h (L × 512)", fontsize=8.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=7)

    # --- STAGE 1: Input & Multi-Scale Conv ---
    rbox(ax, 0.25, 3.15, 2.95, 2.72, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.14, z=1)
    ax.text(1.725, 5.62, "1. Input & Local Conv", fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center")

    # Visual nucleotide tiles
    draw_seq_strip(ax, 0.42, 4.92, 2.60, 0.32, ["A", "C", "G", "T", "U", "A", "C", "G"],
                   [TEAL, NAVY, AMBER, CORAL, "#EA580C", TEAL, NAVY, AMBER], font_size=7.0)
    ax.text(1.725, 4.74, "Token + Modality + Strand", fontsize=7.0, color=MUTED, ha="center")
    # Multi-scale convolution nested receptive-field arcs
    for rad_k, col_k in [(0.35, TEAL), (0.65, NAVY), (0.98, CORAL)]:
        arc = Arc((1.725, 4.18), rad_k * 2.1, rad_k * 0.72, theta1=0, theta2=180, color=col_k, lw=1.6, zorder=4)
        ax.add_patch(arc)
    ax.text(1.725, 4.02, "DW-Sep Conv (k = 3..15)", fontsize=7.3, fontweight="bold", color=NAVY, ha="center")
    # Feature tensor matrix icon
    draw_tensor_grid(ax, 1.12, 3.30, 1.22, 0.56, rows=4, cols=8, base_col=NAVY, z=4)
    ax.text(2.45, 3.58, "h\nL×512", fontsize=7.0, fontweight="bold", color=NAVY, ha="left", va="center")

    # --- STAGE 2: PWM Motif Track (Visual Logos + Strand Polarity + FiLM) ---
    rbox(ax, 0.25, 0.62, 6.75, 2.22, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.14, z=1)
    ax.text(1.42, 2.60, "2. Trainable PWM Motif Bank (256 × w=15)", fontsize=8.6, fontweight="bold", color=CHARCOAL, ha="left")
    # Drop one-hot arrow cleanly along left margin from base A tile down to PWM bank
    ax.plot([0.56, 0.56], [4.92, 2.38], color=AMBER, lw=1.6, zorder=5)
    arrow(ax, 0.56, 2.48, 0.56, 2.36, color=AMBER, lw=1.6)
    rbox(ax, 0.42, 0.82, 2.66, 1.54, fc=WHITE, ec=AMBER, lw=1.3, r=0.10, z=3)
    draw_motif_logo(ax, 1.75, 1.92, w=2.05, h=0.58)
    # Two strand polarity visual pills
    rbox(ax, 0.56, 1.24, 1.12, 0.30, fc=NAVY_LIGHT, ec=NAVY, lw=0.8, r=0.06, z=4)
    ax.text(1.12, 1.39, "DNA ⇄ Max", fontsize=6.9, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    rbox(ax, 1.82, 1.24, 1.12, 0.30, fc=AMBER_LIGHT, ec=AMBER, lw=0.8, r=0.06, z=4)
    ax.text(2.38, 1.39, "RNA → 5'3'", fontsize=6.9, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    ax.text(1.75, 0.98, "JASPAR 2024 + RNAcompete", fontsize=6.6, color=MUTED, ha="center")

    # Presence head + FiLM modulation glyph (x, +)
    rbox(ax, 3.82, 1.82, 1.12, 0.54, fc=AMBER_LIGHT, ec=AMBER, lw=1.1, r=0.08, z=3)
    ax.text(4.38, 2.09, "Motif Aux", fontsize=7.5, fontweight="bold", color=CHARCOAL, ha="center", va="center", zorder=4)
    rbox(ax, 5.14, 0.94, 1.72, 0.94, fc=AMBER_LIGHT, ec=AMBER, lw=1.2, r=0.10, z=3)
    ax.add_patch(Circle((5.68, 1.56), 0.14, fc=WHITE, ec=AMBER, lw=1.3, zorder=4))
    ax.text(5.68, 1.56, "×", fontsize=9.5, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    ax.add_patch(Circle((6.32, 1.56), 0.14, fc=WHITE, ec=AMBER, lw=1.3, zorder=4))
    ax.text(6.32, 1.56, "+", fontsize=9.5, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)
    ax.text(6.00, 1.16, "Max+Mean FiLM (γ, β)", fontsize=6.6, fontweight="bold", color=CHARCOAL, ha="center")
    arrow(ax, 3.08, 1.72, 3.82, 2.08, color=AMBER, lw=1.4)
    arrow(ax, 3.08, 1.40, 5.14, 1.40, color=AMBER, lw=1.5)

    # --- STAGE 3: Dynamic Chunking Router (Spike Wave + Slicer + Slider) ---
    rbox(ax, 3.68, 3.15, 3.32, 2.72, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.14, z=1)
    ax.text(5.34, 5.62, "3. Dynamic Chunking Router", fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center")
    arrow(ax, 3.20, 4.45, 3.68, 4.45, color=NAVY, lw=1.6)

    # Boundary probability spike plot pictogram
    rbox(ax, 3.86, 4.42, 2.96, 0.96, fc=WHITE, ec=CORAL, lw=1.1, r=0.08, z=3)
    wx = np.linspace(3.98, 6.70, 80)
    wy = 4.52 + 0.08 * np.sin(wx * 6.0)**2
    spikes = [4.46, 5.18, 5.68, 6.22]
    for sp in spikes:
        wy += 0.46 * np.exp(-((wx - sp) / 0.085) ** 2)
    ax.plot(wx, wy, color=CORAL, lw=1.6, zorder=4)
    ax.plot([3.96, 6.72], [4.84, 4.84], color=NAVY, lw=0.9, ls="--", zorder=4)
    ax.text(3.98, 5.21, "p_t (DNA RC-Sym)", fontsize=6.6, fontweight="bold", color=CORAL, ha="left", zorder=5)
    ax.text(6.70, 5.21, "RAR τ", fontsize=6.6, fontweight="bold", color=NAVY, ha="right", zorder=5)

    # Slicing arrows down to variable-length chunks
    for sp in spikes:
        ax.plot([sp, sp], [4.42, 4.02], color=CORAL, lw=1.0, ls=":", zorder=4)
    # Variable-length merged chunks strip
    cur_x = 4.10
    for cw, col, lbl in [(0.44, NAVY, "c1"), (0.68, TEAL, "c2"), (0.38, AMBER, "c3"), (0.50, CORAL, "c4"), (0.48, NAVY, "c5")]:
        rbox(ax, cur_x, 3.82, cw - 0.03, 0.30, fc=col, ec=WHITE, lw=0.6, r=0.05, z=4)
        ax.text(cur_x + cw / 2 - 0.015, 3.97, lbl, fontsize=6.8, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)
        cur_x += cw
    # FiLM arrow entering chunk pooling
    arrow(ax, 6.02, 1.88, 6.02, 3.78, color=AMBER, lw=1.6)
    # Resolution knob slider at bottom of Stage 3
    draw_slider(ax, 4.06, 5.62, 3.44, frac=0.40)
    ax.text(4.84, 3.24, "Knob r  |  N = 4", fontsize=6.9, fontweight="bold", color=CHARCOAL, ha="center")
    ax.text(6.46, 3.44, "Intra-Pos\n(d_L, d_R)", fontsize=6.5, color=MUTED, ha="center", va="center")

    # --- STAGE 4: Hybrid Backbone (Visual SSM Waves + Banded Attention Grid) ---
    rbox(ax, 7.64, 0.62, 2.94, 5.25, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.14, z=1)
    ax.text(9.11, 5.62, "4. Hybrid Backbone", fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center")
    ax.text(9.11, 5.34, "12 Blocks (d = 512)", fontsize=7.6, color=MUTED, ha="center")
    arrow(ax, 7.00, 3.97, 7.64, 3.97, color=NAVY, lw=1.6)
    ax.text(7.32, 4.24, "L → M", fontsize=7.4, fontweight="bold", color=CORAL, ha="center")

    rbox(ax, 7.82, 1.84, 2.58, 3.28, fc=WHITE, ec=NAVY, lw=1.1, ls="--", r=0.12, z=2)
    # BiMamba 1
    rbox(ax, 7.98, 4.30, 1.88, 0.62, fc=NAVY, ec=NAVY, lw=1.0, r=0.08, z=3)
    draw_ssm_wave(ax, 8.10, 4.56, 1.64, 0.28, z=4)
    ax.text(8.92, 4.42, "BiMamba", fontsize=7.6, fontweight="bold", color=WHITE, ha="center", zorder=5)
    # BiMamba 2
    rbox(ax, 7.98, 3.42, 1.88, 0.62, fc=NAVY, ec=NAVY, lw=1.0, r=0.08, z=3)
    draw_ssm_wave(ax, 8.10, 3.68, 1.64, 0.28, z=4)
    ax.text(8.92, 3.54, "BiMamba", fontsize=7.6, fontweight="bold", color=WHITE, ha="center", zorder=5)
    # RoPE Local Attn with visual banded heatmap grid
    rbox(ax, 7.98, 2.28, 1.88, 0.88, fc=TEAL, ec=TEAL, lw=1.0, r=0.08, z=3)
    draw_banded_attn_grid(ax, 8.10, 2.40, 0.62, n=7, z=4)
    ax.text(9.28, 2.72, "RoPE\nLocal Attn\nw = 256", fontsize=7.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)

    arrow(ax, 8.92, 4.30, 8.92, 4.04, color=NAVY, lw=1.2)
    arrow(ax, 8.92, 3.42, 8.92, 3.16, color=NAVY, lw=1.2)
    ax.text(10.14, 3.68, "× 4", fontsize=12.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    ax.text(9.11, 2.02, "8 BiMamba + 4 Local Attn", fontsize=7.0, fontweight="bold", color=NAVY, ha="center")
    ax.text(9.11, 1.24, "RMSNorm | QK-Norm\nLayerScale 0.1 | SwiGLU", fontsize=7.2, color=MUTED, ha="center", va="center")

    # --- STAGE 5: Hourglass Expansion, Gated Refiner & Visual Heads ---
    rbox(ax, 10.96, 0.62, 4.00, 5.25, fc=SLATE_BG, ec=SLATE_BORDER, lw=1.2, r=0.14, z=1)
    ax.text(13.56, 5.56, "5. Expansion & Heads", fontsize=8.8, fontweight="bold", color=CHARCOAL, ha="center")
    arrow(ax, 10.58, 3.38, 11.12, 3.38, color=NAVY, lw=1.6)

    # Hourglass visual icon block
    rbox(ax, 11.12, 1.86, 0.78, 3.04, fc=WHITE, ec=TEAL, lw=1.2, r=0.10, z=3)
    draw_hourglass(ax, 11.51, 3.55, w=0.50, h=0.88, z=4)
    ax.text(11.51, 2.48, "Boundary\nEMA\nM → L", fontsize=6.8, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)

    # Residual skip + merge
    ax.add_patch(Circle((12.14, 3.38), 0.16, fc=WHITE, ec=NAVY, lw=1.6, zorder=5))
    ax.text(12.14, 3.38, "+", fontsize=11.5, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)
    arrow(ax, 11.90, 3.38, 11.98, 3.38, color=NAVY, lw=1.4)

    # Gated Refiner with sigma gate symbol
    rbox(ax, 12.48, 2.18, 0.78, 2.40, fc=TEAL_LIGHT, ec=TEAL, lw=1.2, r=0.10, z=3)
    ax.add_patch(Circle((12.87, 3.88), 0.18, fc=TEAL, ec=WHITE, lw=1.0, zorder=4))
    ax.text(12.87, 3.88, "σ ⊙", fontsize=8.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)
    ax.text(12.87, 2.94, "Gated\nU-Net\nRefiner\nk = 7", fontsize=7.0, fontweight="bold", color=CHARCOAL, ha="center", va="center", zorder=5)
    arrow(ax, 12.30, 3.38, 12.48, 3.38, color=NAVY, lw=1.4)

    # 3 Visual Output Head Cards
    # Head 1: MLM Masked Sequence Strip
    rbox(ax, 13.56, 4.18, 1.24, 1.02, fc=WHITE, ec=NAVY, lw=1.1, r=0.09, z=3)
    draw_seq_strip(ax, 13.66, 4.72, 1.04, 0.28, ["A", "M", "M", "G"], [TEAL, CORAL, CORAL, AMBER], z=4, font_size=6.4)
    ax.text(14.18, 4.40, "MLM Head", fontsize=7.4, fontweight="bold", color=NAVY, ha="center")
    arrow(ax, 13.26, 3.38, 13.56, 4.68, color=NAVY, lw=1.3)

    # Head 2: Latent JEPA twin circles + stop-grad lock
    rbox(ax, 13.56, 2.86, 1.24, 1.02, fc=AMBER_LIGHT, ec=AMBER, lw=1.1, r=0.09, z=3)
    ax.add_patch(Circle((13.88, 3.52), 0.15, fc=AMBER, ec=WHITE, lw=0.9, zorder=4))
    ax.add_patch(Circle((14.48, 3.52), 0.15, fc=NAVY, ec=WHITE, lw=0.9, zorder=4))
    ax.text(14.48, 3.52, "sg", fontsize=6.4, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)
    arrow(ax, 14.03, 3.52, 14.33, 3.52, color=CHARCOAL, lw=1.1, z=5)
    ax.text(14.18, 3.08, "Latent JEPA", fontsize=7.4, fontweight="bold", color=CHARCOAL, ha="center")
    arrow(ax, 13.26, 3.38, 13.56, 3.38, color=AMBER, lw=1.3)

    # Head 3: Downstream mini-chart icon
    rbox(ax, 13.56, 1.54, 1.24, 1.02, fc=TEAL_LIGHT, ec=TEAL, lw=1.1, r=0.09, z=3)
    for k, bh_i in enumerate([0.14, 0.24, 0.34, 0.28]):
        rbox(ax, 13.78 + k * 0.20, 2.02, 0.13, bh_i, fc=TEAL if k != 2 else CORAL, ec="none", r=0.02, z=4)
    ax.text(14.18, 1.76, "Downstream", fontsize=7.4, fontweight="bold", color=TEAL, ha="center")
    arrow(ax, 13.26, 3.38, 13.56, 2.04, color=TEAL, lw=1.3)

    ax.text(7.6, 0.24, "HELIX Architecture (47.92M params  |  4,096-bp native context  |  65k steps, 2.78B nt)",
            fontsize=8.6, fontweight="bold", color=NAVY, ha="center", va="center")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out_dir / f"helix_architecture.{ext}", bbox_inches="tight", dpi=300, facecolor=WHITE)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).resolve().parents[2] / "paper" / "figures_svg"
    build_graphical_abstract(out)
    build_architecture_diagram(out)
    print("Rebuilt ultra-visual pictogram SVG/PDF diagrams in", out)


if __name__ == "__main__":
    main()
