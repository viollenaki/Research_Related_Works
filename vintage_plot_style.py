#!/usr/bin/env python3
"""
Vintage / Old-School Scientific Journal Style Generator (Pure White Clean Variant)
==================================================================================
Implements classical Physical Review / JETP (ЖЭТФ) journal aesthetic with pure white background:
- Pure white canvas and plot background (#ffffff)
- Complete box spines with ticks directed inwards (both major and minor)
- Clean subtle coordinate grid
- Open circles for experimental data, solid lines for theoretical models
- Diagonal hatch patterns (///, \\\\, xxx) for bar charts
- Draftsman's ink-pen line dynamics
- Clean serif typography with italicized captions
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os

# Base clean academic palette
PAPER_COLOR = "#ffffff"
INK_BLACK = "#1a1a1a"
INK_DARK_BLUE = "#1a2c42"
INK_DARK_RED = "#521818"

def apply_paper_texture_and_vignette(fig, ax, grain_strength=0.0, vignette_strength=0.0):
    """
    Enforces clean, pure white background for both canvas (fig) and axes (ax).
    """
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

def setup_vintage_axes(ax, x_minor=True, y_minor=True):
    """
    Applies vintage journal frame:
    ticks pointing inwards, complete outer box, minor ticks, clean grid.
    """
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK_BLACK)
        spine.set_linewidth(1.2)

    ax.tick_params(
        direction='in',
        which='both',
        top=True,
        right=True,
        colors=INK_BLACK,
        labelsize=9
    )
    ax.tick_params(which='major', length=5, width=1.0)
    ax.tick_params(which='minor', length=2.5, width=0.7)

    if x_minor: ax.minorticks_on()
    if y_minor: ax.minorticks_on()

    # Subtle classical grid
    ax.grid(True, which='major', color='#d0d0d0', linestyle='-', linewidth=0.5, alpha=0.6)
    ax.grid(True, which='minor', color='#ebebeb', linestyle=':', linewidth=0.4, alpha=0.5)

def draftsman_line(x, y, jitter=0.002):
    """
    Adds subtle ink-pen / hand-drafted irregularity to a smooth curve.
    """
    n = len(x)
    np.random.seed(42)
    random_drift = np.cumsum(np.random.normal(0, jitter, n))
    random_drift -= (random_drift[0] + (random_drift[-1] - random_drift[0]) * np.linspace(0, 1, n))
    return y + random_drift

def format_vintage_legend(ax, loc='upper right'):
    leg = ax.legend(loc=loc, frameon=True, fancybox=False, fontsize=8)
    if leg:
        leg.get_frame().set_facecolor("#ffffff")
        leg.get_frame().set_edgecolor(INK_BLACK)
        leg.get_frame().set_linewidth(0.8)
