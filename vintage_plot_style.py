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
