#!/usr/bin/env python3
"""
Generate Vintage Archival Physics Journal Figures (JETP / 1970s Phys. Rev. Style)
===================================================================================
Uses REAL empirical data from:
  - task1_exact_30seeds.json (30 seeds, 500 epochs)
  - task1_shots_30seeds.json (30 seeds, shots=1000)
  - classical_baseline_results.json (30 seeds)
  - task1_scaling_noise_results.json (n=4..16, L=1..32, 4 families, DLA, noise)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from vintage_plot_style import (
    PAPER_COLOR, INK_BLACK, INK_DARK_BLUE, INK_DARK_RED,
    apply_paper_texture_and_vignette, setup_vintage_axes,
    draftsman_line, format_vintage_legend
)
