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
