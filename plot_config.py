"""
Academic Plotting Configuration with SciencePlots & IEEE formatting.
Provides publication-standard styling for IEEE/APS/Nature physics publications.
"""

import matplotlib.pyplot as plt
import scienceplots

def set_academic_style():
    """
    Applies the academic IEEE/Science style with no-latex fallback
    for crisp vector rendering and publication typography.
    """
    try:
        plt.style.use(['science', 'ieee', 'no-latex'])
    except Exception:
        plt.style.use(['science', 'no-latex'])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "legend.fontsize": 8,
        "legend.frameon": True,
        "legend.edgecolor": "#cccccc",
        "legend.fancybox": False,
        "figure.autolayout": False,
    })
