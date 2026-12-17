---
name: vintage-plot-generator
description: >-
  Generates publication-grade scientific figures in the vintage archival physics journal aesthetic
  (1970s Physical Review / Soviet JETP / ЖЭТФ style): aged cream paper texture, inward-pointing ticks,
  draftsman ink lines, open-circle experimental markers, and hatched bar plots in vector PDF and PNG.
---

# Vintage Scientific Plot Generator Skill

This skill enforces the publication-grade archival aesthetic for all scientific figures, charts, and diagrams produced in the project.

---

## 1. Aesthetic Core Principles

1. **Paper Tone & Texture**:
   - Canvas color: `#f2ecdc` (aged archival parchment / cream tone).
   - Micro-grain texture: 2D Gaussian noise matrix applied via `ax.imshow(..., cmap='copper', alpha=0.035, zorder=-10)`.
   - Vignette: Subtle radial darkening at canvas corners simulating physical paper aging.

2. **Frame & Ticks**:
   - Complete 4-sided bounding box (`spines['top', 'bottom', 'left', 'right']` visible, color `#1a1a1a`, linewidth 1.2).
   - Inward-directed ticks: `ax.tick_params(direction='in', which='both', top=True, right=True)`.
   - Minor ticks enabled: `ax.minorticks_on()` with major tick length 5pt and minor tick length 2.5pt.
   - Millimeter paper grid: Solid major lines (alpha=0.25) and dotted minor lines (alpha=0.15).

3. **Data Encoding (Theory vs. Experiment)**:
   - **Theoretical Curves**: Solid or dashed lines (`linewidth=1.4`) with subtle draftsman ink-pen irregularity via `draftsman_line(x, y)`.
   - **Experimental Data**: Open geometric markers with paper-colored interior (`marker='o'`, `mfc='#f2ecdc'`, `mec='#1a1a1a'`, `mew=1.3`) with error bars.
   - **Bar Charts**: Monochrome diagonal hatching patterns (`///`, `\\\\\\`, `xxx`, `...`) instead of modern saturated solid fills.

4. **Typography & Captions**:
   - Font family: Serif (`font.family="serif"`, `mathtext.fontset="cm"`).
   - Captions: Italicized formal captions (`\textit{Fig. 1.} Description...`) placed below or above the axes.

5. **File Formats**:
   - Always save in **Vector PDF (`.pdf`)** for publication in LaTeX/Word without pixelation upon zooming.
   - Always save a companion **300 DPI PNG (`.png`)** for web previewing and dashboards.

---

## 2. Reusable Code Template

To produce a vintage figure, import utilities from `vintage_plot_style.py`:

```python
import matplotlib.pyplot as plt
import numpy as np
from vintage_plot_style import (
    PAPER_COLOR, INK_BLACK, apply_paper_texture_and_vignette,
    setup_vintage_axes, draftsman_line, format_vintage_legend
)

fig, ax = plt.subplots(figsize=(4.8, 3.4))

# 1. Theoretical line
ax.plot(x_dense, draftsman_line(x_dense, y_theory), linestyle='-', color=INK_BLACK, label='Theory')

# 2. Experimental points with error bars
ax.errorbar(x_exp, y_exp, yerr=y_err, fmt='o', mfc=PAPER_COLOR, mec=INK_BLACK, 
            mew=1.3, ecolor=INK_BLACK, capsize=3.5, label='Experiment')

# 3. Apply styling
setup_vintage_axes(ax)
apply_paper_texture_and_vignette(fig, ax)
format_vintage_legend(ax, loc='upper right')

ax.set_title(r'\textit{Fig. 1.} Experimental measurement versus theoretical prediction.', 
             fontsize=8.5, style='italic', pad=8)

plt.tight_layout()
plt.savefig('figures/output_plot.pdf')
plt.savefig('figures/output_plot.png', dpi=300)
plt.close()
```

---

## 3. Standard CLI Execution in WSL

```bash
wsl -d Ubuntu-24.04 bash -c "cd /mnt/c/Users/tanak/Desktop/Research_Related_Works && source quantum_env/bin/activate && python3 generate_vintage_figures.py"
```
