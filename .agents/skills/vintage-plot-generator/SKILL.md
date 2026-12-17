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

