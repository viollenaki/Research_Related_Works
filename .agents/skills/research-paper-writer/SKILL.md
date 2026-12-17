---
name: research-paper-writer
description: >-
  Systematically analyzes simulation outcomes and extends the empirical quantum research based on
  Akbar Sharipov's paper 'Why Quantum Neural Networks Are Hard to Train'. Automatically records
  discoveries in dual formats: Markdown (.md) for AI processing and Microsoft Word (.docx) for human
  visual inspection and academic presentation.
---

# Research Paper Writer & Documentation Skill

This skill governs the systematic documentation, expansion, and academic synthesis of our research on Barren Plateaus in Quantum Neural Networks, grounded in Akbar Sharipov's foundational paper (`05112026Why_Quantum_Neural_Networks_Are_Hard_to_Train.docx`).

---

## 1. Grounding in the Paper's Architecture

Every new experiment, note, and analysis must align with the 5 core factors from Table 1 of the foundational paper:

| Factor | Experimental Variations | Prior Work & Theoretical Foundation |
| :--- | :--- | :--- |
| **1. Size & Depth** | 4 to 16 qubits, 1 to 32 layers | McClean et al. (2018), Holmes et al. (2022) |
| **2. Cost Function** | Global ($C_G$) vs. Local ($C_L$) | Cerezo et al. (2021) |
| **3. Starting Point** | Random, Near-Identity, Narrow Gaussian | Grant et al. (2019), Zhang et al. (2022) |
| **4. Noise Models** | None, Depolarizing, Amplitude Damping, Device Model | Wang et al. (2021) |
| **5. Circuit Structure** | Expressive (HEA, Pauli) vs. Structured (TFIM, Symmetric) | Larocca et al. (2022), Ragone et al. (2024) |

### The Two Experimental Tasks:
- **Task 1 (Synthetic)**: Quantum state preparation learning to return to $|0^{\otimes n}\rangle$ (no external files, purely analytical and parameter-shift state dynamics).
- **Task 2 (Real Data)**: Binary classification of handwritten digits from MNIST, compressed via PCA to $n$ rotation angles, trained with cross-entropy loss.

---

## 2. Mandatory Dual-Format Rule (.md + .docx)

> [!IMPORTANT]
> Every new experiment, theoretical deduction, or benchmark finding **MUST** be produced in two synchronized file formats inside the `notes/` directory:
> 1. **Markdown (`.md`)**: Designed for AI agents, mathematical readability, LaTeX formulas, code snippets, and git version control.
> 2. **Microsoft Word (`.docx`)**: Designed for human reading, visual table formatting, printing, and paper drafting.

### Automated Synchronization:
Whenever a new `.md` note is created or updated in `notes/`, run the conversion utility inside WSL Ubuntu:
```bash
wsl -d Ubuntu-24.04 bash -c "cd /mnt/c/Users/tanak/Desktop/Research_Related_Works && source quantum_env/bin/activate && python3 export_notes_to_docx.py"
```
This utility replicates the exact styling of Akbar Sharipov's paper (`05112026Why_Quantum_Neural_Networks_Are_Hard_to_Train.docx`):
- **Two-Column Academic Layout**: Section 0 header with centered title (17pt bold) and author (13pt), followed by continuous two-column layout (`w:cols w:num="2" w:space="360"`).
- **Page Geometry**: 54pt (0.75 in) margins on all four sides.
- **Typography**: Times New Roman, 10pt, justified alignment (`WD_ALIGN_PARAGRAPH.JUSTIFY`), with exact 12pt first-line indentation (`first_line_indent = Pt(12)`).
- **Native Word Mathematical Equations (OMML)**: LaTeX formulas (`$...$` and `$$...$$`) are compiled via `latex2mathml` and Microsoft's `MML2OMML.XSL` into native Office Math Markup Language (`<m:oMath>` and `<m:oMathPara>`). They render as true native Word equation objects:
  - Vertical fractions (e.g., $\frac{1}{n}$, $\frac{\partial C}{\partial \theta_k}$).
  - Display summations and products with limits directly above and below ($\sum_{j=1}^n$, $\prod_{l=1}^L$).
  - Native Cambria Math / Times typography with proper subscripts, superscripts, brackets, and operator italics.
  - Matches the exact visual appearance of published equations in academic journals.
- **Academic Tables & Wide-Span Geometry**: Full-width tables (> 4 columns) automatically break into a continuous 1-column section across both columns with header shading (`#F4F4F4`) and clean borders, then cleanly resume the two-column layout.

---

## 3. Workflow for New Experimental Discoveries

Whenever a simulation or optimization run completes (e.g. Task 1 scaling, Task 2 MNIST, noise depth sweeps):

### Step 1: Detect and Isolate Key Phenomena
Check for:
1. **Barren Plateau Transition**: Does gradient variance decay exponentially $\sim 2^{-\alpha n}$? Compute $\alpha$ via linear regression of $\log(\text{Var})$ on $n$.
2. **Local Minima Trapping**: Did Local Cost or shallow depth get stuck at a suboptimal plateau (e.g., Anschuetz & Kiani trap at $C_L = 0.25$)?
3. **Hardware SNR Limits**: Did shot noise ($N_{shots}=1000$) or device noise drown out the parameter-shift gradient?
4. **Lie Algebra Correlation**: Does the dimension of the Dynamical Lie Algebra $\dim(\mathfrak{g})$ predict the observed gradient variance?

### Step 2: Generate Vintage Figures
Use the `vintage-plot-generator` skill (`python3 generate_vintage_figures.py`) to create archival-style vector PDF and PNG figures in `figures/`.

### Step 3: Write Markdown Note (`notes/XX_<TOPIC>.md`)
Use standard sections:
- `## 1. Experimental Setup & Hypotheses`
- `## 2. Quantitative Results & Data Tables`
- `## 3. Physical Mechanisms & Novel Insights`
- `## 4. Connection to Foundational Paper (Sharipov 2026)`

### Step 4: Convert to Word Document (`notes/XX_<TOPIC>.docx`)
Run `python3 export_notes_to_docx.py` to produce the matching visual `.docx` file.

### Step 5: Update Master Index
Update `notes/00_RESEARCH_OVERVIEW_AND_INDEX.md` and rebuild its `.docx` equivalent.
