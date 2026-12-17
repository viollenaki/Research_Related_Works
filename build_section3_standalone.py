#!/usr/bin/env python3
"""
Build Standalone Section 3 Document:
Reports the COMPLETE Task 1 (Ground-State Learning) empirical stage:
  - 30-seed exact & finite-shot (N=1000) training + 15-seed plain SGD sensitivity
  - 4-16 qubit scaling across 4 circuit families (HEA, Random Pauli, TFIM, Symmetry)
  - Exact Dynamical Lie Algebra (DLA) dimensions & Spearman correlation
  - Noise-induced barren plateaus (Depolarizing, Amplitude Damping, Superconducting Hardware)
  - All 6 vintage figures, tables, and native OMML formulas.
"""

import os
from export_notes_to_docx import compile_academic_note_docx

MD_PATH = "Section_3_Empirical_Results_Task_1.md"
DOCX_PATH = "Section_3_Empirical_Results_Task_1.docx"

content = r"""# Quantum Neural Networks: Complete Empirical Study of Ground-State Learning (Task 1)

**Author / Researcher:** Akbar Sharipov (Extension & Replication Study)

## 1  Context & Relation to Methodology
Following the experimental protocol established in Section 2 (Methodology), we complete the full empirical pipeline for **Task 1 (Ground-State Learning)**, training parameterized quantum circuits to prepare the all-zero state $|0^{\otimes n}\rangle$. This synthetic testbed isolates the five core factors of our study:
1. **System Size & Depth:** $n \in \{4, 6, 8, 10, 12, 14, 16\}$ qubits without noise ($L \in \{1, 2, 4, 8, 16, 32\}$) and $n \in \{4, 6, 8, 10\}$ with noise;
2. **Observable Locality:** Global projector cost ($C_G$) versus Local 1-qubit marginal cost ($C_L$);
3. **Parameter Initialization:** Haar-Random ($\mathcal{U}[0,2\pi)$), Near-Identity ($\sigma=0.01$), and Narrow Gaussian ($\sigma=0.1$);
4. **Circuit Structure & DLA:** Hardware-Efficient (`hea`), Random Pauli (`random_pauli`), 1D Transverse-Field Ising (`tfim`), and $S_n$-Equivariant (`symmetry`);
5. **Physical Noise & Finite Sampling:** Exact state-vector, $N_{\mathrm{shots}}=1000$ parameter-shift sampling, and noisy density-matrix channels (Depolarizing, Amplitude Damping, and Superconducting Hardware noise).

## 2  Multi-Seed Optimization Trajectories ($n=4$, 30 Seeds)
Table 1 reports the 30-seed empirical benchmark on a 4-qubit Hardware-Efficient Ansatz ($L=2$ layers, Adam $\eta = 0.01$, 500 epochs), alongside a 15-seed plain gradient descent (SGD, $\eta=0.05$) sensitivity check.

| Configuration | Cost | Init | Shots | Ep 1 Grad Norm | Conv. Rate ($C<0.1$) | Conv. Epoch | Plateau Ep. | Final Loss ($t=500$) | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G-Rand-Exact** | Global | Random | Analytic | $0.1420 \pm 0.0823$ | **100.0%** (30/30) | $139.9 \pm 35.1$ | $316.0$ | $0.0000$ | Full Convergence |
| **G-Id-Exact** | Global | Near-Id | Analytic | $0.0136 \pm 0.0034$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $87.1$ | $0.0000$ | Fast Convergence |
| **G-Gauss-Exact** | Global | Narrow Gauss | Analytic | $0.1337 \pm 0.0334$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $127.0$ | $0.0000$ | Fast Convergence |
| **L-Rand-Exact** | Local | Random | Analytic | $0.1583 \pm 0.0529$ | **70.0%** (21/30) | $201.5 \pm 92.0$ | $318.5$ | **$0.0708$** | **9/30 Trapped ($0.25$)** |
| **L-Id-Exact** | Local | Near-Id | Analytic | $0.0096 \pm 0.0026$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $77.4$ | $0.0002$ | Fast Convergence |
| **L-Gauss-Exact** | Local | Narrow Gauss | Analytic | $0.0939 \pm 0.0253$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $125.9$ | $0.0001$ | Fast Convergence |
| **G-Rand-Shots** | Global | Random | 1000 | $0.1445 \pm 0.0819$ | **100.0%** (30/30) | $137.2 \pm 34.6$ | None (Floor) | $0.0002$ | Noise-Limited |
| **L-Rand-Shots** | Local | Random | 1000 | $0.1587 \pm 0.0525$ | **63.3%** (19/30) | $191.1 \pm 82.8$ | None (Floor) | **$0.0826$** | **11/30 Trapped & Noisy** |

Table 1. 30-seed empirical benchmark for Task 1 ground-state learning across 8 configurations under 500 epochs of Adam optimization ($\eta = 0.01$).

![](vintage_figures/fig2_loss_trajectories_vintage.png)

### 2.1  The Anschuetz & Kiani Local Minimum Trap
While local cost observables prevent vanishing gradient variance in shallow circuits ($\mathcal{O}(1/\mathrm{poly}(n))$), our 30-seed runs expose a severe topological trade-off:
- **Global Random (`G-Rand-Exact`):** Achieves **100% convergence** ($30/30$ seeds, mean epoch $139.9 \pm 35.1$).
- **Local Random (`L-Rand-Exact`):** Fails to converge in **30% of runs** ($9/30$ trapped), settling primarily at the spurious local attractor:
$$C_L(\theta) = \frac{1}{4}\sum_{j=1}^4 P(q_j = 1) = 0.2500$$
where three qubits align with $|0\rangle$ and one qubit remains locked in $|1\rangle$. Under $N_{\mathrm{shots}}=1000$, failure rises to **36.7%** ($11/30$).
- **Plain SGD Sensitivity (15 seeds, $\eta=0.05$):** Global Random converges in **$86.7\%$ ($13/15$)** of runs, whereas Local Random converges in only **$13.3\%$ ($2/15$)** with mean final loss $0.2173 \pm 0.0979$. This proves that local minima traps are an intrinsic landscape pathology rather than an optimizer artifact.

![](vintage_figures/fig3_hatched_bars_vintage.png)

### 2.2  Mitigation Efficacy & Classical Baseline
Mann–Whitney U tests with Holm–Bonferroni correction ($n=8, L=4$, 400 samples) confirm highly significant gradient restoration for Near-Identity ($p_{\text{Holm}} = 2.87 \times 10^{-23}$) and Narrow Gaussian ($p_{\text{Holm}} = 1.57 \times 10^{-109}$) over Haar-Random sampling, achieving **100% convergence at Epoch $1.0 \pm 0.0$**.

Across 30 seeds, the 16-parameter Classical MLP baseline converged in **$8.8 \pm 8.7$ epochs** with $100\%$ reliability and initial gradient norm $0.6734 \pm 0.2963$—roughly **16× fewer epochs** than QNN Global Random ($139.9 \pm 35.1$), isolating barren plateaus as a Hilbert-space geometric effect.

![](vintage_figures/fig4_classical_vs_quantum_vintage.png)

## 3  Qubit Scaling ($n=4..16$) & Dynamical Lie Algebra Verification
Table 2 summarizes the exact DLA dimensions $\dim(\mathfrak{g})$ and empirical scaling exponents $\alpha$ ($\mathrm{Var}[\partial_\theta C] \propto 2^{-\alpha n}$, 400 samples per point) with 95% bootstrap confidence intervals across all four circuit families.

| Circuit Family | Cost | Exact $\dim(\mathfrak{g})$ ($n=4, 8$) | Shallow $\alpha$ ($L=2$) | Deep $\alpha$ ($L=4n$) | $R^2$ (Deep) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hardware-Efficient (`hea`)** | Global ($C_G$) | $255,\; 65{,}535$ | $1.690$ | **$1.993$** $[1.96, 2.04]$ | $0.9998$ |
| **Hardware-Efficient (`hea`)** | Local ($C_L$) | $255,\; 65{,}535$ | **$0.397$** | $1.157$ $[1.13, 1.19]$ | $0.9970$ |
| **Random Pauli (`random_pauli`)** | Global ($C_G$) | $255,\; 65{,}535$ | $1.737$ | **$2.003$** $[1.97, 2.05]$ | $0.9999$ |
| **Random Pauli (`random_pauli`)** | Local ($C_L$) | $255,\; 65{,}535$ | **$0.384$** | $1.151$ $[1.13, 1.18]$ | $0.9982$ |
| **TFIM (`tfim`)** | Global ($C_G$) | $28,\; 120$ | $1.831$ | $1.880$ $[1.82, 1.98]$ | $0.9996$ |
| **TFIM (`tfim`)** | Local ($C_L$) | $28,\; 120$ | **$0.333$** | **$0.409$** $[0.38, 0.44]$ | $0.9100$ |
| **$S_n$-Equivariant (`symmetry`)** | Global ($C_G$) | $33,\; 161$ | **$0.058$** | **$0.112$** $[0.08, 0.15]$ | $0.9329$ |
| **$S_n$-Equivariant (`symmetry`)** | Local ($C_L$) | $33,\; 161$ | **$-0.005$** | **$0.025$** $[-0.00, 0.06]$ | $0.6013$ |

Table 2. Exact DLA dimensions and empirical variance decay exponents across 4–16 qubits.

![](vintage_figures/fig1_barren_plateau_vintage.png)

In expressive circuits (`hea`, `random_pauli`), global-cost variance collapses from $1.91\times 10^{-3}$ ($n=4$) to $1.08\times 10^{-10}$ ($n=16$) with $\alpha \approx 2.00$ ($R^2 = 0.9998$). By contrast, polynomial-DLA circuits preserve trainability at deep circuits ($L=4n, n=16$): `tfim` Local stays at $5.23\times 10^{-5}$ and $S_n$-Symmetry stays flat at $4.28\times 10^{-2}$ ($\alpha = 0.025$). Across all 4 families and 7 qubit counts, $\log_{10}\dim(\mathfrak{g})$ strongly anti-correlates with $\log_{10}\mathrm{Var}[\partial_\theta C_L]$ (**Spearman $\rho = -0.7919, p = 5.16 \times 10^{-7}$**).

![](vintage_figures/fig5_dla_vs_variance_vintage.png)

## 4  Hardware Realism: Noise-Induced Barren Plateaus & Critical Depth
Using density-matrix simulations ($n \in \{4, 6, 8, 10\}$, $L \in \{1..32\}$) and the $N_{\mathrm{shots}}=1000$ parameter-shift SNR floor $\sigma_{\hat{g}} = 1/\sqrt{2000} \approx 0.0224$, we observe exponential depth decay $\mathrm{Var}(L) \propto e^{-\beta L}$:
- **Depolarizing 0.5% (Local):** $\beta = 0.2658$ ($L_{\mathrm{crit}}=32$) at $n=6$; $\beta = 0.3863$ ($L_{\mathrm{crit}}=16$) at $n=8$; $\beta = 1.0092$ ($L_{\mathrm{crit}}=4$) at $n=10$.
- **Depolarizing 1.0% (Local):** $L_{\mathrm{crit}}$ shrinks to $32$ ($n=4$), $16$ ($n=6$), and **$4$ layers** ($n=8, 10$).
- **Amplitude Damping 1.0% (Local):** Induces roughly half the decay rate ($\beta = 0.3891, L_{\mathrm{crit}}=16$ at $n=8$).
- **Superconducting Hardware Noise:** Local gradients hit the 1000-shot noise floor at $L_{\mathrm{crit}} = 32$ ($n=6$), $16$ ($n=8$), and $4$ ($n=10$), while Global gradients fall below the noise floor immediately at **$L_{\mathrm{crit}} = 1$** for $n \ge 8$.

A multi-factor OLS regression of $\log_{10}\mathrm{Var}$ across all noiseless and noisy runs ($R^2 = 0.6233$) confirms negative main effects for qubit count ($-0.712$), circuit depth ($-0.062$), and gate noise percentage ($-1.275$), offset by positive interaction terms for local cost ($+0.332$) and structured DLA ($+0.372$).

![](vintage_figures/fig6_noisy_critical_depth_vintage.png)

## 5  Summary & Transition to Stage 2 (MNIST Classification)
With Task 1 fully completed across 30-seed optimization, 4–16 qubit scaling, 4 circuit families, exact DLA validation, and realistic noise models, we establish the empirical baselines on synthetic state preparation. We next transition to **Task 2 (Binary MNIST Digit Classification)** to test whether narrow-Gaussian initialization and structured/local circuits retain trainability when learning non-identity data-encoded unitaries under mini-batch and hardware noise.
"""

with open(MD_PATH, "w", encoding="utf-8") as f:
    f.write(content)
print(f"Wrote {MD_PATH}")

compile_academic_note_docx(MD_PATH, DOCX_PATH)
print(f"Compiled {DOCX_PATH}")
