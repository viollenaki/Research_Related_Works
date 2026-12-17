#!/usr/bin/env python3
"""
Build Extended Paper: Merges Sections 1 & 2 from Akbar Sharipov's paper
with the completed Section 3: Empirical Results (Task 1: Ground-State Learning,
30-seed trajectories, SGD sensitivity, 4-16 qubit scaling, DLA, and Noise).
"""

import os
from export_notes_to_docx import compile_academic_note_docx

EXTENDED_PAPER_MD = "PAPER_EXTENDED_TASK1.md"
EXTENDED_PAPER_DOCX = "Why_Quantum_Neural_Networks_Are_Hard_to_Train_with_Section3.docx"

with open("PAPER_EXTENDED_TASK1.md", "r", encoding="utf-8") as f:
    old_text = f.read()

# Keep Sections 1 & 2 verbatim up to "## 3  Empirical Results: Task 1 (Ground-State Learning)"
marker = "## 3  Empirical Results: Task 1 (Ground-State Learning)"
idx = old_text.find(marker)
assert idx != -1, "Could not find Section 3 marker in PAPER_EXTENDED_TASK1.md"
sec12 = old_text[:idx]

sec3_and_refs = r"""## 3  Empirical Results: Task 1 (Ground-State Learning)
Following the experimental protocol outlined in Section 2, we execute Task 1 across all five experimental factors: 30-seed optimization dynamics on $n=4$ qubits (plus 15-seed plain SGD sensitivity), noiseless scaling across $n \in \{4,6,8,10,12,14,16\}$ qubits and $L \in \{1..32\}$ layers, exact Dynamical Lie Algebra (DLA) verification across all four circuit families, and noisy density-matrix simulations on $n \in \{4,6,8,10\}$ qubits.

### 3.1  30-Seed Optimization & The Anschuetz & Kiani Local Minimum Trap
Table 2 summarizes the 30-seed empirical benchmark on a 4-qubit Hardware-Efficient Ansatz ($L=2$, Adam $\eta=0.01$, 500 epochs) under exact state-vector simulation and realistic finite-shot sampling ($N_{shots} = 1000$).

| Configuration | Cost Function | Init Strategy | Shots | Ep 1 Grad Norm | Conv. Rate ($C<0.1$) | Conv. Epoch | Plateau Ep. | Final Loss ($t=500$) | Trainability Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G-Rand-Exact** | Global | Random | Analytic | $0.1420 \pm 0.0823$ | **100.0%** (30/30) | $139.9 \pm 35.1$ | $316.0$ | $0.0000$ | Full Convergence |
| **G-Id-Exact** | Global | Near-Identity | Analytic | $0.0136 \pm 0.0034$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $87.1$ | $0.0000$ | Fast Convergence |
| **G-Gauss-Exact** | Global | Narrow Gauss | Analytic | $0.1337 \pm 0.0334$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $127.0$ | $0.0000$ | Fast Convergence |
| **L-Rand-Exact** | Local | Random | Analytic | $0.1583 \pm 0.0529$ | **70.0%** (21/30) | $201.5 \pm 92.0$ | $318.5$ | **$0.0708$** | **9/30 Trapped ($0.25$)** |
| **L-Id-Exact** | Local | Near-Identity | Analytic | $0.0096 \pm 0.0026$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $77.4$ | $0.0002$ | Fast Convergence |
| **L-Gauss-Exact** | Local | Narrow Gauss | Analytic | $0.0939 \pm 0.0253$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $125.9$ | $0.0001$ | Fast Convergence |
| **G-Rand-Shots** | Global | Random | 1000 | $0.1445 \pm 0.0819$ | **100.0%** (30/30) | $137.2 \pm 34.6$ | None (Floor) | $0.0002$ | Noise-Limited |
| **L-Rand-Shots** | Local | Random | 1000 | $0.1587 \pm 0.0525$ | **63.3%** (19/30) | $191.1 \pm 82.8$ | None (Floor) | **$0.0826$** | **11/30 Trapped & Noisy** |

Table 2. Quantitative 30-seed empirical benchmark for Task 1 ground-state learning across 8 configurations under 500 epochs of Adam optimization.

![](vintage_figures/fig2_loss_trajectories_vintage.png)

While local cost observables prevent vanishing gradient variance in shallow circuits (Cerezo et al., 2021), our 30-seed runs uncover the practical trade-off predicted by Anschuetz and Kiani (2022). Whereas `G-Rand-Exact` converged in $100\%$ of trials ($139.9 \pm 35.1$ epochs), `L-Rand-Exact` **failed to converge in 30% of runs** ($9/30$), becoming permanently trapped at the spurious local attractor:
$$C_L(\theta) = \frac{1}{4} \sum_{j=1}^4 P(q_j = 1) = 0.2500$$
where three qubits align with $|0\rangle$ and one remains locked in $|1\rangle$. Under $N_{shots}=1000$, trapping increases to **36.7%** ($11/30$). In our 15-seed plain SGD sensitivity check ($\eta=0.05$), Global Random converged in **$86.7\%$ ($13/15$)** of runs, whereas Local Random converged in only **$13.3\%$ ($2/15$)** with mean final loss $0.2173 \pm 0.0979$.

![](vintage_figures/fig3_hatched_bars_vintage.png)

### 3.2  Mitigation Efficacy & Classical Geometry Baseline
Structured initializations (Grant et al., 2019; Zhang et al., 2022) completely eliminate both barren plateaus and local traps on Task 1, achieving **100% convergence at Epoch $1.0 \pm 0.0$** with no late-epoch scrambling. Mann–Whitney U tests with Holm–Bonferroni correction ($n=8, L=4$, 400 samples) confirm highly significant separation over Haar-Random starts ($p_{\text{Holm}} = 2.87 \times 10^{-23}$ for Near-Identity; $p_{\text{Holm}} = 1.57 \times 10^{-109}$ for Narrow Gaussian).

By contrast, an identical 16-parameter classical MLP across 30 seeds converged in **$8.8 \pm 8.7$ epochs** with $100\%$ reliability and initial gradient norm $0.6734 \pm 0.2963$—roughly **16× fewer epochs** than QNN Global Random—isolating barren plateaus as a Hilbert-space geometric phenomenon.

![](vintage_figures/fig4_classical_vs_quantum_vintage.png)

### 3.3  Qubit Scaling ($n=4..16$) & Dynamical Lie Algebra (DLA) Verification
Computing exact commutator closures up to $n=8$ confirms the exponential/polynomial divide: `hea` and `random_pauli` saturate $\mathfrak{su}(2^n)$ ($\dim(\mathfrak{g}) = 4^n-1$: $15, 63, 255$ for $n=2,3,4$), whereas `tfim` scales quadratically as $n(2n-1)$ ($6, 15, 28, 45, 66, 120$ for $n=2..8$) and $S_n$-Equivariant `symmetry` scales cubically ($9, 19, 33, 54, 81, 161$).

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

Table 3. Dynamical Lie Algebra dimensions and empirical variance decay exponents $\alpha$ ($\mathrm{Var} \propto 2^{-\alpha n}$, $n=4..16$) with 95% bootstrap CIs.

In expressive families, global variance decays as $\alpha \approx 2.00$ ($R^2 = 0.9998$), collapsing to $1.08 \times 10^{-10}$ at $n=16$. Meanwhile, `tfim` Local stays trainable at $5.23 \times 10^{-5}$ ($n=16, L=32$) and $S_n$-Symmetry remains completely plateau-free at $4.28 \times 10^{-2}$ ($\alpha = 0.025$). Across all four families, $\log_{10}\dim(\mathfrak{g})$ strongly anti-correlates with $\log_{10}\mathrm{Var}[\partial_\theta C_L]$ (**Spearman $\rho = -0.7919, p = 5.16 \times 10^{-7}$**), directly validating Lie-algebraic barren plateau theory (Larocca et al., 2022; Ragone et al., 2024).

![](vintage_figures/fig5_dla_vs_variance_vintage.png)

### 3.4  Hardware Realism: Finite Shot Noise & Critical Depth Under Device Noise
Under finite sampling ($N_{shots} = 1000$), parameter-shift gradient estimates incur a fundamental physical standard error floor:
$$\sigma_{\hat{g}} = \frac{\sigma_{shot}}{\sqrt{2}} = \frac{1}{\sqrt{2 N_{shots}}} \approx 0.0224$$
Evaluating noisy density matrices ($n \in \{4,6,8,10\}$, $L \in \{1..32\}$) reveals exponential gradient decay $\mathrm{Var}(L) \propto e^{-\beta L}$ (Wang et al., 2021). Under Depolarizing noise ($1.0\%$), Local Cost decay accelerates from $\beta = 0.3506$ ($n=4, L_{\mathrm{crit}}=32$) to $\beta = 0.7043$ ($n=8, L_{\mathrm{crit}}=4$) and $\beta = 1.4018$ ($n=10, L_{\mathrm{crit}}=4$). Amplitude Damping ($1.0\%$) produces roughly half the decay rate ($\beta = 0.3891, L_{\mathrm{crit}}=16$ at $n=8$). Under our Superconducting Hardware noise model, Local Cost gradients cross below the 1000-shot noise floor at $L_{\mathrm{crit}} = 32$ ($n=6$), $16$ ($n=8$), and $4$ ($n=10$), while Global Cost gradients drop below $\sigma_{\hat{g}}$ immediately at $L_{\mathrm{crit}} = 1$ for $n \ge 8$.

Multi-factor OLS regression of $\log_{10}\mathrm{Var}$ across all noiseless and noisy runs ($R^2 = 0.6233$) confirms negative slopes for qubit count ($-0.712$), depth ($-0.062$), and noise percentage ($-1.275$), offset by positive interactions for local observables ($+0.332$) and structured DLA ($+0.372$).

![](vintage_figures/fig6_noisy_critical_depth_vintage.png)

## References
Anschuetz, E. R., & Kiani, B. T. (2022). Quantum variational algorithms are littered with traps. Nature Communications, 13, 7760.

Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021). Variational quantum algorithms. Nature Reviews Physics, 3, 625–644.

Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021). Cost function dependent barren plateaus in shallow parametrized quantum circuits. Nature Communications, 12, 1791.

Fontana, E., Herman, D., Chakrabarti, S., Niroula, P., Shou, C., & Mezzacapo, A. (2024). Characterizing barren plateaus in quantum ansatzes with the adjoint representation. Nature Communications, 15, 7171.

Grant, E., Wiersema, R., & Carrasquilla, J. (2019). An initialization strategy for addressing barren plateaus in parametrized quantum circuits. Quantum, 3, 214.

Holmes, Z., Sharma, K., Cerezo, M., & Coles, P. J. (2022). Connecting ansatz expressibility to gradient variances and barren plateaus. PRX Quantum, 3, 010313.

Larocca, M., Czarnik, P., Sharma, K., Muraleedharan, G., Coles, P. J., & Cerezo, M. (2022). Diagnosing barren plateaus with tools from quantum optimal control. Quantum, 6, 824.

Larocca, M., Thanasilp, S., Wang, S., Sharma, K., Biamonte, J., Coles, P. J., Lukin, M. D., & Cerezo, M. (2024). A review of barren plateaus in variational quantum computing. arXiv:2405.00781.

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. Nature Communications, 9, 4812.

Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. Physical Review A, 98, 032309.

Ortiz Marrero, C., Kieferová, M., & Wiebe, N. (2021). Entanglement-induced barren plateaus. PRX Quantum, 2, 040316.

Pesah, A., Cerezo, M., Wang, S., Volkoff, T., Sornborger, A. T., & Coles, P. J. (2021). Absence of barren plateaus in quantum convolutional neural networks. Physical Review X, 11, 041011.

Ragone, M., Bakalov, B. N., Sauvage, F., Kemper, A. F., Ortiz Marrero, C., Larocca, M., & Cerezo, M. (2024). A Lie algebraic theory of barren plateaus for deep parameterized quantum circuits. Nature Communications, 15, 878.

Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. Physical Review A, 99, 032331.

Skolik, A., McClean, J. R., Mohseni, M., van der Smagt, P., & Leib, M. (2021). Layerwise learning for quantum neural networks. Quantum Machine Intelligence, 3, 5.

Wang, S., Fontana, E., Cerezo, M., Sharma, K., Sone, A., Cincio, L., & Coles, P. J. (2021). Noise-induced barren plateaus in variational quantum algorithms. Nature Communications, 12, 7961.

Zhang, K., Hsieh, M.-H., Liu, L., & Tao, D. (2022). Escaping from the barren plateau via Gaussian initialization in deep variational quantum algorithms. Advances in Neural Information Processing Systems, 35.
"""

with open(EXTENDED_PAPER_MD, "w", encoding="utf-8") as f:
    f.write(sec12 + sec3_and_refs)
print(f"Created {EXTENDED_PAPER_MD}")

compile_academic_note_docx(EXTENDED_PAPER_MD, EXTENDED_PAPER_DOCX)
print(f"Compiled {EXTENDED_PAPER_DOCX}")
