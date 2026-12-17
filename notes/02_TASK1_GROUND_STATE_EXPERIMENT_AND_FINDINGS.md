# 02. Task 1: Ground State Learning Experiment & Findings

## 1. Experimental Protocol
- **Target State:** Ground state $|0^{\otimes n}\rangle$ ($n=4$ qubits for multi-seed training; $n \in \{4, 6, 8, 10, 12, 14, 16\}$ for noiseless scaling; $n \in \{4, 6, 8, 10\}$ for noisy scaling).
- **Circuit Families:**
  1. Hardware-Efficient Ansatz (`hea`): $R_Y, R_Z$ + cyclic `CNOT` (full $\mathfrak{su}(2^n)$, $\dim(\mathfrak{g}) = 4^n - 1$).
  2. Random Pauli (`random_pauli`): Random Pauli rotations + cyclic `CZ` (full $\mathfrak{su}(2^n)$, $\dim(\mathfrak{g}) = 4^n - 1$).
  3. 1D Transverse-Field Ising Model (`tfim`): $R_{ZZ} + R_X$ (polynomial DLA, $\dim(\mathfrak{g}) = n(2n-1)$).
  4. $S_n$-Equivariant (`symmetry`): Shared $R_X, R_Y$ + all-to-all $R_{ZZ}$ (polynomial DLA, $\mathcal{O}(n^3)$).
- **Optimizer & Horizon:** Adam ($\eta = 0.01$, 500 epochs, 30 seeds) + SGD sensitivity check ($\eta = 0.05$, 15 seeds).
- **Measurement Regimes:** Exact statevector (`shots=None`), finite sampling (`shots=1000` with Parameter-Shift Rule), and noisy density-matrix simulation (Depolarizing & Amplitude Damping at $0.1\%, 0.5\%, 1.0\%$, plus Superconducting Hardware noise).

---

## 2. Quantitative Multi-Seed Empirical Results (30 Seeds, $n=4$)

### A. Exact State-Vector & Finite-Shot ($N_{\mathrm{shots}}=1000$) Training Benchmarks

| Configuration | Cost | Init Strategy | Shots | Ep 1 Loss | Ep 1 Grad Norm | Conv. Rate | Conv. Epoch ($C<0.1$) | Plateau Ep ($\bar{g}<10^{-3}$) | Final Loss ($t=500$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G-Rand-Exact** | Global | Random | Analytic | $0.9273$ | $0.1420 \pm 0.0823$ | **100.0%** (30/30) | $139.9 \pm 35.1$ | $316.0$ | $0.0000$ |
| **G-Id-Exact** | Global | Near-Identity | Analytic | $0.0000$ | $0.0136 \pm 0.0034$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $87.1$ | $0.0000$ |
| **G-Gauss-Exact** | Global | Narrow Gauss | Analytic | $0.0194$ | $0.1337 \pm 0.0334$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $127.0$ | $0.0000$ |
| **L-Rand-Exact** | Local | Random | Analytic | $0.4911$ | $0.1583 \pm 0.0529$ | **70.0%** (21/30) | $201.5 \pm 92.0$ | $318.5$ | **$0.0708$ (9/30 Trapped)** |
| **L-Id-Exact** | Local | Near-Identity | Analytic | $0.0000$ | $0.0096 \pm 0.0026$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $77.4$ | $0.0002$ |
| **L-Gauss-Exact** | Local | Narrow Gauss | Analytic | $0.0134$ | $0.0939 \pm 0.0253$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $125.9$ | $0.0001$ |
| **G-Rand-Shots** | Global | Random | 1000 | $0.9290$ | $0.1445 \pm 0.0819$ | **100.0%** (30/30) | $137.2 \pm 34.6$ | None (Noise floor) | $0.0002$ |
| **L-Rand-Shots** | Local | Random | 1000 | $0.4926$ | $0.1587 \pm 0.0525$ | **63.3%** (19/30) | $191.1 \pm 82.8$ | None (Noise floor) | **$0.0826$ (11/30 Trapped)** |

### B. Plain SGD Sensitivity Check (15 Seeds, $\eta = 0.05$)
- **Global Random (SGD):** $86.7\%$ ($13/15$) converged; mean conv. epoch $266.5 \pm 99.9$; mean final loss $0.0522$.
- **Local Random (SGD):** Only **$13.3\%$ ($2/15$) converged**; **$13/15$ ($86.7\%$) trapped** in local minima with mean final loss $0.2173 \pm 0.0979$. This confirms that the local-cost trap is topological and not an Adam artifact.

---

## 3. Scaling ($n=4..16$), Dynamical Lie Algebra (DLA), & Noise Results

### A. Exponential vs. Polynomial Scaling ($\mathrm{Var}[\partial_\theta C] \propto 2^{-\alpha n}$, 400 samples/pt)
- **Expressive Families (`hea`, `random_pauli`, $\dim(\mathfrak{g}) = 4^n-1$):**
  - Global Deep ($L=16$ / $L=4n$): $\alpha = 1.9987$ ($[1.965, 2.041]$, $R^2 = 0.9998$) for HEA; $\alpha = 2.0028$ ($R^2 = 0.9999$) for Random Pauli — confirming exact $\mathcal{O}(4^{-n})$ rank-1 projector decay ($1.91\times 10^{-3}$ at $n=4 \to 1.08\times 10^{-10}$ at $n=16$).
  - Local Shallow ($L=2$): $\alpha = 0.3966$ ($R^2 = 0.9093$) — polynomial preservation ($\mathrm{Var} = 7.18\times 10^{-5}$ at $n=16$).
  - Local Deep ($L=4n$): transitions back into barren plateau ($\alpha = 1.1569$, $R^2 = 0.9970$).
- **Structured Families (`tfim`, `symmetry`):**
  - `tfim` ($\dim(\mathfrak{g}) = n(2n-1)$: $28$ at $n=4$, $120$ at $n=8$): Local Cost remains trainable even at $L=4n$ ($\alpha = 0.4087$, $\mathrm{Var} = 5.23\times 10^{-5}$ at $n=16, L=32$).
  - `symmetry` ($S_n$-Equivariant, $\dim(\mathfrak{g}) = 33$ at $n=4$, $161$ at $n=8$): completely plateau-free for both Local ($\alpha = 0.0249$, $\mathrm{Var} = 4.28\times 10^{-2}$ at $n=16, L=32$) and Global ($\alpha = 0.1121$, $\mathrm{Var} = 2.93\times 10^{-2}$).
- **DLA Predictive Power:** Spearman rank correlation between $\log_{10}\dim(\mathfrak{g})$ and $\log_{10}\mathrm{Var}[\partial_\theta C_L]$ across all 4 families ($n=4..16$) is **$\rho = -0.7919$ ($p = 5.16 \times 10^{-7}$)** for deep circuits and **$\rho = -0.7889$ ($p = 6.10 \times 10^{-7}$)** for shallow circuits.
- **Mann–Whitney U Tests (Holm–Bonferroni corrected, $n=8, L=4$):** All initialization comparisons (`Random` vs `Near-Identity` and `Narrow Gaussian`) are highly significant ($p_{\text{Holm}} \le 2.9 \times 10^{-23}$).
- **Multi-Factor OLS Regression ($R^2 = 0.6233$):** $\log_{10}\mathrm{Var}$ decreases with `n_qubits` ($-0.7116$), `n_layers` ($-0.0619$), and `noise_pct` ($-1.2751$), while increasing with `n_x_local` ($+0.3323$) and `n_x_struct` ($+0.3719$).

### B. Noise-Induced Barren Plateaus & Critical Depth ($N_{\mathrm{shots}}=1000$ Floor $\sigma_{\hat{g}} = 0.0224$)
- **Depolarizing 0.5% (Local):** $\beta = 0.2658$ ($L_{\mathrm{crit}}=32$) at $n=6$; $\beta = 0.3863$ ($L_{\mathrm{crit}}=16$) at $n=8$; $\beta = 1.0092$ ($L_{\mathrm{crit}}=4$) at $n=10$.
- **Depolarizing 1.0% (Local):** $\beta = 0.3506$ ($L_{\mathrm{crit}}=32$) at $n=4$; $\beta = 0.5036$ ($L_{\mathrm{crit}}=16$) at $n=6$; $\beta = 0.7043$ ($L_{\mathrm{crit}}=4$) at $n=8$; $\beta = 1.4018$ ($L_{\mathrm{crit}}=4$) at $n=10$.
- **Amplitude Damping 1.0% (Local):** roughly half the decay rate of depolarizing ($\beta = 0.2662, L_{\mathrm{crit}}=32$ at $n=6$; $\beta = 0.3891, L_{\mathrm{crit}}=16$ at $n=8$).
- **Superconducting Hardware Model (Local):** $L_{\mathrm{crit}} = 32$ ($n=6$), $L_{\mathrm{crit}} = 16$ ($n=8$), $L_{\mathrm{crit}} = 4$ ($n=10$); for Global Cost at $n=8, 10$, gradients drop below the shot-noise floor immediately at **$L_{\mathrm{crit}} = 1$**.

---

## 4. Major Scientific Discoveries
1. **The Anschuetz & Kiani Local Minimum Trap:** Across 30 Adam seeds, Local Random failed in **30% of runs** (9/30 trapped at $C_L \approx 0.25$ or $0.12$), rising to **36.7%** under 1000 shots and **86.7% (13/15)** under plain SGD.
2. **Distinguishing Plateau Types:**
   - **Convergence Plateau (Beneficial):** $\bar{g} < 0.001$ while $C < 0.01$ (Global minimum reached).
   - **Barren Plateau / Optimization Trap (Pathological):** $\bar{g} < 0.001$ while $C \ge 0.1$ (Desert or local pothole).
3. **The Finite Shots Accuracy Paradox:** Physical sampling ($N_{\mathrm{shots}}=1000$) sets a gradient floor $\sigma_{\hat{g}} \approx 0.0224$, establishing strict critical depths $L_{\mathrm{crit}}$ beyond which hardware noise swamps parameter-shift gradients.

---

## 5. Generated Publication Assets
- **LaTeX Tables (`academic_tables/`):** `table1_task1_benchmarks.tex`, `table2_classical_vs_quantum.tex`, `table3_shots_hardware_accuracy.tex`, `table4_dla_scaling.tex`, `table5_noisy_critical_depth.tex`.
- **Vintage Journal Figures (`vintage_figures/` & `figures/`):**
  - `fig1_barren_plateau_vintage` (4–16 qubit empirical scaling across circuit families)
  - `fig2_loss_trajectories_vintage` (30-seed mean $\pm$ SD trajectories + trapped seed)
  - `fig3_hatched_bars_vintage` (30-seed convergence epochs & trap rates)
  - `fig4_classical_vs_quantum_vintage` (30-seed Classical MLP vs QNN)
  - `fig5_dla_vs_variance_vintage` (DLA dimension vs gradient variance, $\rho = -0.79$)
  - `fig6_noisy_critical_depth_vintage` (Noise-induced depth decay vs 1000-shot SNR floor)
