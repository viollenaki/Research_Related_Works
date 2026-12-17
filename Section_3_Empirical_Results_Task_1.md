# Quantum Neural Networks: Complete Empirical Study of Ground-State Learning (Task 1)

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

