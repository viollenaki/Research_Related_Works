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

