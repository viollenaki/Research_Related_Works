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

