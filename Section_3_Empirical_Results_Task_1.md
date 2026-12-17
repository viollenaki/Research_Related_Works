# Quantum Neural Networks: Complete Empirical Study of Ground-State Learning (Task 1)

**Author / Researcher:** Akbar Sharipov (Extension & Replication Study)

## 1  Context & Relation to Methodology
Following the experimental protocol established in Section 2 (Methodology), we complete the full empirical pipeline for **Task 1 (Ground-State Learning)**, training parameterized quantum circuits to prepare the all-zero state $|0^{\otimes n}\rangle$. This synthetic testbed isolates the five core factors of our study:
1. **System Size & Depth:** $n \in \{4, 6, 8, 10, 12, 14, 16\}$ qubits without noise ($L \in \{1, 2, 4, 8, 16, 32\}$) and $n \in \{4, 6, 8, 10\}$ with noise;
2. **Observable Locality:** Global projector cost ($C_G$) versus Local 1-qubit marginal cost ($C_L$);
3. **Parameter Initialization:** Haar-Random ($\mathcal{U}[0,2\pi)$), Near-Identity ($\sigma=0.01$), and Narrow Gaussian ($\sigma=0.1$);
4. **Circuit Structure & DLA:** Hardware-Efficient (`hea`), Random Pauli (`random_pauli`), 1D Transverse-Field Ising (`tfim`), and $S_n$-Equivariant (`symmetry`);
5. **Physical Noise & Finite Sampling:** Exact state-vector, $N_{\mathrm{shots}}=1000$ parameter-shift sampling, and noisy density-matrix channels (Depolarizing, Amplitude Damping, and Superconducting Hardware noise).

