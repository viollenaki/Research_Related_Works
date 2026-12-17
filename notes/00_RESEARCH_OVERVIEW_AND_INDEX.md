# Quantum Neural Network Research Notes
## Study: *Why Quantum Neural Networks Are Hard to Train: An Empirical Study of Barren Plateaus*
**Author / Researcher:** Akbar Sharipov & Research Group  
**Lab Environment:** Ubuntu 24.04 (WSL2) on Windows 11  
**Hardware Specifications:** Intel Core Ultra 7 185H CPU, NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)  
**Core Software Stack:** Python 3.12, PennyLane 0.45.1, JAX 0.12, Optax 0.2, Qiskit-Aer  

---

## Master Index of Research Notes

1. **[01_THEORETICAL_FOUNDATIONS_AND_MATHEMATICS.md](file:///c:/Users/tanak/Desktop/Research_Related_Works/notes/01_THEORETICAL_FOUNDATIONS_AND_MATHEMATICS.md)**
   - Theoretical origin of Barren Plateaus (Haar measure concentration).
   - Global Cost ($C_G$) vs. Local Cost ($C_L$) formal operator definitions.
   - Parameter initialization strategies: Haar-random vs. Near-Identity vs. Narrow Gaussian.
   - The Parameter-Shift Rule and finite measurement shot noise ($\sigma_{\hat{g}} = 1/\sqrt{2 N_{shots}} \approx 0.0224$).

2. **[02_TASK1_GROUND_STATE_EXPERIMENT_AND_FINDINGS.md](file:///c:/Users/tanak/Desktop/Research_Related_Works/notes/02_TASK1_GROUND_STATE_EXPERIMENT_AND_FINDINGS.md)**
   - **Completed Task 1 Suite:** 30-seed exact & finite-shot ($N_{\mathrm{shots}}=1000$) training, 15-seed SGD sensitivity check, 4–16 qubit & 1–32 layer scaling across 4 circuit families (`hea`, `random_pauli`, `tfim`, `symmetry`).
   - Exact Dynamical Lie Algebra (DLA) dimensions ($\dim(\mathfrak{g}) = 4^n-1$ vs $n(2n-1)$ vs $\mathcal{O}(n^3)$) and Spearman prediction ($\rho = -0.79, p = 5.2\times 10^{-7}$).
   - Noise-induced barren plateaus (Depolarizing, Amplitude Damping, Superconducting Hardware) and critical depths $L_{\mathrm{crit}}$.
   - 5 LaTeX booktabs tables in `academic_tables/` and 6 vintage archival figures in `vintage_figures/` & `figures/`.

3. **[03_CLASSICAL_VS_QUANTUM_BENCHMARK.md](file:///c:/Users/tanak/Desktop/Research_Related_Works/notes/03_CLASSICAL_VS_QUANTUM_BENCHMARK.md)**
   - 30-seed head-to-head comparison: Classical MLP ($\mathbb{R}^{16}$, $8.8 \pm 8.7$ epochs, 100% conv.) vs. QNN Global ($139.9 \pm 35.1$ epochs) vs. QNN Local (70% conv., 30% trapped at $C_L=0.25$).

4. **[04_TASK2_ROADMAP_MNIST_PREPARATION.md](file:///c:/Users/tanak/Desktop/Research_Related_Works/notes/04_TASK2_ROADMAP_MNIST_PREPARATION.md)**
   - Next Phase — Transition to real-world data: MNIST handwritten digit classification (PCA $\to n$ angles, mini-batch Adam, cross-entropy loss, noise & DLA validation on non-identity targets).

---

