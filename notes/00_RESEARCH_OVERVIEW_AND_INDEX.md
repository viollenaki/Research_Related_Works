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

## Central Scientific Discoveries (Task 1 Complete)

1. **Exponential Concentration ($n=4..16$):** Under Haar-random initialization in expressive circuits (`hea`, `random_pauli`), global-cost gradient variance decays as $2^{-\alpha n}$ with $\alpha = 1.999$ ($R^2=0.9998$, dropping from $1.91\times 10^{-3}$ at $n=4$ to $1.08\times 10^{-10}$ at $n=16$). Local cost preserves shallow trainability ($\alpha = 0.397$ at $L=2$) before degrading at depth $L=4n$ ($\alpha = 1.157$).
2. **The Local Minimum Trap (Anschuetz & Kiani Effect):** Across 30 Adam seeds on $n=4$, Local Random failed to converge in **30% of runs** (9/30 trapped at $C_L \approx 0.25$ or $0.12$), increasing to **36.7%** under $N_{\mathrm{shots}}=1000$ and **86.7% (13/15)** under plain SGD.
3. **Lie Algebra Predicts Trainability:** Exact DLA dimensions distinguish plateau-prone circuits ($\dim(\mathfrak{g}) = 4^n-1$) from polynomial-DLA circuits (`tfim`: $n(2n-1)$, `symmetry`: $\mathcal{O}(n^3)$). With $S_n$-symmetry, circuits remain plateau-free up to $n=16, L=32$ ($\alpha = 0.025$, $\mathrm{Var} = 4.28\times 10^{-2}$). Across all 4 families, $\log \dim(\mathfrak{g})$ strongly anti-correlates with $\log \mathrm{Var}$ ($\rho = -0.7919, p = 5.16\times 10^{-7}$).
4. **Identity-Guided Escape:** Narrow Gaussian ($\sigma = 0.1$) and Near-Identity ($\sigma = 0.01$) initializations achieve **100% convergence at Epoch $1.0 \pm 0.0$** ($p_{\text{Holm}} \le 2.9\times 10^{-23}$ vs Random).
5. **Hardware Critical Depth Floor:** Under realistic Superconducting Hardware noise and $N_{\mathrm{shots}}=1000$ ($\sigma_{\hat{g}} = 0.0224$), local-cost gradients drop below the physical SNR floor at $L_{\mathrm{crit}} = 32$ ($n=6$), $16$ ($n=8$), and $4$ ($n=10$), while global-cost gradients fall below the floor immediately at $L_{\mathrm{crit}} = 1$ for $n \ge 8$.
