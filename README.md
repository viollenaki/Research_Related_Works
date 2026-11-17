# Why Quantum Neural Networks Are Hard to Train: An Empirical Study of Barren Plateaus

[![Environment: Ubuntu 24.04 WSL2](https://img.shields.io/badge/Environment-WSL2%20Ubuntu%2024.04-orange)](https://ubuntu.com/wsl)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PennyLane 0.45.1](https://img.shields.io/badge/PennyLane-0.45.1-purple.svg)](https://pennylane.ai/)
[![JAX & Optax](https://img.shields.io/badge/Accelerated-JAX%20%26%20Optax-red.svg)](https://jax.readthedocs.io/)

A comprehensive empirical and theoretical study investigating the phenomenon of **Barren Plateaus** in Parametrized Quantum Circuits (PQCs) and Quantum Neural Networks (QNNs), benchmarking their trainability against Classical Multi-Layer Perceptrons (MLPs).

---

## 🔬 Key Research Findings

1. **The Barren Desert Phenomenon**: Under random parameter initialization with global cost observables ($C_G = 1 - |\langle 0^{\otimes n}|\psi(\theta)\rangle|^2$), gradient variance decays exponentially with qubit count $\mathcal{O}(2^{-n})$. This stalls gradient-based optimization in flat plateaus ($\|\nabla \mathcal{L}\| < 0.009$).
2. **Local Minimum Trap (Anschuetz & Kiani Effect)**: While local cost observables ($C_L = 1 - \frac{1}{n}\sum_{i=1}^n \langle 0|_i \rho_i |0\rangle_i$) preserve polynomial gradient scaling in shallow circuits ($\mathcal{O}(1/n)$), they introduce sharp local minima. In empirical tests, local cost networks often become permanently trapped in spurious attractors (e.g., $C_L = 0.25$ where 3 qubits align and 1 qubit remains inverted).
3. **Identity-Guided Escape**: Initializing parameters via Near-Identity ($\sigma = 0.01$) or Narrow Gaussian distributions avoids Haar-random measure concentration, yielding immediate convergence ($C < 0.1$ at Epoch 1).
4. **Physical Shot-Noise Floor & SNR Catastrophe**: With realistic finite sampling ($N_{shots} = 1000$), shot noise ($\sigma_{shot} \approx 0.0316$) overtakes exponentially decaying gradients, making physical parameter-shift optimization completely unviable on NISQ hardware.

---

## 📂 Repository Structure

```text
├── .agents/
│   └── skills/
│       └── simulation-research-tracker/  # Skill to evaluate & log significant simulation findings
│           ├── SKILL.md
│           └── scripts/
│               └── check_significance.py # Evaluates statistical & practical significance
├── notes/
│   ├── 00_RESEARCH_OVERVIEW_AND_INDEX.md # Master research index & summary
│   ├── 01_THEORETICAL_FOUNDATIONS_AND_MATHEMATICS.md
│   ├── 02_TASK1_GROUND_STATE_EXPERIMENT_AND_FINDINGS.md
│   ├── 03_CLASSICAL_VS_QUANTUM_BENCHMARK.md
│   └── 04_TASK2_ROADMAP_MNIST_PREPARATION.md
├── plots_pilot/                          # Visualizations and diagnostic plots
├── AGENTS.md                             # Agent execution & WSL2 simulation rules
├── classical_baseline_results.json       # Classical MLP benchmark results
├── compare_classical_vs_quantum.py       # Comparative benchmark pipeline
├── plot_classical_vs_quantum.py          # Visualization for classical vs quantum comparison
├── plot_task1_results.py                 # Visualization for Task 1 experiments
├── requirements.txt                      # Python dependencies
├── task1_analytics_dashboard.html        # Interactive web dashboard of pilot findings
├── task1_pilot_results.json              # QNN pilot simulation data
└── task1_zero_state.py                   # Task 1 simulation implementation
```

---

## ⚡ Execution Environment (WSL Ubuntu)

All simulations, quantum circuit state-vector calculations, and training pipelines are designed to be executed inside **Ubuntu 24.04 on WSL2**:

```bash
# Clone the repository
git clone https://github.com/viollenaki/Research_Related_Works.git
cd Research_Related_Works

# Activate environment in WSL
wsl -d Ubuntu-24.04 bash -c "python3 -m venv quantum_env && source quantum_env/bin/activate && pip install -r requirements.txt"

# Run Task 1 Zero-State QNN Experiment
wsl -d Ubuntu-24.04 bash -c "source quantum_env/bin/activate && python3 task1_zero_state.py"

# Run Comparative Classical vs Quantum Benchmark
wsl -d Ubuntu-24.04 bash -c "source quantum_env/bin/activate && python3 compare_classical_vs_quantum.py"
```

---

## 🤖 Research Automation Skill

This repository includes an agentic skill (`.agents/skills/simulation-research-tracker/SKILL.md`) that:
- Automatically validates that heavy simulations run strictly inside **WSL Ubuntu**.
- Parses post-simulation outputs for statistical significance ($p < 0.05$ or $>10\%$ metric shifts).
- Flags critical phenomena (e.g. barren plateau mitigation, local minimum entrapment).
- Updates research documentation in `notes/` and syncs the master index.
