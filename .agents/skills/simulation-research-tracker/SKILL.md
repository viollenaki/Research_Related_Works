---
name: simulation-research-tracker
description: >-
  Tracks, analyzes, and documents significant findings from quantum and classical simulations.
  Triggers after executing simulations or benchmark runs to detect breakthroughs, barren plateau
  indicators, and statistical significance, automatically logging notable updates to the research notes.
---

# Simulation Research Tracker Skill

This skill enforces best practices for running scientific quantum/classical simulations, evaluating their statistical and physical significance, and automatically keeping research documentation up-to-date.

---

## 1. Execution Environment: WSL Ubuntu

> [!IMPORTANT]
> All simulations, model training, analytical scripts, and heavy computations **MUST** be executed within **WSL Ubuntu** (`Ubuntu-24.04`).
>
> Execution command template:
> ```bash
> wsl -d Ubuntu-24.04 bash -c "cd /mnt/c/Users/tanak/Desktop/Research_Related_Works && source quantum_env/bin/activate && python3 <script_name>.py <args>"
> ```
> Never run simulation jobs directly in Windows cmd/powershell to ensure deterministic Linux environments, CUDA/JAX/Qiskit compatibility, and reproducibility.

---

## 2. Post-Simulation Evaluation Workflow

Whenever a simulation or benchmark script (e.g., `task1_zero_state.py`, `compare_classical_vs_quantum.py`, etc.) completes:

### Step 1: Extract Key Metrics
Inspect the generated results (e.g., JSON artifacts or stdout metrics):
- **Quantum Gradient Variance**: $\text{Var}[\partial_\theta \mathcal{L}]$ across qubits $n$ and depth $L$ (check for exponential suppression indicating Barren Plateaus).
- **Optimization Trajectory**: Convergence speed, final loss, cost function variance, saddle-point escapes.
- **Comparative Baseline**: Quantum model vs Classical MLP/CNN on identical tasks (sample complexity, wall-clock time, parameter count).
- **Noise & Perturbation**: Impact of depolarizing noise, gate fidelity, or finite-shot sampling.

### Step 2: Significance Assessment
Determine if the result warrants inclusion in research notes:
- **Major Finding (Include immediately)**:
  - Prevention or postponement of barren plateaus (e.g., zero/identity initialization vs random Haar state).
  - Statistically significant improvement in loss ($> 10\%$ relative delta, or $p < 0.05$ across multi-seed runs).
  - Quantum advantage or disadvantage clear boundary identification (qubit scaling limits).
  - Unexpected phase transitions or anomalous trainability phenomena.
- **Incremental/Baseline (Log summary)**:
  - Standard hyperparameter sweeps that confirm existing theoretical bounds.

### Step 3: Automated Research Documentation Update
When significant changes or insights are detected:
1. **Append / Update `notes/`**:
   - For ground state / ansatz trainability findings $\rightarrow$ update `notes/02_TASK1_GROUND_STATE_EXPERIMENT_AND_FINDINGS.md`.
   - For comparative benchmarks $\rightarrow$ update `notes/03_CLASSICAL_VS_QUANTUM_BENCHMARK.md`.
   - For MNIST or classifier work $\rightarrow$ update `notes/04_TASK2_ROADMAP_MNIST_PREPARATION.md`.
   - For standalone breakthroughs $\rightarrow$ create `notes/EXPERIMENT_<TOPIC>_<DATE>.md`.
2. **Update Index**:
   - Synchronize `notes/00_RESEARCH_OVERVIEW_AND_INDEX.md` with the new experiment date, key conclusion, and artifact links.
3. **Artifact Visualizations**:
   - Ensure corresponding plots in `plots_pilot/` or dashboard `task1_analytics_dashboard.html` are refreshed and linked.

---

## 3. Significance Check Utility

To programmatically compare two result JSON files, run:
```bash
wsl -d Ubuntu-24.04 bash -c "python3 .agents/skills/simulation-research-tracker/scripts/check_significance.py --baseline <baseline.json> --candidate <candidate.json>"
```
