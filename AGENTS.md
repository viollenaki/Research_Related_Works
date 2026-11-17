# Workspace Guidelines: Research Related Works (QNN & Classical ML)

## 1. Execution Environment: WSL Ubuntu Mandatory
- **Operating System Requirement**: All simulations, training scripts, Qiskit/PennyLane workflows, benchmarks, and computationally intensive tasks **MUST** be executed inside **WSL Ubuntu (`Ubuntu-24.04`)**.
- **Virtual Environment**: Use the pre-configured Python environment located at `quantum_env` (accessible in WSL via `/mnt/c/Users/tanak/Desktop/Research_Related_Works/quantum_env`).
- **Standard Execution Pattern**:
  ```bash
  wsl -d Ubuntu-24.04 bash -c "cd /mnt/c/Users/tanak/Desktop/Research_Related_Works && source quantum_env/bin/activate && python3 <script_name>.py <args>"
  ```
- **Do not** run numerical/quantum simulations using Windows host Python or command prompt directly.

---

## 2. Post-Simulation Analysis & Research Tracking
- **Automatic Significance Assessment**:
  - Whenever a simulation or benchmark completes, inspect the output data (cost curves, gradient variance across layers/qubits, barren plateau indicators, wall-clock time, accuracy).
  - Use the workspace skill `simulation-research-tracker` (`.agents/skills/simulation-research-tracker/SKILL.md`).
- **Research Notes Documentation**:
  - If a simulation yields **statistically or physically significant results** (e.g., loss reduction > 10%, barren plateau alleviation, variance scaling shift, novel quantum-classical comparison outcome):
    1. Immediately update or create notes in the `notes/` directory.
    2. Document parameters, seed values, observed anomalies, and theoretical implications.
    3. Update `notes/00_RESEARCH_OVERVIEW_AND_INDEX.md` with the new experiment date, summary, and cross-references.
    4. Regenerate or update plots in `plots_pilot/` or dashboard artifacts if applicable.

---

## 3. GitHub & Version Control
- All modifications to scripts, documentation, and key research notes should be committed cleanly with descriptive messages.
- Never commit `quantum_env/`, caches, or ephemeral large binary dumps.
