# 02. Task 1: Ground State Learning Experiment & Findings

## 1. Experimental Protocol
- **Target State:** Ground state $|0^{\otimes n}\rangle$ ($n=4$ qubits).
- **Ansatz:** Hardware-Efficient Ansatz with 2 layers of single-qubit rotations followed by cyclic CNOT entanglers:
  - 2-angle ($R_Y, R_Z$) or 3-angle ($R_Y, R_Z, R_Y$ / `qml.Rot`).
- **Optimizer:** Adam with strictly fixed learning rate $\eta = 0.01$.
- **Training Horizon:** Exactly 500 epochs per trial.
- **Batching:** Full-batch analytical state / 1000-shot expectation values.
- **Seeds:** 30 to 50 distinct random seeds (recorded: e.g. 70430, 42, etc.).

---

