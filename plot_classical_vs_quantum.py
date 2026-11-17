#!/usr/bin/env python3
"""
Generate side-by-side Classical vs Quantum comparison figure.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os

with open("classical_baseline_results.json") as f:
    classical_data = json.load(f)

with open("task1_pilot_results.json") as f:
    quantum_data = json.load(f)

epochs = np.arange(1, 501)

# Extract quantum runs
q_runs = { (r["cost_type"], r["strategy"]): r for r in quantum_data["runs"] }

plt.figure(figsize=(14, 6))

# Panel 1: Loss curves comparison (Random Init)
plt.subplot(1, 2, 1)
plt.plot(epochs, classical_data["random"]["losses"], label="Classical NN (Random)", color="#2563eb", linewidth=2.5)
plt.plot(epochs, q_runs[("global", "random")]["losses"], label="QNN Global Cost (Random)", color="#dc2626", linewidth=2.5)
plt.plot(epochs, q_runs[("local", "random")]["losses"], label="QNN Local Cost (Random, Trapped)", color="#9333ea", linewidth=2.5, linestyle="--")
plt.axhline(0.1, color="grey", linestyle=":", label="Convergence Threshold (0.1)")
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Loss Value", fontsize=11)
plt.title("Optimization Loss: Classical vs. Quantum (Random Init)", fontsize=12, fontweight="bold")
plt.xlim(0, 500)
plt.ylim(-0.02, 1.05)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Panel 2: Gradient Norms on Log Scale
plt.subplot(1, 2, 2)
plt.semilogy(epochs, classical_data["random"]["grad_norms"], label="Classical NN Grad", color="#2563eb", linewidth=2.5)
plt.semilogy(epochs, q_runs[("global", "random")]["grad_norms"], label="QNN Global Grad (Barren Desert)", color="#dc2626", linewidth=2)
plt.semilogy(epochs, q_runs[("local", "random")]["grad_norms"], label="QNN Local Grad (Local Trap)", color="#9333ea", linewidth=2, linestyle="--")
plt.axhline(0.001, color="red", linestyle=":", label="Barren Plateau Trigger (0.001)")
plt.xlabel("Epoch", fontsize=11)
plt.ylabel(r"Gradient Norm $\|\nabla_\theta C\|_2$ (Log Scale)", fontsize=11)
plt.title("Gradient Dynamics: Classical vs. Quantum (Log Scale)", fontsize=12, fontweight="bold")
plt.xlim(0, 500)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, which="both")

plt.tight_layout()
os.makedirs("plots_pilot", exist_ok=True)
plt.savefig("plots_pilot/classical_vs_quantum.png", dpi=300)
plt.close()
print("Saved plots_pilot/classical_vs_quantum.png")
