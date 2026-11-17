#!/usr/bin/env python3
"""
Visualization and Analysis for Task 1: Zero State Training
Generates comparison plots and LaTeX/Markdown summary tables.
"""

import json
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

def generate_plots(results_file="task1_results.json", output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    with open(results_file, "r") as f:
        data = json.load(f)

    runs = data["runs"]
    epochs = data["metadata"]["epochs"]
    n_qubits = data["metadata"]["n_qubits"]

    # Group runs by (cost_type, strategy)
    grouped = {}
    for r in runs:
        key = (r["cost_type"], r["strategy"])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)

    print(f"Loaded {len(runs)} runs from {results_file}.")

    # 1. Figure: Loss Curves (Mean +- 1 std)
    plt.figure(figsize=(12, 6))
    colors = {
        ("global", "random"): "#e41a1c",
        ("global", "near_identity"): "#377eb8",
        ("global", "narrow_gaussian"): "#4daf4a",
        ("local", "random"): "#984ea3",
        ("local", "near_identity"): "#ff7f00",
        ("local", "narrow_gaussian"): "#a65628",
    }

    plt.subplot(1, 2, 1)
    for (cost_type, strategy), run_list in grouped.items():
        if cost_type == "global":
            all_losses = np.array([r["losses"] for r in run_list])
            mean_l = np.mean(all_losses, axis=0)
            std_l = np.std(all_losses, axis=0)
            ep_axis = np.arange(1, epochs + 1)
            plt.plot(ep_axis, mean_l, label=f"{strategy.replace('_', ' ').title()}", color=colors.get((cost_type, strategy), "black"))
            plt.fill_between(ep_axis, np.maximum(0, mean_l - std_l), mean_l + std_l, alpha=0.15, color=colors.get((cost_type, strategy), "black"))
    plt.axhline(0.1, color="grey", linestyle="--", alpha=0.7, label="Convergence Threshold (0.1)")
    plt.xlabel("Epoch")
    plt.ylabel("Global Loss $C_G$")
    plt.title(f"Global Cost Function ($n={n_qubits}$ Qubits)")
    plt.ylim(-0.02, 1.05)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    for (cost_type, strategy), run_list in grouped.items():
        if cost_type == "local":
            all_losses = np.array([r["losses"] for r in run_list])
            mean_l = np.mean(all_losses, axis=0)
            std_l = np.std(all_losses, axis=0)
            ep_axis = np.arange(1, epochs + 1)
            plt.plot(ep_axis, mean_l, label=f"{strategy.replace('_', ' ').title()}", color=colors.get((cost_type, strategy), "black"))
            plt.fill_between(ep_axis, np.maximum(0, mean_l - std_l), mean_l + std_l, alpha=0.15, color=colors.get((cost_type, strategy), "black"))
    plt.axhline(0.1, color="grey", linestyle="--", alpha=0.7, label="Convergence Threshold (0.1)")
    plt.xlabel("Epoch")
    plt.ylabel("Local Loss $C_L$")
    plt.title(f"Local Cost Function ($n={n_qubits}$ Qubits)")
    plt.ylim(-0.02, 0.6)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_fig_path = os.path.join(output_dir, "loss_comparison.png")
    plt.savefig(loss_fig_path, dpi=300)
    plt.close()
    print(f"Saved: {loss_fig_path}")

    # 2. Figure: Gradient Norm (Log scale)
    plt.figure(figsize=(10, 5))
    for (cost_type, strategy), run_list in grouped.items():
        all_grads = np.array([r["grad_norms"] for r in run_list])
        mean_g = np.mean(all_grads, axis=0)
        label = f"{cost_type.capitalize()} - {strategy.replace('_', ' ').title()}"
        plt.semilogy(np.arange(1, epochs + 1), mean_g, label=label, color=colors.get((cost_type, strategy), "black"))
    plt.axhline(0.001, color="red", linestyle=":", label="Plateau Trigger (0.001)")
    plt.xlabel("Epoch")
    plt.ylabel(r"Gradient Norm $\|\nabla_\theta C\|_2$ (Log scale)")
    plt.title(f"Gradient Magnitude Dynamics during 500 Epochs ($n={n_qubits}$)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    grad_fig_path = os.path.join(output_dir, "gradient_norms.png")
    plt.savefig(grad_fig_path, dpi=300)
    plt.close()
    print(f"Saved: {grad_fig_path}")

    # 3. Print Summary Table
    print("\n" + "=" * 90)
    print(f"{'Cost Type':<10} | {'Strategy':<16} | {'Ep 1 Grad':<12} | {'Conv Rate':<10} | {'Mean Ep Conv':<14} | {'Plateau %':<10} | {'Final Loss':<10}")
    print("-" * 90)
    for (cost_type, strategy), run_list in sorted(grouped.items()):
        n_seeds = len(run_list)
        conv_epochs = [r["convergence_epoch"] for r in run_list if r["converged"]]
        conv_rate = len(conv_epochs) / n_seeds * 100.0
        plateau_count = sum(1 for r in run_list if r["entered_plateau"])
        plateau_rate = plateau_count / n_seeds * 100.0
        mean_ep1_g = np.mean([r["epoch_1_grad_norm"] for r in run_list])
        mean_conv_ep = f"{np.mean(conv_epochs):.1f} ± {np.std(conv_epochs):.1f}" if conv_epochs else "N/A"
        mean_final_l = np.mean([r["final_loss"] for r in run_list])
        print(f"{cost_type:<10} | {strategy:<16} | {mean_ep1_g:<12.5f} | {conv_rate:<9.1f}% | {mean_conv_ep:<14} | {plateau_rate:<9.1f}% | {mean_final_l:<10.5f}")
    print("=" * 90 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="task1_results.json")
    parser.add_argument("--outdir", default="plots")
    args = parser.parse_args()
    if os.path.exists(args.file):
        generate_plots(args.file, args.outdir)
    else:
        print(f"File {args.file} not found yet. Run task1_zero_state.py first!")
