#!/usr/bin/env python3
"""Summarizes all Task 1 JSON outputs cleanly for tables, plots, and paper text."""
import json
import numpy as np
from scipy import stats


def summarize_training(path, label):
    with open(path, "r") as f:
        d = json.load(f)
    print(f"\n=== {label} ({path}) ===")
    groups = {}
    for r in d["runs"]:
        groups.setdefault((r["cost_type"], r["strategy"]), []).append(r)
    for (ct, st), rs in groups.items():
        n = len(rs)
        ep1_g = [r["epoch_1_grad_norm"] for r in rs]
        init_l = [r["initial_loss"] for r in rs]
        fin_l = [r["final_loss"] for r in rs]
        conv_eps = [r["convergence_epoch"] for r in rs if r["converged"]]
        plat_eps = [r["plateau_epoch"] for r in rs if r["entered_plateau"]]
        trapped = [r for r in rs if not r["converged"]]
        print(
            f"  {ct:6s} | {st:15s} | N={n:2d} | "
            f"InitLoss={np.mean(init_l):.4f}+-{np.std(init_l):.4f} | "
            f"Ep1Grad={np.mean(ep1_g):.4f}+-{np.std(ep1_g):.4f} | "
            f"Conv={len(conv_eps)}/{n} ({100*len(conv_eps)/n:.1f}%) "
            f"Ep={(np.mean(conv_eps) if conv_eps else float('nan')):.1f}+-{(np.std(conv_eps) if conv_eps else float('nan')):.1f} | "
            f"Plat={len(plat_eps)}/{n} (avgEp={(np.mean(plat_eps) if plat_eps else float('nan')):.1f}) | "
            f"Trapped={len(trapped)}/{n} | FinalLoss={np.mean(fin_l):.4f}+-{np.std(fin_l):.4f}"
        )


def main():
    summarize_training("task1_exact_30seeds.json", "Task 1 Exact (Analytic, 30 seeds, Adam)")
    summarize_training("task1_shots_30seeds.json", "Task 1 Finite Shots (1000 shots, 30 seeds, Adam)")
    summarize_training("task1_sgd_sensitivity.json", "Task 1 SGD Sensitivity (15 seeds, lr=0.05)")

    with open("classical_baseline_results.json", "r") as f:
        cd = json.load(f)
    print("\n=== Classical MLP Baseline (30 seeds) ===")
    for k, v in cd["multi_seed_summary"].items():
        print(f"  {k:15s}: {v}")

    with open("task1_scaling_noise_results.json", "r") as f:
        sd = json.load(f)
    print("\n=== Scaling Alpha Fits (Var ~ 2^(-alpha * n)) ===")
    for k, v in sd["noiseless"]["alpha_fits"].items():
        print(f"  {k:34s}: alpha={v['alpha']:.4f} [{v['alpha_ci95_low']:.4f}, {v['alpha_ci95_high']:.4f}], R2={v['r_squared']:.4f}")

    print("\n=== Noisy Critical Depths (selected n=4,6,8,10) ===")
    for item in sd["noisy"]["critical_depths"]:
        print(f"  {item['label']:24s} | {item['cost_type']:6s} | n={item['n_qubits']:2d} | beta={item['beta']:.4f} | L_crit={item['critical_depth_L']}")


if __name__ == "__main__":
    main()
