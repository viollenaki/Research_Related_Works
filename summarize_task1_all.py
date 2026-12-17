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
