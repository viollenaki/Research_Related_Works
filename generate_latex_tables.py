#!/usr/bin/env python3
r"""
Academic LaTeX Table Generator (Updated with 30-seed, DLA Scaling, & Noise Data)
Generates publication-ready .tex tables using Pandas booktabs format.
"""

import os
import json
import numpy as np
import pandas as pd


def _group_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    groups = {}
    for r in d["runs"]:
        groups.setdefault((r["cost_type"], r["strategy"]), []).append(r)
    out = {}
    for k, rs in groups.items():
        conv_eps = [r["convergence_epoch"] for r in rs if r["converged"]]
        plat_eps = [r["plateau_epoch"] for r in rs if r["entered_plateau"]]
        out[k] = {
            "n": len(rs),
            "init_loss_mean": float(np.mean([r["initial_loss"] for r in rs])),
            "ep1_grad_mean": float(np.mean([r["epoch_1_grad_norm"] for r in rs])),
            "ep1_grad_std": float(np.std([r["epoch_1_grad_norm"] for r in rs])),
            "conv_rate": 100.0 * len(conv_eps) / len(rs),
            "conv_ep_mean": float(np.mean(conv_eps)) if conv_eps else None,
            "conv_ep_std": float(np.std(conv_eps)) if conv_eps else None,
            "plat_ep_mean": float(np.mean(plat_eps)) if plat_eps else None,
            "final_loss_mean": float(np.mean([r["final_loss"] for r in rs])),
        }
    return out
