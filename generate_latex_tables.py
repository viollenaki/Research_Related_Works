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


def generate_academic_tables(output_dir="academic_tables"):
    os.makedirs(output_dir, exist_ok=True)

    exact = _group_stats("task1_exact_30seeds.json")
    shots = _group_stats("task1_shots_30seeds.json")
    with open("classical_baseline_results.json", "r", encoding="utf-8") as f:
        classical = json.load(f)["multi_seed_summary"]
    with open("task1_scaling_noise_results.json", "r", encoding="utf-8") as f:
        scaling = json.load(f)

    # -------------------------------------------------------------
    # Table 1: Task 1 30-Seed Empirical Convergence & Barren Plateau Metrics
    # -------------------------------------------------------------
    rows1 = []
    for ct, ct_lbl in [("global", "Global ($C_G$)"), ("local", "Local ($C_L$)")]:
        for st, st_lbl in [("random", r"Random $\mathcal{U}[0,2\pi)$"), ("near_identity", "Near-Identity"), ("narrow_gaussian", "Narrow Gaussian")]:
            s = exact[(ct, st)]
            conv_str = f"{s['conv_ep_mean']:.1f} $\\pm$ {s['conv_ep_std']:.1f}" if s["conv_ep_mean"] is not None else "Failed"
            plat_str = f"{s['plat_ep_mean']:.1f}" if s["plat_ep_mean"] is not None else "None"
            outcome = "Global Minima" if s["conv_rate"] == 100.0 else f"{s['conv_rate']:.0f}\\% Conv (Trap)"
            rows1.append({
                "Cost": ct_lbl,
                "Init Strategy": st_lbl,
                "Init Loss": f"{s['init_loss_mean']:.4f}",
                "Ep1 Grad $\\|\\nabla C\\|_2$": f"{s['ep1_grad_mean']:.4f} $\\pm$ {s['ep1_grad_std']:.4f}",
                "Conv. Rate": f"{s['conv_rate']:.1f}\\%",
                "Conv. Epoch": conv_str,
                "Plateau Ep.": plat_str,
                "Final Loss": f"{max(0.0, s['final_loss_mean']):.4f}",
                "Outcome": outcome,
            })
    df1 = pd.DataFrame(rows1)
    t1_path = os.path.join(output_dir, "table1_task1_benchmarks.tex")
    with open(t1_path, "w", encoding="utf-8") as f:
        f.write(df1.to_latex(
            index=False, escape=False, column_format="llccccccp{2.3cm}",
            caption="30-seed empirical benchmark of QNN training on Task 1 ($n=4$ qubits, $L=2$ layers, Adam $\\eta=0.01$, 500 epochs).",
            label="tab:task1_empirical_benchmarks"
        ))
    print(f"Generated: {t1_path}")

    # -------------------------------------------------------------
    # Table 2: 30-Seed Classical MLP vs Quantum Neural Network
    # -------------------------------------------------------------
    c_r = classical["random"]
    qg = exact[("global", "random")]
    ql = exact[("local", "random")]
    qng = exact[("global", "narrow_gaussian")]
    df2 = pd.DataFrame([
        {
            "Model": "Classical MLP (Random)",
            "Space": r"Euclidean $\mathbb{R}^{16}$",
            "Ep1 Grad": f"{c_r['mean_ep1_grad']:.4f} $\\pm$ {c_r['std_ep1_grad']:.4f}",
            "Conv. Rate": f"{c_r['convergence_rate_pct']:.1f}\\%",
            "Conv. Epoch": f"{c_r['mean_conv_epoch']:.1f} $\\pm$ {c_r['std_conv_epoch']:.1f}",
            "Final Loss": f"{c_r['mean_final_loss']:.4f}",
            "Landscape": r"Smooth Bowl ($\sim 1/d$)",
        },
        {
            "Model": "QNN Global (Random)",
            "Space": r"Hilbert $\mathbb{C}^{16}$",
            "Ep1 Grad": f"{qg['ep1_grad_mean']:.4f} $\\pm$ {qg['ep1_grad_std']:.4f}",
            "Conv. Rate": f"{qg['conv_rate']:.1f}\\%",
            "Conv. Epoch": f"{qg['conv_ep_mean']:.1f} $\\pm$ {qg['conv_ep_std']:.1f}",
            "Final Loss": f"{max(0.0, qg['final_loss_mean']):.4f}",
            "Landscape": r"Barren Desert ($2^{-2n}$)",
        },
        {
            "Model": "QNN Local (Random)",
            "Space": r"Hilbert $\mathbb{C}^{16}$",
            "Ep1 Grad": f"{ql['ep1_grad_mean']:.4f} $\\pm$ {ql['ep1_grad_std']:.4f}",
            "Conv. Rate": f"{ql['conv_rate']:.1f}\\%",
            "Conv. Epoch": f"{ql['conv_ep_mean']:.1f} $\\pm$ {ql['conv_ep_std']:.1f}",
            "Final Loss": f"{ql['final_loss_mean']:.4f}",
            "Landscape": "Local Minima Traps (30\\%)",
        },
        {
            "Model": "QNN Global (Narrow Gauss)",
            "Space": r"Hilbert $\mathbb{C}^{16}$",
            "Ep1 Grad": f"{qng['ep1_grad_mean']:.4f} $\\pm$ {qng['ep1_grad_std']:.4f}",
            "Conv. Rate": f"{qng['conv_rate']:.1f}\\%",
            "Conv. Epoch": f"{qng['conv_ep_mean']:.1f} $\\pm$ {qng['conv_ep_std']:.1f}",
            "Final Loss": f"{max(0.0, qng['final_loss_mean']):.4f}",
            "Landscape": "Identity-Guided Escape",
        },
    ])
    t2_path = os.path.join(output_dir, "table2_classical_vs_quantum.tex")
    with open(t2_path, "w", encoding="utf-8") as f:
        f.write(df2.to_latex(
            index=False, escape=False, column_format="llccccp{2.8cm}",
            caption="30-seed head-to-head comparison between Classical MLP baseline and QNN on Task 1.",
            label="tab:classical_vs_quantum"
        ))
    print(f"Generated: {t2_path}")

    # -------------------------------------------------------------
    # Table 3: Finite Shot Noise Benchmarks (shots=1000, 30 seeds)
    # -------------------------------------------------------------
    sigma_g = 1.0 / np.sqrt(2000.0)
    rows3 = []
    for ct, ct_lbl in [("global", "Global ($C_G$)"), ("local", "Local ($C_L$)")]:
        for st, st_lbl in [("random", "Random"), ("near_identity", "Near-Identity"), ("narrow_gaussian", "Narrow Gaussian")]:
            s = shots[(ct, st)]
            snr = s["ep1_grad_mean"] / sigma_g
            rows3.append({
                "Cost": ct_lbl,
                "Init": st_lbl,
                "Init Loss ($N=1000$)": f"{s['init_loss_mean']:.4f}",
                "Param-Shift Grad": f"{s['ep1_grad_mean']:.4f}",
                "Floor $\\sigma_{\\hat{g}}$": f"{sigma_g:.4f}",
                "SNR": f"{snr:.2f}",
                "Conv. Rate": f"{s['conv_rate']:.1f}\\%",
                "Final Loss": f"{s['final_loss_mean']:.4f}",
            })
    df3 = pd.DataFrame(rows3)
    t3_path = os.path.join(output_dir, "table3_shots_hardware_accuracy.tex")
    with open(t3_path, "w", encoding="utf-8") as f:
        f.write(df3.to_latex(
            index=False, escape=False, column_format="llcccccc",
            caption="30-seed hardware-accurate evaluation with $N_{shots}=1000$ and Parameter-Shift Rule.",
            label="tab:shots_snr_benchmarks"
        ))
    print(f"Generated: {t3_path}")

    # -------------------------------------------------------------
    # Table 4: DLA Dimension & Exponential Scaling Alpha (n=4..16)
    # -------------------------------------------------------------
    af = scaling["noiseless"]["alpha_fits"]
    dla = scaling["dla"]
    rows4 = []
    for fam, flbl in [("hea", "Hardware-Efficient"), ("random_pauli", "Random Pauli"), ("tfim", "TFIM (Problem-Inspired)"), ("symmetry", "$S_n$-Equivariant")]:
        for ct, clbl in [("global", "Global ($C_G$)"), ("local", "Local ($C_L$)")]:
            fit_d = af[f"{fam}__{ct}__deep_4n"]
            fit_s = af[f"{fam}__{ct}__shallow_L2"]
            rows4.append({
                "Circuit Family": flbl,
                "Cost": clbl,
                "Exact $\\dim(\\mathfrak{g})$ ($n=4,8$)": f"{dla[fam]['dim_by_n']['4']}, {dla[fam]['dim_by_n']['8']}",
                "Shallow $\\alpha$ ($L=2$)": f"{fit_s['alpha']:.3f}",
                "Deep $\\alpha$ ($L=4n$)": f"{fit_d['alpha']:.3f} [{fit_d['alpha_ci95_low']:.2f}, {fit_d['alpha_ci95_high']:.2f}]",
                "$R^2$ (Deep)": f"{fit_d['r_squared']:.4f}",
            })
    df4 = pd.DataFrame(rows4)
    t4_path = os.path.join(output_dir, "table4_dla_scaling.tex")
    with open(t4_path, "w", encoding="utf-8") as f:
        f.write(df4.to_latex(
            index=False, escape=False, column_format="llcccc",
            caption="Dynamical Lie Algebra dimension and empirical scaling exponent $\\alpha$ ($\\mathrm{Var} \\propto 2^{-\\alpha n}$, $n=4..16$) with 95\\% bootstrap CIs.",
            label="tab:dla_scaling"
        ))
    print(f"Generated: {t4_path}")

    # -------------------------------------------------------------
    # Table 5: Noise-Induced Barren Plateaus & Critical Depth
    # -------------------------------------------------------------
    cd_list = scaling["noisy"]["critical_depths"]
    rows5 = []
    for item in cd_list:
        if item["n_qubits"] in (6, 8, 10) and item["cost_type"] == "local":
            rows5.append({
                "Noise Model": item["label"],
                "Qubits ($n$)": item["n_qubits"],
                "Decay Rate $\\beta$": f"{item['beta']:.4f}",
                "Critical Depth $L_{\\mathrm{crit}}$ ($N=1000$)": str(item["critical_depth_L"]) if item["critical_depth_L"] is not None else "$>32$",
            })
    df5 = pd.DataFrame(rows5)
    t5_path = os.path.join(output_dir, "table5_noisy_critical_depth.tex")
    with open(t5_path, "w", encoding="utf-8") as f:
        f.write(df5.to_latex(
            index=False, escape=False, column_format="lccc",
            caption="Noise-induced depth decay rate $\\beta$ ($\\mathrm{Var} \\propto e^{-\\beta L}$) and critical depth $L_{\\mathrm{crit}}$ against the 1000-shot floor (Local Cost).",
            label="tab:noisy_critical_depth"
        ))
    print(f"Generated: {t5_path}")

    master_tex = r"""\documentclass{article}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{geometry}
\geometry{margin=0.8in}
\begin{document}
\title{Academic Tables: Empirical Study of Barren Plateaus in QNNs}
\author{Akbar Sharipov}
\maketitle
\input{table1_task1_benchmarks.tex}
\input{table2_classical_vs_quantum.tex}
\input{table3_shots_hardware_accuracy.tex}
\input{table4_dla_scaling.tex}
\input{table5_noisy_critical_depth.tex}
\end{document}
"""
    with open(os.path.join(output_dir, "all_tables.tex"), "w", encoding="utf-8") as f:
        f.write(master_tex)
    print(f"Generated: {os.path.join(output_dir, 'all_tables.tex')}")


if __name__ == "__main__":
    generate_academic_tables()
