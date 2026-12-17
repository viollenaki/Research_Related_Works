#!/usr/bin/env python3
"""
Generate Vintage Archival Physics Journal Figures (JETP / 1970s Phys. Rev. Style)
===================================================================================
Uses REAL empirical data from:
  - task1_exact_30seeds.json (30 seeds, 500 epochs)
  - task1_shots_30seeds.json (30 seeds, shots=1000)
  - classical_baseline_results.json (30 seeds)
  - task1_scaling_noise_results.json (n=4..16, L=1..32, 4 families, DLA, noise)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from vintage_plot_style import (
    PAPER_COLOR, INK_BLACK, INK_DARK_BLUE, INK_DARK_RED,
    apply_paper_texture_and_vignette, setup_vintage_axes,
    draftsman_line, format_vintage_legend
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "mathtext.fontset": "cm",
    "axes.edgecolor": INK_BLACK,
    "axes.labelcolor": INK_BLACK,
    "xtick.color": INK_BLACK,
    "ytick.color": INK_BLACK,
    "text.color": INK_BLACK,
    "figure.facecolor": "#ffffff",
    "figure.dpi": 300
})


def _group_runs(runs):
    grouped = {}
    for r in runs:
        grouped.setdefault((r["cost_type"], r["strategy"]), []).append(r)
    return grouped


def generate_all_vintage_figures(output_dir="vintage_figures"):
    os.makedirs(output_dir, exist_ok=True)

    with open("task1_exact_30seeds.json", "r", encoding="utf-8") as f:
        q_exact_data = json.load(f)
    q_exact = _group_runs(q_exact_data["runs"])

    with open("classical_baseline_results.json", "r", encoding="utf-8") as f:
        c_data = json.load(f)
    c_rand_runs = [r for r in c_data["multi_seed_runs"] if r["strategy"] == "random"]

    with open("task1_scaling_noise_results.json", "r", encoding="utf-8") as f:
        s_data = json.load(f)

    # -------------------------------------------------------------
    # Figure 1: Real Empirical Barren Plateau Scaling (n = 4..16)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    fig.patch.set_facecolor("#ffffff")

    q_records = s_data["noiseless"]["qubit_scaling"]

    def get_curve(fam, cost, reg):
        sub = sorted([r for r in q_records if r["family"] == fam and r["cost_type"] == cost and r["regime"] == reg], key=lambda x: x["n_qubits"])
        ns = np.array([r["n_qubits"] for r in sub], dtype=float)
        vs = np.array([r["var_fixed"] for r in sub], dtype=float)
        lo = np.maximum(vs - np.array([r["ci_95_low"] for r in sub], dtype=float), 0.0)
        hi = np.maximum(np.array([r["ci_95_high"] for r in sub], dtype=float) - vs, 0.0)
        return ns, vs, np.vstack([lo, hi])

    curves = [
        ("hea", "global", "deep_L16", "o", "-", r"HEA Global ($L=16$, $\alpha=2.00$)"),
        ("random_pauli", "global", "deep_4n", "^", ":", r"Rand-Pauli Global ($L=4n$, $\alpha=2.00$)"),
        ("hea", "local", "shallow_L2", "s", "--", r"HEA Local ($L=2$, $\alpha=0.40$)"),
        ("tfim", "local", "deep_4n", "D", "-.", r"TFIM Local ($L=4n$, $\alpha=0.41$)"),
        ("symmetry", "local", "deep_4n", "v", "-", r"$S_n$-Symm. Local ($L=4n$, $\alpha=0.02$)"),
    ]

    for fam, ct, reg, marker, ls, label in curves:
        ns, vs, yerr = get_curve(fam, ct, reg)
        ax.plot(ns, vs, color=INK_BLACK, linestyle=ls, linewidth=1.1, alpha=0.85)
        ax.errorbar(ns, vs, yerr=yerr, fmt=marker, mfc=PAPER_COLOR, mec=INK_BLACK,
                    mew=1.2, ecolor=INK_BLACK, elinewidth=0.9, capsize=3.0, markersize=5.2, label=label)

    ax.set_yscale("log")
    ax.set_xlim(3.3, 16.7)
    ax.set_ylim(3e-11, 0.25)
    ax.set_xticks([4, 6, 8, 10, 12, 14, 16])
    ax.set_xlabel(r"Number of Qubits ($n$)")
    ax.set_ylabel(r"Gradient Variance $\mathrm{Var}[\partial_\theta C]$")
    ax.set_title(r"Fig. 1. Empirical gradient variance scaling across 4--16 qubits (400 samples/pt).",
                 fontsize=8.5, pad=9, fontstyle="italic")

    setup_vintage_axes(ax)
    apply_paper_texture_and_vignette(fig, ax)
    format_vintage_legend(ax, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_barren_plateau_vintage.pdf"), bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig1_barren_plateau_vintage.png"), dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print("Saved fig1_barren_plateau_vintage (.pdf, .png)")

    # -------------------------------------------------------------
    # Figure 2: 30-Seed Loss Trajectories (Mean +- 1 Std + Trapped Seed)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
    fig.patch.set_facecolor("#ffffff")
    epochs = np.arange(1, 501)

    for ax, cost_type, title in [(ax1, "global", r"(a) Global Cost ($C_G$, 30 seeds)"),
                                 (ax2, "local", r"(b) Local Cost ($C_L$, 30 seeds)")]:
        for strat, ls, label in [("random", "-", r"Random $\mathcal{U}[0,2\pi)$"),
                                 ("near_identity", ":", r"Near-Identity ($\sigma=0.01$)"),
                                 ("narrow_gaussian", "--", r"Narrow Gauss ($\sigma=0.1$)")]:
            arr = np.array([r["losses"] for r in q_exact[(cost_type, strat)]])
            mean_l = np.mean(arr, axis=0)
            std_l = np.std(arr, axis=0)
            ax.plot(epochs, mean_l, color=INK_BLACK, linestyle=ls, linewidth=1.4, label=label)
            ax.fill_between(epochs, np.maximum(-0.02, mean_l - std_l), np.minimum(1.05, mean_l + std_l),
                            color="#888888", alpha=0.18)

        if cost_type == "local":
            trapped_runs = [r for r in q_exact[("local", "random")] if not r["converged"]]
            if trapped_runs:
                ax.plot(epochs, trapped_runs[0]["losses"], color=INK_BLACK, linestyle="-.", linewidth=1.1,
                        label=r"Trapped seed ($C_L=0.25$)")

        ax.axhline(0.1, color="#555555", linestyle=":", linewidth=0.9, label=r"Threshold ($0.1$)")
        ax.set_xlim(0, 500)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel(r"Epoch ($t$)", fontsize=9.5)
        ax.set_title(title, fontsize=9.5, pad=6)
        setup_vintage_axes(ax)
        apply_paper_texture_and_vignette(fig, ax)
        format_vintage_legend(ax, loc="upper right")

    ax1.set_ylabel(r"Cost Value $C(\theta)$", fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.25, wspace=0.10)
    fig.text(0.5, 0.05,
             "Fig. 2. 30-seed mean optimization trajectories (shaded: +/- 1 SD) on 4-qubit HEA.",
             ha="center", va="bottom", fontsize=9, fontstyle="italic", color=INK_BLACK)

    plt.savefig(os.path.join(output_dir, "fig2_loss_trajectories_vintage.pdf"), bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig2_loss_trajectories_vintage.png"), dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close()
    print("Saved fig2_loss_trajectories_vintage (.pdf, .png)")

    # -------------------------------------------------------------
    # Figure 3: Hatched Bar Chart of 30-Seed Convergence Epochs
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    fig.patch.set_facecolor("#ffffff")

    def mean_conv(ct, st):
        eps = [r["convergence_epoch"] for r in q_exact[(ct, st)] if r["converged"]]
        return np.mean(eps) if eps else 500.0, np.std(eps) if eps else 0.0, len(eps)

    c_ep_mean = np.mean([r["convergence_epoch"] for r in c_rand_runs])
    c_ep_std = np.std([r["convergence_epoch"] for r in c_rand_runs])

    stats_list = [
        ("Classical\nMLP", c_ep_mean, c_ep_std, "..."),
        ("QNN Global\nRandom", *mean_conv("global", "random")[:2], "///"),
        ("QNN Local\nRandom*", *mean_conv("local", "random")[:2], "xxx"),
        ("QNN Global\nNear-Id", *mean_conv("global", "near_identity")[:2], "\\\\\\"),
        ("QNN Global\nGauss", *mean_conv("global", "narrow_gaussian")[:2], "++"),
        ("QNN Local\nGauss", *mean_conv("local", "narrow_gaussian")[:2], "oo"),
    ]

    cats = [x[0] for x in stats_list]
    means = [x[1] for x in stats_list]
    stds = [x[2] for x in stats_list]
    hatches = [x[3] for x in stats_list]

    bars = ax.bar(cats, means, yerr=stds, capsize=3.5, width=0.58,
                  color=PAPER_COLOR, edgecolor=INK_BLACK, linewidth=1.2,
                  error_kw={"ecolor": INK_BLACK, "elinewidth": 1.0})
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)

    ax.set_ylabel(r"Mean Convergence Epoch ($C < 0.1$)")
    ax.set_ylim(0, 340)
    ax.set_title(r"Fig. 3. 30-seed convergence epochs (*Local Random: 9/30 seeds trapped at $C_L=0.25$).",
                 fontsize=8.3, pad=9, fontstyle="italic")
    ax.text(2, means[2] + stds[2] + 8, "70% conv.\n(30% trap)", ha="center", va="bottom", fontsize=7.5, fontstyle="italic")
    ax.text(0, means[0] + stds[0] + 8, f"{means[0]:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.text(1, means[1] + stds[1] + 8, f"{means[1]:.1f}", ha="center", va="bottom", fontsize=7.5)

    setup_vintage_axes(ax, x_minor=False)
    apply_paper_texture_and_vignette(fig, ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_hatched_bars_vintage.pdf"), bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig3_hatched_bars_vintage.png"), dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print("Saved fig3_hatched_bars_vintage (.pdf, .png)")

    # -------------------------------------------------------------
    # Figure 4: 30-Seed Classical MLP vs Quantum (Loss & Grad Norm)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.7))
    fig.patch.set_facecolor("#ffffff")

    c_losses = np.mean([r["losses"] for r in c_rand_runs], axis=0)
    c_grads = np.mean([r["grad_norms"] for r in c_rand_runs], axis=0)
    qg_losses = np.mean([r["losses"] for r in q_exact[("global", "random")]], axis=0)
    qg_grads = np.mean([r["grad_norms"] for r in q_exact[("global", "random")]], axis=0)
    ql_losses = np.mean([r["losses"] for r in q_exact[("local", "random")]], axis=0)
    ql_grads = np.mean([r["grad_norms"] for r in q_exact[("local", "random")]], axis=0)

    ax1.plot(epochs, c_losses, color=INK_BLACK, linestyle="-", linewidth=1.6, label="Classical MLP (30-seed mean)")
    ax1.plot(epochs, qg_losses, color=INK_BLACK, linestyle="--", linewidth=1.4, label="QNN Global ($C_G$)")
    ax1.plot(epochs, ql_losses, color=INK_BLACK, linestyle=":", linewidth=1.5, label="QNN Local ($C_L$, 30% trap)")
    ax1.axhline(0.1, color="#666666", linestyle="-.", linewidth=0.7)
    ax1.set_xlim(0, 500)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel(r"Epoch ($t$)", fontsize=9.5)
    ax1.set_ylabel(r"Loss Value $\mathcal{L}$", fontsize=9.5)
    ax1.set_title(r"(a) 30-Seed Mean Loss Evolution", fontsize=9.5, pad=6)
    setup_vintage_axes(ax1)
    apply_paper_texture_and_vignette(fig, ax1)
    format_vintage_legend(ax1, loc="upper right")

    ax2.semilogy(epochs, c_grads, color=INK_BLACK, linestyle="-", linewidth=1.6, label="Classical Grad")
    ax2.semilogy(epochs, qg_grads, color=INK_BLACK, linestyle="--", linewidth=1.4, label="QNN Global Grad")
    ax2.semilogy(epochs, ql_grads, color=INK_BLACK, linestyle=":", linewidth=1.5, label="QNN Local Grad")
    ax2.axhline(0.001, color="#333333", linestyle="-.", linewidth=0.9, label=r"Plateau Threshold ($10^{-3}$)")
    ax2.set_xlim(0, 500)
    ax2.set_ylim(1e-5, 2.0)
    ax2.set_xlabel(r"Epoch ($t$)", fontsize=9.5)
    ax2.set_ylabel(r"$\|\nabla \mathcal{L}\|_2$ (Log scale)", fontsize=9.5)
    ax2.set_title(r"(b) Gradient Magnitude", fontsize=9.5, pad=6)
    setup_vintage_axes(ax2)
    apply_paper_texture_and_vignette(fig, ax2)
    format_vintage_legend(ax2, loc="upper right")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.25, wspace=0.20)
    fig.text(0.5, 0.05,
             "Fig. 4. 30-seed comparison: Classical Euclidean MLP vs. Quantum Hilbert-space QNN.",
             ha="center", va="bottom", fontsize=9, fontstyle="italic", color=INK_BLACK)

    plt.savefig(os.path.join(output_dir, "fig4_classical_vs_quantum_vintage.pdf"), bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig4_classical_vs_quantum_vintage.png"), dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close()
    print("Saved fig4_classical_vs_quantum_vintage (.pdf, .png)")

    # -------------------------------------------------------------
    # Figure 5: Dynamical Lie Algebra Dimension vs Gradient Variance
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    fig.patch.set_facecolor("#ffffff")

    dla_info = s_data["dla"]
    fam_markers = {
        "hea": ("o", "HEA ($4^n-1$)"),
        "random_pauli": ("^", "Rand-Pauli ($4^n-1$)"),
        "tfim": ("D", "TFIM ($n(2n-1)$)"),
        "symmetry": ("v", r"$S_n$-Symmetry ($\mathcal{O}(n^3)$)"),
    }
    all_x, all_y = [], []
    for fam, (mk, lbl) in fam_markers.items():
        sub = [r for r in q_records if r["family"] == fam and r["cost_type"] == "local" and r["regime"] == "deep_4n"]
        xs = [dla_info[fam]["dim_by_n"][str(r["n_qubits"])] for r in sub]
        ys = [r["var_fixed"] for r in sub]
        all_x.extend(xs)
        all_y.extend(ys)
        ax.scatter(xs, ys, marker=mk, s=42, facecolors=PAPER_COLOR, edgecolors=INK_BLACK, linewidths=1.2, label=lbl, zorder=5)

    # Trend line on log-log
    lx = np.log10(np.array(all_x, dtype=float))
    ly = np.log10(np.array(all_y, dtype=float))
    sl, ic = np.polyfit(lx, ly, 1)
    x_line = np.logspace(1.3, 9.8, 100)
    y_line = 10.0 ** (sl * np.log10(x_line) + ic)
    ax.plot(x_line, y_line, color="#555555", linestyle="--", linewidth=1.0,
            label=r"Spearman $\rho = -0.79$ ($p = 5.2\times 10^{-7}$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 1e10)
    ax.set_ylim(3e-8, 0.2)
    ax.set_xlabel(r"Dynamical Lie Algebra Dimension $\dim(\mathfrak{g})$")
    ax.set_ylabel(r"Gradient Variance $\mathrm{Var}[\partial_\theta C_L]$")
    ax.set_title(r"Fig. 5. DLA dimension predicts trainability across 4 circuit families ($L=4n$).",
                 fontsize=8.5, pad=9, fontstyle="italic")

    setup_vintage_axes(ax)
    apply_paper_texture_and_vignette(fig, ax)
    format_vintage_legend(ax, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_dla_vs_variance_vintage.pdf"), bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig5_dla_vs_variance_vintage.png"), dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print("Saved fig5_dla_vs_variance_vintage (.pdf, .png)")

    # -------------------------------------------------------------
    # Figure 6: Noise-Induced Barren Plateaus & Critical Depth (n=8, Local)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    fig.patch.set_facecolor("#ffffff")

    n_recs = s_data["noisy"]["records"]
    shot_floor = s_data["noisy"]["shot_noise_floor"]
    noise_styles = [
        ("Depol 0.1%", "o", "-", "Depolarizing 0.1%"),
        ("Depol 0.5%", "s", "--", "Depolarizing 0.5%"),
        ("Depol 1.0%", "^", ":", "Depolarizing 1.0%"),
        ("AmpDamp 1.0%", "D", "-.", "Amplitude Damping 1.0%"),
        ("Superconducting Hardware", "v", "-", "Superconducting Hardware"),
    ]
    for lbl, mk, ls, leg_lbl in noise_styles:
        sub = sorted([r for r in n_recs if r["label"] == lbl and r["cost_type"] == "local" and r["n_qubits"] == 8],
                     key=lambda x: x["n_layers"])
        Ls = [r["n_layers"] for r in sub]
        gn = [r["mean_grad_norm"] for r in sub]
        ax.plot(Ls, gn, color=INK_BLACK, linestyle=ls, marker=mk, mfc=PAPER_COLOR, mec=INK_BLACK,
                mew=1.2, markersize=5.2, linewidth=1.2, label=leg_lbl)

    ax.axhline(shot_floor, color=INK_BLACK, linestyle="--", linewidth=1.3,
               label=r"$N_{\mathrm{shots}}=1000$ Floor ($\sigma_{\hat{g}}=0.0224$)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlim(0.9, 36)
    ax.set_ylim(3e-5, 0.5)
    ax.set_xlabel(r"Circuit Depth $L$ (Layers, $n=8$ Qubits)")
    ax.set_ylabel(r"Mean Gradient Norm $\|\nabla C_L\|_2$")
    ax.set_title(r"Fig. 6. Noise-induced exponential decay and critical depth vs. 1000-shot floor.",
                 fontsize=8.5, pad=9, fontstyle="italic")

    setup_vintage_axes(ax)
    apply_paper_texture_and_vignette(fig, ax)
    format_vintage_legend(ax, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig6_noisy_critical_depth_vintage.pdf"), bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(os.path.join(output_dir, "fig6_noisy_critical_depth_vintage.png"), dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print("Saved fig6_noisy_critical_depth_vintage (.pdf, .png)")

    # Synchronize to figures/
    os.makedirs("figures", exist_ok=True)
    for fname in os.listdir(output_dir):
        if fname.endswith((".pdf", ".png")):
            src = os.path.join(output_dir, fname)
            dst = os.path.join("figures", fname.replace("_vintage", ""))
            with open(src, "rb") as sf, open(dst, "wb") as df:
                df.write(sf.read())
    print("Synchronized all 6 figures to figures/")


if __name__ == "__main__":
    generate_all_vintage_figures()
