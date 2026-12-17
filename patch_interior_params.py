#!/usr/bin/env python3
"""
Re-evaluates `tfim` and `random_pauli` in `task1_scaling_noise_results.json`
using a non-trivial interior parameter index (avoiding the layer-0 diagonal-on-|0^n>
phase gate artifact), then recomputes alpha fits, Spearman DLA correlation, and OLS.
"""

import os
import json
import math
import time

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"

import jax
import jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from scipy import stats

from task1_scaling_and_noise import (
    build_sv_cost_fn,
    get_param_count,
    fit_exponential_qubit_scaling,
)


def sample_interior_grad_variance(cost_fn, n_params: int, param_idx: int, n_samples: int, seed: int, batch_size: int):
    grad_fn = jax.grad(cost_fn)

    @jax.jit
    def batched_grad(ws):
        return jax.vmap(grad_fn)(ws)

    rng = np.random.RandomState(seed)
    ws_np = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, n_params)).astype(np.float32)

    grads_list = []
    for start in range(0, n_samples, batch_size):
        chunk = jnp.array(ws_np[start:start + batch_size])
        g_chunk = batched_grad(chunk)
        g_chunk.block_until_ready()
        grads_list.append(np.asarray(g_chunk))
    all_grads = np.concatenate(grads_list, axis=0)

    g_int = all_grads[:, param_idx].astype(np.float64)
    rand_idx = int(rng.randint(n_params // 3, max(n_params // 3 + 1, n_params)))
    g_rand = all_grads[:, rand_idx].astype(np.float64)

    var_int = float(np.var(g_int, ddof=1))
    var_rand = float(np.var(g_rand, ddof=1))
    mean_abs_grad = float(np.mean(np.abs(g_int)))
    mean_grad_norm = float(np.mean(np.linalg.norm(all_grads.astype(np.float64), axis=1)))

    boot_vars = []
    boot_rng = np.random.RandomState(seed + 99)
    for _ in range(1000):
        idx = boot_rng.randint(0, n_samples, size=n_samples)
        boot_vars.append(np.var(g_int[idx], ddof=1))
    ci_low, ci_high = np.percentile(boot_vars, [2.5, 97.5])

    return {
        "var_fixed": var_int,
        "var_rand": var_rand,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "mean_abs_grad": mean_abs_grad,
        "mean_grad_norm": mean_grad_norm,
        "param_idx": param_idx,
        "raw_g_fixed": g_int.tolist(),
    }


def get_interior_param_idx(family: str, n_qubits: int, n_layers: int) -> int:
    mid_l = n_layers // 2
    if family == "tfim":
        # Pick the first RX gate in the middle layer (always active)
        per_layer = 2 * n_qubits - 1
        return mid_l * per_layer + (n_qubits - 1)
    elif family == "random_pauli":
        per_layer = 2 * n_qubits
        return mid_l * per_layer
    return 0


def main():
    with open("task1_scaling_noise_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    eval_cache = {}
    t0_all = time.time()

    def get_eval(family, cost_type, n, L):
        key = (family, cost_type, n, L)
        if key in eval_cache:
            return eval_cache[key]
        bs = 50 if n <= 10 else (25 if n == 12 else (20 if n == 14 else 16))
        n_samp_eff = 400 if n <= 12 else (200 if n == 14 else (200 if L <= 2 else 100))
        cost_fn = build_sv_cost_fn(family, n, L, cost_type)
        n_p = get_param_count(family, n, L)
        p_idx = get_interior_param_idx(family, n, L)
        t0 = time.time()
        res = sample_interior_grad_variance(cost_fn, n_p, p_idx, n_samp_eff, seed=1000 + n * 10 + L, batch_size=bs)
        res["time_s"] = round(time.time() - t0, 2)
        eval_cache[key] = res
        jax.clear_caches()
        return res

    # Update qubit_scaling for tfim & random_pauli
    for rec in data["noiseless"]["qubit_scaling"]:
        if rec["family"] in ("tfim", "random_pauli"):
            res = get_eval(rec["family"], rec["cost_type"], rec["n_qubits"], rec["n_layers"])
            rec["var_fixed"] = res["var_fixed"]
            rec["var_rand"] = res["var_rand"]
            rec["ci_95_low"] = res["ci_95_low"]
            rec["ci_95_high"] = res["ci_95_high"]
            rec["mean_abs_grad"] = res["mean_abs_grad"]
            rec["mean_grad_norm"] = res["mean_grad_norm"]
            rec["time_s"] = res["time_s"]
            print(f"  [Patch Qubit | {rec['family']:12s} | {rec['cost_type']:6s} | {rec['regime']:10s}] n={rec['n_qubits']:2d}, L={rec['n_layers']:2d} -> Var={res['var_fixed']:.3e} [{res['time_s']:.1f}s]")

    # Update depth_sweep for tfim & random_pauli
    for rec in data["noiseless"]["depth_sweep"]:
        if rec["family"] in ("tfim", "random_pauli"):
            res = get_eval(rec["family"], rec["cost_type"], rec["n_qubits"], rec["n_layers"])
            rec["var_fixed"] = res["var_fixed"]
            rec["ci_95_low"] = res["ci_95_low"]
            rec["ci_95_high"] = res["ci_95_high"]
            rec["mean_abs_grad"] = res["mean_abs_grad"]
            rec["mean_grad_norm"] = res["mean_grad_norm"]

    # Recompute alpha_fits for tfim & random_pauli
    for family in ("tfim", "random_pauli"):
        for cost_type in ("global", "local"):
            for regime in ("shallow_L2", "deep_L16", "deep_4n"):
                subset = [r for r in data["noiseless"]["qubit_scaling"] if r["family"] == family and r["cost_type"] == cost_type and r["regime"] == regime]
                subset.sort(key=lambda r: r["n_qubits"])
                ns = [r["n_qubits"] for r in subset]
                vars_n = [r["var_fixed"] for r in subset]
                raw_by_n = {r["n_qubits"]: eval_cache[(family, cost_type, r["n_qubits"], r["n_layers"])]["raw_g_fixed"] for r in subset}
                fit = fit_exponential_qubit_scaling(ns, vars_n, raw_by_n)
                data["noiseless"]["alpha_fits"][f"{family}__{cost_type}__{regime}"] = fit
                print(f"  => Fit {family}__{cost_type}__{regime}: alpha = {fit['alpha']:.4f} [{fit['alpha_ci95_low']:.4f}, {fit['alpha_ci95_high']:.4f}], R^2={fit['r_squared']:.4f}")

    # Recompute Spearman DLA correlation & Multi-Factor OLS
    dla_res = data["dla"]
    spearman_results = {}
    for regime in ["shallow_L2", "deep_L16", "deep_4n"]:
        for cost_type in ["global", "local"]:
            dims = []
            vars_v = []
            for rec in data["noiseless"]["qubit_scaling"]:
                if rec["regime"] == regime and rec["cost_type"] == cost_type:
                    fam = rec["family"]
                    n = str(rec["n_qubits"])
                    d_g = dla_res[fam]["dim_by_n"][n]
                    dims.append(math.log10(max(d_g, 1)))
                    vars_v.append(math.log10(max(rec["var_fixed"], 1e-30)))
            rho, pval = stats.spearmanr(dims, vars_v)
            spearman_results[f"{cost_type}__{regime}"] = {"spearman_rho": float(rho), "p_value": float(pval), "n_points": len(dims)}
            print(f"  Spearman [{cost_type:6s} | {regime:10s}]: rho={rho:.4f}, p={pval:.3e}")

    data["statistics"]["spearman_dla_correlation"] = spearman_results

    rows_X = []
    rows_y = []
    for rec in data["noiseless"]["depth_sweep"]:
        is_local = 1.0 if rec["cost_type"] == "local" else 0.0
        is_struct = 1.0 if rec["family"] in ("tfim", "symmetry") else 0.0
        n_q = float(rec["n_qubits"])
        L = float(rec["n_layers"])
        rows_X.append([1.0, n_q, L, is_local, is_struct, 0.0, n_q * is_local, n_q * is_struct])
        rows_y.append(math.log10(max(rec["var_fixed"], 1e-30)))
    for rec in data["noisy"]["records"]:
        is_local = 1.0 if rec["cost_type"] == "local" else 0.0
        n_q = float(rec["n_qubits"])
        L = float(rec["n_layers"])
        noise_s = float(rec["strength"]) if rec["noise_type"] != "hardware" else 0.008
        rows_X.append([1.0, n_q, L, is_local, 0.0, noise_s * 100.0, n_q * is_local, 0.0])
        rows_y.append(math.log10(max(rec["var_fixed"], 1e-30)))

    X = np.array(rows_X, dtype=float)
    y = np.array(rows_y, dtype=float)
    beta_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta_hat
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_ols = float(1.0 - ss_res / ss_tot)
    feature_names = ["intercept", "n_qubits", "n_layers", "is_local", "is_structured_dla", "noise_pct", "n_x_local", "n_x_struct"]
    ols_coeffs = {k: float(v) for k, v in zip(feature_names, beta_hat)}
    data["statistics"]["ols_regression"] = {"r_squared": r2_ols, "coefficients": ols_coeffs, "n_obs": len(y)}
    print(f"  Multi-Factor OLS R^2 = {r2_ols:.4f} | Coeffs: { {k: round(v, 4) for k, v in ols_coeffs.items()} }")

    with open("task1_scaling_noise_results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Patched task1_scaling_noise_results.json cleanly in {(time.time()-t0_all)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
