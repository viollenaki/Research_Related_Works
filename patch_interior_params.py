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
