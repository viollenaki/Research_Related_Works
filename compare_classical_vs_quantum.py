#!/usr/bin/env python3
"""
Classical Neural Network Baseline vs. Quantum Neural Network
Stage 1 Comparison: Learning the All-Zero State
============================================================
This script implements:
1. A Classical Neural Network (MLP / Linear-Nonlinear Autoencoder) with comparable parameter count (~16 parameters).
   Input: [0, 0, 0, 0], Target: [0, 0, 0, 0] (or recovering zero from perturbed input).
   Cost: Mean Squared Error (MSE) loss: || f(x; W) - 0 ||^2.
2. Trains using Adam (lr=0.01, 500 epochs) across Random, Near-Zero, and Narrow Gaussian inits.
3. Compares gradient magnitudes, loss curves, and convergence epochs against the Quantum Neural Network.
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"

import jax
import jax.numpy as jnp
import optax
import numpy as np
import json
import matplotlib.pyplot as plt

def init_classical_params(key, in_dim=4, hidden_dim=2, out_dim=4, strategy="random"):
    """
    Classical 2-layer network: W1 (4x2), b1 (2), W2 (2x4), b2 (4) -> total 8 + 2 + 8 + 4 = 22 params
    Or simple 4x4 matrix (16 params) directly matching QNN's 16 parameters.
    """
    k1, k2 = jax.random.split(key)
    if strategy == "random":
        W1 = jax.random.uniform(k1, (in_dim, hidden_dim), minval=-1.0, maxval=1.0)
        W2 = jax.random.uniform(k2, (hidden_dim, out_dim), minval=-1.0, maxval=1.0)
    elif strategy == "near_identity":
        W1 = jax.random.normal(k1, (in_dim, hidden_dim)) * 0.01
        W2 = jax.random.normal(k2, (hidden_dim, out_dim)) * 0.01
    elif strategy == "narrow_gaussian":
        W1 = jax.random.normal(k1, (in_dim, hidden_dim)) * 0.1
        W2 = jax.random.normal(k2, (hidden_dim, out_dim)) * 0.1
    return {"W1": W1, "W2": W2}

def classical_forward(params, x):
    # Linear projection through bottleneck and tanh activation
    h = jnp.tanh(jnp.dot(x, params["W1"]))
    out = jnp.dot(h, params["W2"])
    return out

def classical_loss_fn(params, x, target):
    pred = classical_forward(params, x)
    # MSE loss normalized to [0, 1] range comparable to quantum loss
    return jnp.mean((pred - target) ** 2)

_CLASSICAL_SCAN_CACHE = {}


def _get_classical_scan(epochs: int, lr: float):
    key = (epochs, float(lr))
    if key in _CLASSICAL_SCAN_CACHE:
        return _CLASSICAL_SCAN_CACHE[key]

    x = jnp.ones((4,))
    target = jnp.zeros((4,))
    optimizer = optax.adam(learning_rate=lr)

    @jax.jit
    def run_scan(init_params):
        opt_state = optimizer.init(init_params)

        def body_fn(carry, _):
            p, opt_s = carry
            loss_val, grads = jax.value_and_grad(classical_loss_fn)(p, x, target)
            flat_grads = jnp.concatenate([g.flatten() for g in jax.tree_util.tree_leaves(grads)])
            grad_norm = jnp.linalg.norm(flat_grads)
            updates, next_opt_s = optimizer.update(grads, opt_s, p)
            next_p = optax.apply_updates(p, updates)
            return (next_p, next_opt_s), (loss_val, grad_norm)

        (_, _), (losses, grad_norms) = jax.lax.scan(body_fn, (init_params, opt_state), None, length=epochs)
        return losses, grad_norms

    _CLASSICAL_SCAN_CACHE[key] = run_scan
    return run_scan


def train_classical_run(seed=42, strategy="random", epochs=500, lr=0.01):
    key = jax.random.PRNGKey(seed)
    params = init_classical_params(key, strategy=strategy)

    run_scan = _get_classical_scan(epochs, lr)
    losses_arr, grad_norms_arr = run_scan(params)
    losses_arr.block_until_ready()

    losses = [float(v) for v in np.asarray(losses_arr)]
    grad_norms = [float(v) for v in np.asarray(grad_norms_arr)]
    convergence_epoch = None
    for ep, l_f in enumerate(losses, 1):
        if l_f < 0.1:
            convergence_epoch = ep
            break
            
    return {
        "strategy": strategy,
        "seed": seed,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "epoch_1_grad_norm": grad_norms[0],
        "convergence_epoch": convergence_epoch,
        "losses": losses,
        "grad_norms": grad_norms
    }

if __name__ == "__main__":
    print("Testing Classical Neural Network baseline across 3 strategies (30 seeds)...")
    np.random.seed(2026)
    seeds = [int(s) for s in np.random.choice(range(10000, 99999), size=30, replace=False)]

    results = {}
    # Keep seed=42 single-run keys for backward compatibility with existing plot scripts
    for strat in ["random", "near_identity", "narrow_gaussian"]:
        res = train_classical_run(seed=42, strategy=strat)
        results[strat] = res
        print(f"Classical Seed=42 ({strat}): Initial Loss: {res['initial_loss']:.4f} | Initial Grad: {res['epoch_1_grad_norm']:.4f} | Conv Epoch: {res['convergence_epoch']} | Final Loss: {res['final_loss']:.6f}")

    # Multi-seed (30 seeds) statistical runs
    multi_runs = []
    summary = {}
    for strat in ["random", "near_identity", "narrow_gaussian"]:
        strat_runs = []
        for s in seeds:
            r = train_classical_run(seed=s, strategy=strat)
            strat_runs.append(r)
            multi_runs.append(r)
        conv_eps = [r["convergence_epoch"] for r in strat_runs if r["convergence_epoch"] is not None]
        summary[strat] = {
            "n_seeds": len(seeds),
            "mean_initial_loss": float(np.mean([r["initial_loss"] for r in strat_runs])),
            "mean_ep1_grad": float(np.mean([r["epoch_1_grad_norm"] for r in strat_runs])),
            "std_ep1_grad": float(np.std([r["epoch_1_grad_norm"] for r in strat_runs])),
            "mean_final_loss": float(np.mean([r["final_loss"] for r in strat_runs])),
            "convergence_rate_pct": float(100.0 * len(conv_eps) / len(seeds)),
            "mean_conv_epoch": float(np.mean(conv_eps)) if conv_eps else None,
            "std_conv_epoch": float(np.std(conv_eps)) if conv_eps else None,
        }
        print(f"Classical 30-seed ({strat}): Conv Rate={summary[strat]['convergence_rate_pct']:.1f}% | Mean Conv Ep={summary[strat]['mean_conv_epoch']} | Mean Ep1 Grad={summary[strat]['mean_ep1_grad']:.4f}")

    results["multi_seed_summary"] = summary
    results["multi_seed_runs"] = multi_runs

    with open("classical_baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved classical_baseline_results.json")
