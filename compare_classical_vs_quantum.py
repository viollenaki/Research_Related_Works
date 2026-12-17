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
    
    # Input is all-zeros vector or standard basis, target is zero vector
    x = jnp.ones((4,)) # unit test input vector
    target = jnp.zeros((4,))
    
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)
    
    @jax.jit
    def step(p, opt_s):
        loss_val, grads = jax.value_and_grad(classical_loss_fn)(p, x, target)
        flat_grads = jnp.concatenate([g.flatten() for g in jax.tree_util.tree_leaves(grads)])
        grad_norm = jnp.linalg.norm(flat_grads)
        updates, next_opt_s = optimizer.update(grads, opt_s, p)
        next_p = optax.apply_updates(p, updates)
        return next_p, next_opt_s, loss_val, grad_norm

    losses = []
    grad_norms = []
    convergence_epoch = None
    
    for ep in range(1, epochs + 1):
        params, opt_state, loss_val, grad_norm = step(params, opt_state)
        l_f = float(loss_val)
        g_f = float(grad_norm)
        losses.append(l_f)
        grad_norms.append(g_f)
        if l_f < 0.1 and convergence_epoch is None:
            convergence_epoch = ep
            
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
    print("Testing Classical Neural Network baseline across 3 strategies...")
    results = {}
    for strat in ["random", "near_identity", "narrow_gaussian"]:
        res = train_classical_run(seed=42, strategy=strat)
        results[strat] = res
        print(f"Classical ({strat}): Initial Loss: {res['initial_loss']:.4f} | Initial Grad: {res['epoch_1_grad_norm']:.4f} | Conv Epoch: {res['convergence_epoch']} | Final Loss: {res['final_loss']:.6f}")
        
    with open("classical_baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved classical_baseline_results.json")
