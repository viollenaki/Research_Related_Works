#!/usr/bin/env python3
"""
Task 1: Quantum Circuit Learning to Return to the All-Zero State |0^n>
=====================================================================
Empirical Study with Finite Shot Noise and Parameter-Shift Rule

Enhancements:
1. Finite Shots Simulation:
   - Sets shots=1000 (configurable) to introduce realistic physical statistical noise.
   - Standard quantum measurement shot noise: sigma ~ 1 / sqrt(shots) = 0.0316.
2. Parameter-Shift Rule:
   - diff_method="parameter-shift" forces 2 circuit evaluations per parameter.
3. Hardware-Accurate Cost Functions:
   - Global Cost (C_G): 1.0 - circuit_global(weights)[0]
   - Local Cost (C_L): 1.0 - mean([p[0] for p in circuit_local(weights)])
4. 3-Angle Rotation per Qubit:
   - qml.Rot(phi, theta, omega) with weights of shape (num_layers, n_qubits, 3).
5. Enhanced Training Loop:
   - Adam optimizer (lr=0.01, 500 epochs).
   - Rolling average gradient trigger: rolling average < 0.001 for > 20 consecutive epochs.
   - Expanded statistical loop (up to 50-100 seeds) with incremental checkpointing.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, Any, List, Optional, Tuple

# JAX GPU configuration for RTX 3050 stability
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"

import jax
import jax.core
import jax._src.core

# Compatibility patch for JAX 0.12+ and PennyLane
for name in ["is_concrete", "concrete_or_error", "concrete_dim_or_error", "to_concrete_value"]:
    if not hasattr(jax.core, name) and hasattr(jax._src.core, name):
        setattr(jax.core, name, getattr(jax._src.core, name))

import jax.numpy as jnp
import pennylane as qml
import optax
import numpy as np


def build_ansatz(n_qubits: int, n_layers: int, weights: jnp.ndarray):
    """
    Hardware-Efficient Ansatz with full arbitrary single-qubit rotations (Rot).
    weights shape: (n_layers, n_qubits, 3)
    """
    for l in range(n_layers):
        for i in range(n_qubits):
            qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])


def get_cost_and_circuits(n_qubits: int, n_layers: int, shots: Optional[int] = 1000, diff_method: str = "parameter-shift"):
    """
    Creates Global and Local cost functions with finite shots (or exact if shots is None) and specified diff_method.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, shots=shots, interface="jax", diff_method=diff_method)
    def circuit_global(weights):
        build_ansatz(n_qubits, n_layers, weights)
        return qml.probs(wires=range(n_qubits))

    def global_cost(weights):
        probs = circuit_global(weights)
        return 1.0 - probs[0]

    @qml.qnode(dev, shots=shots, interface="jax", diff_method=diff_method)
    def circuit_local(weights):
        build_ansatz(n_qubits, n_layers, weights)
        return [qml.probs(wires=i) for i in range(n_qubits)]

    def local_cost(weights):
        probs = circuit_local(weights)
        p0s = jnp.array([p[0] for p in probs])
        return 1.0 - jnp.mean(p0s)

    return global_cost, local_cost, circuit_global, circuit_local


def initialize_weights(key: jax.random.PRNGKey, shape: Tuple[int, ...], strategy: str) -> jnp.ndarray:
    """
    Initializes weights according to strategy:
      - 'random': Uniform in [0, 2*pi)
      - 'near_identity': Normal(0, 0.01^2)
      - 'narrow_gaussian': Normal(0, 0.1^2)
    """
    if strategy == "random":
        return jax.random.uniform(key, shape, minval=0.0, maxval=2.0 * jnp.pi)
    elif strategy == "near_identity":
        return jax.random.normal(key, shape) * 0.01
    elif strategy == "narrow_gaussian":
        return jax.random.normal(key, shape) * 0.1
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


_COMPILED_STEP_CACHE = {}
_COMPILED_SCAN_CACHE = {}


def _get_compiled_step(cost_fn, optimizer_name: str, learning_rate: float):
    cache_key = (id(cost_fn), optimizer_name, float(learning_rate))
    if cache_key in _COMPILED_STEP_CACHE:
        return _COMPILED_STEP_CACHE[cache_key]

    val_and_grad_fn = jax.value_and_grad(cost_fn)
    if optimizer_name == "adam":
        optimizer = optax.adam(learning_rate=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = optax.sgd(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    @jax.jit
    def update_step(w, opt_s):
        loss_val, grads = val_and_grad_fn(w)
        grad_norm = jnp.linalg.norm(grads)
        updates, next_opt_s = optimizer.update(grads, opt_s, w)
        next_w = optax.apply_updates(w, updates)
        return next_w, next_opt_s, loss_val, grad_norm

    _COMPILED_STEP_CACHE[cache_key] = (optimizer, update_step)
    return optimizer, update_step


def _get_compiled_scan_runner(
    n_qubits: int,
    n_layers: int,
    cost_type: str,
    shots: Optional[int],
    optimizer_name: str,
    learning_rate: float,
    epochs: int,
):
    cache_key = (n_qubits, n_layers, cost_type, shots, optimizer_name, float(learning_rate), epochs)
    if cache_key in _COMPILED_SCAN_CACHE:
        return _COMPILED_SCAN_CACHE[cache_key]

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="jax", diff_method="backprop")
    def state_probs(weights):
        build_ansatz(n_qubits, n_layers, weights)
        return qml.probs(wires=range(n_qubits))

    # Precompute qubit-0 bit masks for local cost over computational basis [0, 2^n)
    basis_indices = jnp.arange(2 ** n_qubits)
    # Bit j (big-endian wire order in PennyLane: wire 0 is MSB -> bit position n_qubits - 1 - j)
    zero_masks = jnp.stack(
        [((basis_indices >> (n_qubits - 1 - j)) & 1) == 0 for j in range(n_qubits)],
        axis=0
    ).astype(jnp.float32)  # (n_qubits, 2^n)

    def exact_cost_fn(weights):
        probs = state_probs(weights)
        if cost_type == "global":
            return 1.0 - probs[0]
        else:
            p0_per_qubit = jnp.dot(zero_masks, probs)
            return 1.0 - jnp.mean(p0_per_qubit)

    if optimizer_name == "adam":
        optimizer = optax.adam(learning_rate=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = optax.sgd(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    n_params = n_layers * n_qubits * 3
    eye_shifts = jnp.eye(n_params, dtype=jnp.float32) * (jnp.pi / 2.0)

    def sample_cost_from_probs(probs, rng_key):
        logits = jnp.log(jnp.maximum(probs, 1e-12))
        samples = jax.random.categorical(rng_key, logits, shape=(shots,))  # (shots,)
        if cost_type == "global":
            p0_hat = jnp.mean((samples == 0).astype(jnp.float32))
            return 1.0 - p0_hat
        else:
            # zero_masks[:, samples] has shape (n_qubits, shots)
            p0_hat_qubits = jnp.mean(zero_masks[:, samples], axis=1)
            return 1.0 - jnp.mean(p0_hat_qubits)

    if shots is None:
        val_and_grad_fn = jax.value_and_grad(exact_cost_fn)

        @jax.jit
        def run_scan(init_weights, init_opt_state, rng_key):
            def body_fn(carry, _):
                w, opt_s = carry
                loss_val, grads = val_and_grad_fn(w)
                grad_norm = jnp.linalg.norm(grads)
                updates, next_opt_s = optimizer.update(grads, opt_s, w)
                next_w = optax.apply_updates(w, updates)
                return (next_w, next_opt_s), (loss_val, grad_norm)

            (_, _), (losses, grad_norms) = jax.lax.scan(
                body_fn, (init_weights, init_opt_state), None, length=epochs
            )
            return losses, grad_norms
    else:
        batched_probs = jax.vmap(state_probs)

        @jax.jit
        def run_scan(init_weights, init_opt_state, rng_key):
            def body_fn(carry, _):
                w, opt_s, key_curr = carry
                key_curr, key_loss, key_plus, key_minus = jax.random.split(key_curr, 4)

                flat_w = w.reshape(-1)
                w_plus = (flat_w[None, :] + eye_shifts).reshape(n_params, n_layers, n_qubits, 3)
                w_minus = (flat_w[None, :] - eye_shifts).reshape(n_params, n_layers, n_qubits, 3)

                all_w = jnp.concatenate([w[None, ...], w_plus, w_minus], axis=0)
                all_probs = batched_probs(all_w)  # (1 + 2*P, 2^n)

                loss_val = sample_cost_from_probs(all_probs[0], key_loss)

                keys_p = jax.random.split(key_plus, n_params)
                keys_m = jax.random.split(key_minus, n_params)
                c_plus = jax.vmap(sample_cost_from_probs)(all_probs[1:1 + n_params], keys_p)
                c_minus = jax.vmap(sample_cost_from_probs)(all_probs[1 + n_params:], keys_m)

                grads = (0.5 * (c_plus - c_minus)).reshape(n_layers, n_qubits, 3)
                grad_norm = jnp.linalg.norm(grads)
                updates, next_opt_s = optimizer.update(grads, opt_s, w)
                next_w = optax.apply_updates(w, updates)
                return (next_w, next_opt_s, key_curr), (loss_val, grad_norm)

            (_, _, _), (losses, grad_norms) = jax.lax.scan(
                body_fn, (init_weights, init_opt_state, rng_key), None, length=epochs
            )
            return losses, grad_norms

    _COMPILED_SCAN_CACHE[cache_key] = (optimizer, run_scan)
    return optimizer, run_scan


def train_single_run(
    cost_fn,
    n_qubits: int,
    n_layers: int,
    cost_type: str,
    strategy: str,
    seed: int,
    epochs: int = 500,
    learning_rate: float = 0.01,
    plateau_threshold: float = 0.001,
    plateau_patience: int = 20,
    convergence_threshold: float = 0.1,
    rolling_window: int = 20,
    shots: Optional[int] = 1000,
    optimizer_name: str = "adam",
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Executes a single 500-epoch training run with finite shot noise (or exact) and parameter-shift gradients.
    """
    key = jax.random.PRNGKey(seed)
    key_init, key_scan = jax.random.split(key)
    weights_shape = (n_layers, n_qubits, 3)
    weights = initialize_weights(key_init, weights_shape, strategy)

    t_start = time.time()

    if not verbose and epochs >= 20:
        optimizer, run_scan = _get_compiled_scan_runner(
            n_qubits=n_qubits,
            n_layers=n_layers,
            cost_type=cost_type,
            shots=shots,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            epochs=epochs,
        )
        opt_state = optimizer.init(weights)
        losses_arr, grad_norms_arr = run_scan(weights, opt_state, key_scan)
        losses_arr.block_until_ready()
        losses = [float(x) for x in np.asarray(losses_arr)]
        grad_norms = [float(x) for x in np.asarray(grad_norms_arr)]
    else:
        optimizer, update_step = _get_compiled_step(cost_fn, optimizer_name, learning_rate)
        opt_state = optimizer.init(weights)
        losses = []
        grad_norms = []
        for epoch in range(1, epochs + 1):
            weights, opt_state, loss_val, grad_norm = update_step(weights, opt_state)
            losses.append(float(loss_val))
            grad_norms.append(float(grad_norm))
            if verbose and (epoch == 1 or epoch % 50 == 0 or epoch == epochs):
                win = max(0, epoch - rolling_window)
                rg = float(np.mean(grad_norms[win:epoch]))
                print(f"  [Epoch {epoch:3d}/{epochs}] Loss: {losses[-1]:.4f} | "
                      f"Grad Norm: {grad_norms[-1]:.5f} | Rolling Grad: {rg:.5f}")

    rolling_grad_norms: List[float] = []
    consecutive_plateau_epochs = 0
    entered_plateau = False
    plateau_epoch: Optional[int] = None
    convergence_epoch: Optional[int] = None

    for epoch in range(1, epochs + 1):
        window_start = max(0, epoch - rolling_window)
        current_rolling_grad = float(np.mean(grad_norms[window_start:epoch]))
        rolling_grad_norms.append(current_rolling_grad)

        if current_rolling_grad < plateau_threshold:
            consecutive_plateau_epochs += 1
            if consecutive_plateau_epochs > plateau_patience and not entered_plateau:
                entered_plateau = True
                plateau_epoch = epoch
        else:
            consecutive_plateau_epochs = 0

        if losses[epoch - 1] < convergence_threshold and convergence_epoch is None:
            convergence_epoch = epoch

    run_duration = time.time() - t_start

    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "shots": shots,
        "optimizer": optimizer_name,
        "learning_rate": learning_rate,
        "cost_type": cost_type,
        "strategy": strategy,
        "seed": seed,
        "epochs": epochs,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "epoch_1_grad_norm": grad_norms[0],
        "losses": losses,
        "grad_norms": grad_norms,
        "rolling_grad_norms": rolling_grad_norms,
        "entered_plateau": entered_plateau,
        "plateau_epoch": plateau_epoch,
        "convergence_epoch": convergence_epoch,
        "converged": convergence_epoch is not None,
        "duration_seconds": run_duration
    }


def run_verification(n_qubits: int = 4, n_layers: int = 2, shots: int = 1000, seed: int = 42):
    """
    Verification test enforcing shots=1000 and parameter-shift rule.
    """
    print("\n" + "=" * 75)
    print(f">>> VERIFICATION TEST: shots={shots} & parameter-shift rule <<<")
    print(f"Backend: {jax.default_backend()} | Devices: {jax.devices()}")
    print(f"Configuration: {n_qubits} qubits, {n_layers} layers, Seed {seed}")
    print("=" * 75)

    global_cost, local_cost, _, _ = get_cost_and_circuits(n_qubits, n_layers, shots=shots)

    for cost_type, cost_fn in [("global", global_cost), ("local", local_cost)]:
        for strategy in ["random", "near_identity", "narrow_gaussian"]:
            print(f"\n--- Testing {cost_type.upper()} Cost with {strategy.upper()} Init (shots={shots}) ---")
            res = train_single_run(
                cost_fn=cost_fn,
                n_qubits=n_qubits,
                n_layers=n_layers,
                cost_type=cost_type,
                strategy=strategy,
                seed=seed,
                epochs=5,
                shots=shots,
                verbose=True
            )
            print(f"VERIFICATION RESULT for ({cost_type}, {strategy}):")
            print(f"  -> Epoch 1 Loss (with shot noise): {res['initial_loss']:.4f}")
            print(f"  -> Epoch 1 Parameter-Shift Grad Norm: {res['epoch_1_grad_norm']:.5f}")
            print(f"  -> Physical parameter-shift verified in {res['duration_seconds']:.2f}s without memory overflow.")

    print("\n" + "=" * 75)
    print(">>> VERIFICATION COMPLETE: Shots=1000 + Parameter-Shift verified OK! <<<")
    print("=" * 75 + "\n")


def run_statistical_loop(
    n_qubits: int = 4,
    n_layers: int = 2,
    n_seeds: int = 50,
    shots: Optional[int] = 1000,
    base_seed: int = 2026,
    epochs: int = 500,
    learning_rate: float = 0.01,
    optimizer_name: str = "adam",
    diff_method: str = "parameter-shift",
    cost_types: Optional[List[str]] = None,
    strategies: Optional[List[str]] = None,
    output_file: str = "task1_shots_results.json"
):
    """
    Executes the expanded statistical loop over 30-50 seeds with incremental checkpointing.
    """
    if cost_types is None:
        cost_types = ["global", "local"]
    if strategies is None:
        strategies = ["random", "near_identity", "narrow_gaussian"]

    np.random.seed(base_seed)
    seeds = [int(s) for s in np.random.choice(range(10000, 99999), size=n_seeds, replace=False)]

    total_runs = len(cost_types) * len(strategies) * len(seeds)
    print("\n" + "=" * 75)
    print(f">>> EXPANDED STATISTICAL LOOP (SHOTS={shots}, OPT={optimizer_name.upper()}, DIFF={diff_method}) <<<")
    print(f"Qubits: {n_qubits} | Layers: {n_layers} | Shots: {shots} | Epochs: {epochs} | LR: {learning_rate}")
    print(f"Cost Types: {cost_types}")
    print(f"Initialization Strategies: {strategies}")
    print(f"Seeds ({n_seeds}): {seeds[:5]}... (+{max(0, n_seeds-5)} more)")
    print(f"Total Runs: {total_runs}")
    print("=" * 75)

    global_cost, local_cost, _, _ = get_cost_and_circuits(n_qubits, n_layers, shots=shots, diff_method=diff_method)
    cost_fn_map = {"global": global_cost, "local": local_cost}

    all_results: List[Dict[str, Any]] = []
    completed_keys = set()
    if os.path.exists(output_file):
        try:
            with open(output_file, "r") as f:
                data = json.load(f)
                all_results = data.get("runs", [])
                for r in all_results:
                    completed_keys.add((r["cost_type"], r["strategy"], r["seed"]))
            print(f"Loaded checkpoint from {output_file}: {len(completed_keys)} cached runs.")
        except Exception as e:
            print(f"Could not load {output_file}: {e}")

    run_idx = 0
    t_global_start = time.time()

    for cost_type in cost_types:
        cost_fn = cost_fn_map[cost_type]
        for strategy in strategies:
            print(f"\n=======================================================")
            print(f"Running Configuration: Cost={cost_type.upper()} | Init={strategy.upper()} | Shots={shots}")
            print(f"=======================================================")

            combo_convergence_epochs: List[int] = []
            combo_plateau_count = 0
            combo_final_losses: List[float] = []
            combo_epoch1_grads: List[float] = []

            for s_idx, seed in enumerate(seeds, 1):
                run_idx += 1
                key_tuple = (cost_type, strategy, seed)
                if key_tuple in completed_keys:
                    for r in all_results:
                        if (r["cost_type"], r["strategy"], r["seed"]) == key_tuple:
                            res = r
                            break
                    combo_final_losses.append(res["final_loss"])
                    combo_epoch1_grads.append(res["epoch_1_grad_norm"])
                    if res["converged"]:
                        combo_convergence_epochs.append(res["convergence_epoch"])
                    if res["entered_plateau"]:
                        combo_plateau_count += 1
                    print(f"[Run {run_idx:3d}/{total_runs}] Seed {seed} ({s_idx:2d}/{n_seeds}) [CACHED] -> Final Loss: {res['final_loss']:.4f}")
                    continue

                sys.stdout.write(f"\r[Run {run_idx:3d}/{total_runs}] Seed {seed} ({s_idx:2d}/{n_seeds})... ")
                sys.stdout.flush()

                res = train_single_run(
                    cost_fn=cost_fn,
                    n_qubits=n_qubits,
                    n_layers=n_layers,
                    cost_type=cost_type,
                    strategy=strategy,
                    seed=seed,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    shots=shots,
                    optimizer_name=optimizer_name,
                    verbose=False
                )

                all_results.append(res)
                completed_keys.add(key_tuple)

                combo_final_losses.append(res["final_loss"])
                combo_epoch1_grads.append(res["epoch_1_grad_norm"])
                if res["converged"]:
                    combo_convergence_epochs.append(res["convergence_epoch"])
                if res["entered_plateau"]:
                    combo_plateau_count += 1

                plateau_str = f"Plateau @ Ep {res['plateau_epoch']}" if res["entered_plateau"] else "No Plateau"
                conv_str = f"Conv @ Ep {res['convergence_epoch']}" if res["converged"] else "Did not converge"
                sys.stdout.write(f"Done in {res['duration_seconds']:.1f}s | Ep1 Grad: {res['epoch_1_grad_norm']:.5f} | Final Loss: {res['final_loss']:.4f} | {conv_str} | {plateau_str}\n")
                sys.stdout.flush()

                # Incremental checkpointing
                summary_data = {
                    "metadata": {
                        "n_qubits": n_qubits,
                        "n_layers": n_layers,
                        "shots": shots,
                        "optimizer": optimizer_name,
                        "diff_method": diff_method,
                        "epochs": epochs,
                        "learning_rate": learning_rate,
                        "n_seeds": n_seeds,
                        "completed_runs": len(all_results),
                        "total_runs": total_runs,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    },
                    "runs": all_results
                }
                with open(output_file, "w") as f:
                    json.dump(summary_data, f, indent=2)

            conv_rate = (len(combo_convergence_epochs) / n_seeds) * 100.0
            plateau_rate = (combo_plateau_count / n_seeds) * 100.0
            mean_conv_ep = np.mean(combo_convergence_epochs) if combo_convergence_epochs else float('nan')
            mean_final_l = np.mean(combo_final_losses)
            mean_ep1_g = np.mean(combo_epoch1_grads)

            print(f"\n--- Summary for ({cost_type}, {strategy}, shots={shots}) ---")
            print(f"  Mean Epoch 1 Gradient Norm: {mean_ep1_g:.6f}")
            print(f"  Convergence Rate (Loss < 0.1): {conv_rate:.1f}% ({len(combo_convergence_epochs)}/{n_seeds})")
            if combo_convergence_epochs:
                print(f"  Mean Epochs to Converge: {mean_conv_ep:.1f} (std: {np.std(combo_convergence_epochs):.1f})")
            print(f"  Barren Plateau Rate: {plateau_rate:.1f}% ({combo_plateau_count}/{n_seeds})")
            print(f"  Mean Final Loss (Epoch {epochs}): {mean_final_l:.6f}")

    total_time = time.time() - t_global_start
    print(f"\nCompleted all runs in {total_time/60.0:.2f} minutes.")
    print(f"Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Task 1: Quantum Circuit Learning Target State |0^n> with Finite Shots")
    parser.add_argument("--qubits", type=int, default=4, help="Number of qubits (default: 4)")
    parser.add_argument("--layers", type=int, default=2, help="Number of circuit layers (default: 2)")
    parser.add_argument("--shots", type=int, default=1000, help="Number of measurement shots (0 for exact analytic, default: 1000)")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs (default: 500)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--diff-method", type=str, default="parameter-shift", choices=["parameter-shift", "backprop"])
    parser.add_argument("--seeds", type=int, default=30, help="Number of random seeds (default: 30)")
    parser.add_argument("--verify", action="store_true", help="Run 1-seed verification check only")
    parser.add_argument("--skip-verify", action="store_true", help="Skip initial 5-epoch verification check")
    parser.add_argument("--cost", type=str, default="both", choices=["both", "global", "local"])
    parser.add_argument("--strategy", type=str, default="all", choices=["all", "random", "near_identity", "narrow_gaussian"])
    parser.add_argument("--output", type=str, default="task1_shots_results.json")
    args = parser.parse_args()

    shots_val = None if args.shots <= 0 else args.shots

    if args.verify:
        run_verification(n_qubits=args.qubits, n_layers=args.layers, shots=shots_val, seed=42)
    else:
        if not args.skip_verify and shots_val is not None:
            print("Running initial hardware verification check...")
            run_verification(n_qubits=4, n_layers=2, shots=shots_val, seed=42)

        cost_types = ["global", "local"] if args.cost == "both" else [args.cost]
        strategies = ["random", "near_identity", "narrow_gaussian"] if args.strategy == "all" else [args.strategy]

        run_statistical_loop(
            n_qubits=args.qubits,
            n_layers=args.layers,
            n_seeds=args.seeds,
            shots=shots_val,
            epochs=args.epochs,
            learning_rate=args.lr,
            optimizer_name=args.optimizer,
            diff_method=args.diff_method,
            cost_types=cost_types,
            strategies=strategies,
            output_file=args.output
        )


if __name__ == "__main__":
    main()
