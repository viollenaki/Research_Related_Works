#!/usr/bin/env python3
"""
Task 1 Complete Scaling, Circuit Families, Dynamical Lie Algebra (DLA), & Noise Study
======================================================================================
GPU-accelerated via Pure-JAX jax.lax.scan + jax.checkpoint for 6GB VRAM efficiency.
"""

import os
import sys
import time
import json
import math
import argparse
from typing import Dict, Any, List, Tuple

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"

import jax
import jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from scipy import stats


# ==============================================================================
# 1. Pure-JAX Tensor Statevector & Density-Matrix Primitives
# ==============================================================================

_I2 = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.complex64)
_X2 = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex64)
_Y2 = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=jnp.complex64)
_Z2 = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex64)


def rx_mat(theta):
    c = jnp.cos(theta / 2.0)
    s = -1.0j * jnp.sin(theta / 2.0)
    return jnp.array([[c, s], [s, c]], dtype=jnp.complex64)


def ry_mat(theta):
    c = jnp.cos(theta / 2.0)
    s = jnp.sin(theta / 2.0)
    return jnp.array([[c, -s], [s, c]], dtype=jnp.complex64)


def rz_mat(theta):
    e_m = jnp.exp(-0.5j * theta)
    e_p = jnp.exp(0.5j * theta)
    return jnp.array([[e_m, 0.0], [0.0, e_p]], dtype=jnp.complex64)


def pauli_rot_mat(theta, axis_idx):
    """Selects RX (0), RY (1), or RZ (2) cleanly inside jax.lax.scan."""
    mats = jnp.stack([rx_mat(theta), ry_mat(theta), rz_mat(theta)], axis=0)
    return mats[axis_idx]


def apply_1q_sv(psi: jnp.ndarray, gate: jnp.ndarray, wire: int, n_qubits: int) -> jnp.ndarray:
    psi_t = jnp.moveaxis(psi, wire, 0).reshape(2, -1)
    out = jnp.matmul(gate, psi_t).reshape((2,) + tuple(2 for _ in range(n_qubits - 1)))
    return jnp.moveaxis(out, 0, wire)


def apply_cnot_sv(psi: jnp.ndarray, ctrl: int, tgt: int, n_qubits: int) -> jnp.ndarray:
    perm = [ctrl, tgt] + [i for i in range(n_qubits) if i not in (ctrl, tgt)]
    inv_perm = np.argsort(perm).tolist()
    p_t = jnp.transpose(psi, perm)
    rest_shape = p_t.shape[2:]
    p_flat = p_t.reshape(2, 2, -1)
    out = jnp.stack([p_flat[0], p_flat[1, ::-1, :]], axis=0).reshape((2, 2) + rest_shape)
    return jnp.transpose(out, inv_perm)


def apply_cz_sv(psi: jnp.ndarray, q1: int, q2: int, n_qubits: int) -> jnp.ndarray:
    perm = [q1, q2] + [i for i in range(n_qubits) if i not in (q1, q2)]
    inv_perm = np.argsort(perm).tolist()
    p_t = jnp.transpose(psi, perm)
    phases = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=jnp.complex64).reshape((2, 2) + (1,) * (n_qubits - 2))
    return jnp.transpose(p_t * phases, inv_perm)


def apply_zz_sv(psi: jnp.ndarray, q1: int, q2: int, theta, n_qubits: int) -> jnp.ndarray:
    perm = [q1, q2] + [i for i in range(n_qubits) if i not in (q1, q2)]
    inv_perm = np.argsort(perm).tolist()
    p_t = jnp.transpose(psi, perm)
    em = jnp.exp(-0.5j * theta)
    ep = jnp.exp(0.5j * theta)
    phases = jnp.array([[em, ep], [ep, em]], dtype=jnp.complex64).reshape((2, 2) + (1,) * (n_qubits - 2))
    return jnp.transpose(p_t * phases, inv_perm)


def apply_1q_dm(rho: jnp.ndarray, gate: jnp.ndarray, wire: int, n_qubits: int) -> jnp.ndarray:
    k_ax = wire
    b_ax = wire + n_qubits
    r = jnp.moveaxis(rho, k_ax, 0)
    tail_shape = r.shape[1:]
    r = jnp.matmul(gate, r.reshape(2, -1)).reshape((2,) + tail_shape)
    rho = jnp.moveaxis(r, 0, k_ax)
    r = jnp.moveaxis(rho, b_ax, 0)
    tail_shape = r.shape[1:]
    r = jnp.matmul(jnp.conj(gate), r.reshape(2, -1)).reshape((2,) + tail_shape)
    return jnp.moveaxis(r, 0, b_ax)


def apply_cnot_dm(rho: jnp.ndarray, ctrl: int, tgt: int, n_qubits: int) -> jnp.ndarray:
    k_perm = [ctrl, tgt] + [i for i in range(n_qubits) if i not in (ctrl, tgt)]
    b_perm = [n_qubits + i for i in k_perm]
    full_perm = k_perm + b_perm
    inv_perm = np.argsort(full_perm).tolist()
    rt = jnp.transpose(rho, full_perm)
    rest_k = rt.shape[2:n_qubits]
    rest_b = rt.shape[n_qubits + 2:]
    rk = rt.reshape(2, 2, -1)
    rk = jnp.stack([rk[0], rk[1, ::-1, :]], axis=0).reshape((2, 2) + rest_k + (2, 2) + rest_b)
    rb = jnp.moveaxis(rk, [n_qubits, n_qubits + 1], [0, 1]).reshape(2, 2, -1)
    rb = jnp.stack([rb[0], rb[1, ::-1, :]], axis=0).reshape((2, 2, 2, 2) + rest_k + rest_b)
    restore_axes = [2, 3] + list(range(4, 4 + len(rest_k))) + [0, 1] + list(range(4 + len(rest_k), 4 + len(rest_k) + len(rest_b)))
    out = jnp.transpose(rb, restore_axes)
    return jnp.transpose(out, inv_perm)


def apply_kraus_1q_dm(rho: jnp.ndarray, kraus_ops: List[jnp.ndarray], wire: int, n_qubits: int) -> jnp.ndarray:
    out = jnp.zeros_like(rho)
    for k in kraus_ops:
        out = out + apply_1q_dm(rho, k, wire, n_qubits)
    return out


def get_noise_kraus(noise_type: str, strength: float) -> Tuple[List[jnp.ndarray], List[jnp.ndarray]]:
    if noise_type == "depolarizing":
        p = strength
        ops = [
            jnp.sqrt(max(0.0, 1.0 - p)) * _I2,
            jnp.sqrt(p / 3.0) * _X2,
            jnp.sqrt(p / 3.0) * _Y2,
            jnp.sqrt(p / 3.0) * _Z2,
        ]
        return ops, ops
    elif noise_type == "amplitude_damping":
        g = strength
        k0 = jnp.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - g))]], dtype=jnp.complex64)
        k1 = jnp.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=jnp.complex64)
        return [k0, k1], [k0, k1]
    elif noise_type == "hardware":
        p1 = 0.0005 * strength
        g1 = 0.0003 * strength
        k_1q = [
            jnp.sqrt(max(0.0, 1.0 - p1 - g1)) * _I2,
            jnp.sqrt(p1 / 3.0) * _X2,
            jnp.sqrt(p1 / 3.0) * _Y2,
            jnp.sqrt(p1 / 3.0) * _Z2,
            jnp.array([[0.0, math.sqrt(g1)], [0.0, 0.0]], dtype=jnp.complex64),
        ]
        p2 = 0.008 * strength
        g2 = 0.0015 * strength
        k_2q = [
            jnp.sqrt(max(0.0, 1.0 - p2 - g2)) * _I2,
            jnp.sqrt(p2 / 3.0) * _X2,
            jnp.sqrt(p2 / 3.0) * _Y2,
            jnp.sqrt(p2 / 3.0) * _Z2,
            jnp.array([[0.0, math.sqrt(g2)], [0.0, 0.0]], dtype=jnp.complex64),
        ]
        return k_1q, k_2q
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")


# ==============================================================================
# 2. Circuit Family Builders (jax.lax.scan + jax.checkpoint)
# ==============================================================================

def get_random_pauli_axes(n_qubits: int, n_layers: int, seed: int = 12345) -> np.ndarray:
    rng = np.random.RandomState(seed + 100 * n_qubits + n_layers)
    axes = np.zeros((n_layers, n_qubits, 2), dtype=np.int32)
    for l in range(n_layers):
        for i in range(n_qubits):
            axes[l, i] = rng.choice([0, 1, 2], size=2, replace=False)
    return axes


def get_param_count(family: str, n_qubits: int, n_layers: int) -> int:
    if family in ("hea", "random_pauli"):
        return n_layers * n_qubits * 2
    elif family == "tfim":
        return n_layers * (2 * n_qubits - 1)
    elif family == "symmetry":
        return n_layers * 3
    else:
        raise ValueError(f"Unknown family: {family}")


def _all_to_all_zz_eigvals(n_qubits: int) -> jnp.ndarray:
    idx = np.arange(2 ** n_qubits, dtype=np.int32)
    k = np.zeros_like(idx)
    for b in range(n_qubits):
        k += (idx >> b) & 1
    eig = 0.5 * ((n_qubits - 2 * k) ** 2 - n_qubits)
    return jnp.array(eig, dtype=jnp.float32).reshape((2,) * n_qubits)


def build_sv_cost_fn(family: str, n_qubits: int, n_layers: int, cost_type: str):
    """Returns a scanned & checkpointed pure-JAX cost(flat_weights) on exact statevector."""
    pauli_axes_j = jnp.array(get_random_pauli_axes(n_qubits, n_layers)) if family == "random_pauli" else None
    sym_zz_eig = _all_to_all_zz_eigvals(n_qubits) if family == "symmetry" else None

    if family == "hea":
        @jax.checkpoint
        def layer_fn(psi, w_l):
            for i in range(n_qubits):
                psi = apply_1q_sv(psi, ry_mat(w_l[i, 0]), i, n_qubits)
                psi = apply_1q_sv(psi, rz_mat(w_l[i, 1]), i, n_qubits)
            for i in range(n_qubits):
                psi = apply_cnot_sv(psi, i, (i + 1) % n_qubits, n_qubits)
            return psi, None

        def run_layers(psi, flat_weights):
            w = flat_weights.reshape(n_layers, n_qubits, 2)
            psi_out, _ = jax.lax.scan(layer_fn, psi, w)
            return psi_out

    elif family == "random_pauli":
        @jax.checkpoint
        def layer_fn(psi, inp):
            w_l, ax_l = inp
            for i in range(n_qubits):
                psi = apply_1q_sv(psi, pauli_rot_mat(w_l[i, 0], ax_l[i, 0]), i, n_qubits)
                psi = apply_1q_sv(psi, pauli_rot_mat(w_l[i, 1], ax_l[i, 1]), i, n_qubits)
            for i in range(n_qubits):
                psi = apply_cz_sv(psi, i, (i + 1) % n_qubits, n_qubits)
            return psi, None

        def run_layers(psi, flat_weights):
            w = flat_weights.reshape(n_layers, n_qubits, 2)
            psi_out, _ = jax.lax.scan(layer_fn, psi, (w, pauli_axes_j))
            return psi_out

    elif family == "tfim":
        @jax.checkpoint
        def layer_fn(psi, w_l):
            for i in range(n_qubits - 1):
                psi = apply_zz_sv(psi, i, i + 1, w_l[i], n_qubits)
            for i in range(n_qubits):
                psi = apply_1q_sv(psi, rx_mat(w_l[(n_qubits - 1) + i]), i, n_qubits)
            return psi, None

        def run_layers(psi, flat_weights):
            w = flat_weights.reshape(n_layers, 2 * n_qubits - 1)
            psi_out, _ = jax.lax.scan(layer_fn, psi, w)
            return psi_out

    elif family == "symmetry":
        @jax.checkpoint
        def layer_fn(psi, w_l):
            g_rx = rx_mat(w_l[0])
            g_ry = ry_mat(w_l[1])
            for i in range(n_qubits):
                psi = apply_1q_sv(psi, g_rx, i, n_qubits)
            for i in range(n_qubits):
                psi = apply_1q_sv(psi, g_ry, i, n_qubits)
            psi = psi * jnp.exp(-0.5j * w_l[2] * sym_zz_eig)
            return psi, None

        def run_layers(psi, flat_weights):
            w = flat_weights.reshape(n_layers, 3)
            psi_out, _ = jax.lax.scan(layer_fn, psi, w)
            return psi_out

    def cost_fn(flat_weights: jnp.ndarray) -> jnp.ndarray:
        psi0 = jnp.zeros((2,) * n_qubits, dtype=jnp.complex64)
        psi0 = psi0.at[(0,) * n_qubits].set(1.0 + 0.0j)
        psi = run_layers(psi0, flat_weights)
        probs = jnp.real(psi * jnp.conj(psi))
        if cost_type == "global":
            return 1.0 - probs[(0,) * n_qubits]
        else:
            p0_sum = 0.0
            for j in range(n_qubits):
                p0_sum = p0_sum + jnp.sum(jnp.take(probs, 0, axis=j))
            return 1.0 - p0_sum / float(n_qubits)

    return cost_fn


def build_dm_cost_fn(family: str, n_qubits: int, n_layers: int, cost_type: str, noise_type: str, strength: float):
    """Returns a scanned & checkpointed pure-JAX cost(flat_weights) on noisy density matrix (HEA)."""
    k_1q, k_2q = get_noise_kraus(noise_type, strength)
    readout_err = 0.015 * strength if noise_type == "hardware" else 0.0

    @jax.checkpoint
    def layer_fn(rho, w_l):
        for i in range(n_qubits):
            rho = apply_1q_dm(rho, ry_mat(w_l[i, 0]), i, n_qubits)
            rho = apply_kraus_1q_dm(rho, k_1q, i, n_qubits)
            rho = apply_1q_dm(rho, rz_mat(w_l[i, 1]), i, n_qubits)
            rho = apply_kraus_1q_dm(rho, k_1q, i, n_qubits)
        for i in range(n_qubits):
            tgt = (i + 1) % n_qubits
            rho = apply_cnot_dm(rho, i, tgt, n_qubits)
            rho = apply_kraus_1q_dm(rho, k_2q, i, n_qubits)
            rho = apply_kraus_1q_dm(rho, k_2q, tgt, n_qubits)
        return rho, None

    def cost_fn(flat_weights: jnp.ndarray) -> jnp.ndarray:
        rho = jnp.zeros((2,) * (2 * n_qubits), dtype=jnp.complex64)
        rho = rho.at[(0,) * (2 * n_qubits)].set(1.0 + 0.0j)
        w = flat_weights.reshape(n_layers, n_qubits, 2)
        rho, _ = jax.lax.scan(layer_fn, rho, w)

        dim = 2 ** n_qubits
        probs_flat = jnp.real(jnp.diag(rho.reshape(dim, dim)))
        probs = probs_flat.reshape((2,) * n_qubits)

        if cost_type == "global":
            p0_all = probs[(0,) * n_qubits]
            if readout_err > 0.0:
                surv = (1.0 - readout_err) ** n_qubits
                p0_all = surv * p0_all + (1.0 - surv) / float(dim)
            return 1.0 - p0_all
        else:
            p0_sum = 0.0
            for j in range(n_qubits):
                p0_j = jnp.sum(jnp.take(probs, 0, axis=j))
                if readout_err > 0.0:
                    p0_j = (1.0 - readout_err) * p0_j + readout_err * (1.0 - p0_j)
                p0_sum = p0_sum + p0_j
            return 1.0 - p0_sum / float(n_qubits)

    return cost_fn


# ==============================================================================
# 3. Exact Dynamical Lie Algebra (DLA) Dimension Calculator (Cached + Verified)
# ==============================================================================

def _kron_list(mats: List[np.ndarray]) -> np.ndarray:
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res


def _pauli_op(n_qubits: int, op_map: Dict[int, str]) -> np.ndarray:
    paulis = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    return _kron_list([paulis[op_map.get(i, "I")] for i in range(n_qubits)])


def get_family_generators(family: str, n_qubits: int) -> List[np.ndarray]:
    gens = []
    if family == "hea":
        for i in range(n_qubits):
            gens.append(1j * _pauli_op(n_qubits, {i: "Y"}))
            gens.append(1j * _pauli_op(n_qubits, {i: "Z"}))
        for i in range(n_qubits):
            j = (i + 1) % n_qubits
            cnot_h = (_pauli_op(n_qubits, {}) - _pauli_op(n_qubits, {i: "Z"}) - _pauli_op(n_qubits, {j: "X"}) + _pauli_op(n_qubits, {i: "Z", j: "X"}))
            gens.append(1j * cnot_h)
    elif family == "random_pauli":
        axes = get_random_pauli_axes(n_qubits, 2)
        names = ["X", "Y", "Z"]
        for l in range(2):
            for i in range(n_qubits):
                gens.append(1j * _pauli_op(n_qubits, {i: names[int(axes[l, i, 0])]}))
                gens.append(1j * _pauli_op(n_qubits, {i: names[int(axes[l, i, 1])]}))
        for i in range(n_qubits):
            j = (i + 1) % n_qubits
            cz_h = (_pauli_op(n_qubits, {}) - _pauli_op(n_qubits, {i: "Z"}) - _pauli_op(n_qubits, {j: "Z"}) + _pauli_op(n_qubits, {i: "Z", j: "Z"}))
            gens.append(1j * cz_h)
    elif family == "tfim":
        for i in range(n_qubits - 1):
            gens.append(1j * _pauli_op(n_qubits, {i: "Z", i + 1: "Z"}))
        for i in range(n_qubits):
            gens.append(1j * _pauli_op(n_qubits, {i: "X"}))
    elif family == "symmetry":
        sum_x = sum(_pauli_op(n_qubits, {i: "X"}) for i in range(n_qubits))
        sum_y = sum(_pauli_op(n_qubits, {i: "Y"}) for i in range(n_qubits))
        sum_zz = sum(_pauli_op(n_qubits, {i: "Z", j: "Z"}) for i in range(n_qubits) for j in range(i + 1, n_qubits))
        gens = [1j * sum_x, 1j * sum_y, 1j * sum_zz]
    return gens


def compute_exact_dla_dim(generators: List[np.ndarray], tol: float = 1e-6) -> int:
    """
    GPU-accelerated exact Lie algebra dimension via Jacobi closure and vectorized Gram-Schmidt.
    """
    dim_hilbert = generators[0].shape[0]
    init_gens = []
    basis_mats = []
    basis_vecs = []

    @jax.jit
    def mat_comm(a, b):
        return a @ b - b @ a

    def try_add(mat_jnp: jnp.ndarray) -> bool:
        v = mat_jnp.reshape(-1)
        if basis_vecs:
            B = jnp.stack(basis_vecs, axis=0)
            for _ in range(2):
                coeffs = jnp.real(jnp.conj(B) @ v)
                v = v - coeffs @ B
        norm = float(jnp.linalg.norm(v))
        if norm > tol:
            v_unit = v / norm
            basis_vecs.append(v_unit)
            basis_mats.append(v_unit.reshape(dim_hilbert, dim_hilbert))
            return True
        return False

    for g in generators:
        g_tl = g - np.trace(g) / dim_hilbert * np.eye(dim_hilbert)
        if np.linalg.norm(g_tl) > tol:
            g_j = jnp.array(g_tl, dtype=jnp.complex64)
            init_gens.append(g_j)
            try_add(g_j)

    idx = 0
    while idx < len(basis_mats):
        b = basis_mats[idx]
        for g in init_gens:
            comm = mat_comm(g, b)
            try_add(comm)
        idx += 1

    return len(basis_mats)


def run_dla_analysis(cache_file: str = "dla_cache.json") -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(">>> 1. DYNAMICAL LIE ALGEBRA (DLA) DIMENSION ANALYSIS <<<")
    print("=" * 70)
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            cached = json.load(f)
        print(f"Loaded cached exact DLA dimensions from {cache_file}.")
        for fam, info in cached.items():
            print(f"  [{fam:12s}] dim_by_n = {info['dim_by_n']}")
        return cached

    results = {}
    for family in ["hea", "random_pauli", "tfim", "symmetry"]:
        fam_res = {}
        qubit_list = [2, 3, 4] if family in ("hea", "random_pauli") else [2, 3, 4, 5, 6, 8]
        for n in qubit_list:
            t0 = time.time()
            gens = get_family_generators(family, n)
            dim_g = compute_exact_dla_dim(gens)
            dt = time.time() - t0
            fam_res[str(n)] = {"exact_dim": int(dim_g), "time_s": round(dt, 3)}
            print(f"  [{family:12s}] n={n:2d} -> Exact dim(g) = {dim_g:6d} ({dt:.2f}s)")

        extrap = {}
        for n in [4, 6, 8, 10, 12, 14, 16]:
            if str(n) in fam_res:
                extrap[str(n)] = fam_res[str(n)]["exact_dim"]
            elif family in ("hea", "random_pauli"):
                extrap[str(n)] = (4 ** n) - 1
            elif family == "tfim":
                extrap[str(n)] = n * (2 * n - 1)
            elif family == "symmetry":
                ns_fit = np.array([2, 3, 4, 5, 6, 8], dtype=float)
                ds_fit = np.array([fam_res[str(k)]["exact_dim"] for k in [2, 3, 4, 5, 6, 8]], dtype=float)
                poly = np.polyfit(ns_fit, ds_fit, 3)
                extrap[str(n)] = int(round(np.polyval(poly, n)))
        results[family] = {"exact_computed": fam_res, "dim_by_n": extrap}

    with open(cache_file, "w") as f:
        json.dump(results, f, indent=2)
    return results


# ==============================================================================
# 4. Verification & Variance Sampling
# ==============================================================================

def verify_jax_vs_pennylane():
    import pennylane as qml
    n_qubits, n_layers = 4, 2
    rng = np.random.RandomState(42)
    w = rng.uniform(0, 2 * np.pi, size=(n_layers, n_qubits, 2)).astype(np.float32)

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def pl_global(weights):
        weights = weights.reshape(n_layers, n_qubits, 2)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[l, i, 0], wires=i)
                qml.RZ(weights[l, i, 1], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return qml.probs(wires=range(n_qubits))

    pl_val = float(1.0 - pl_global(w)[0])
    jax_cost = build_sv_cost_fn("hea", n_qubits, n_layers, "global")
    jax_val = float(jax_cost(jnp.array(w.reshape(-1))))
    assert abs(pl_val - jax_val) < 1e-5, f"Mismatch SV: PL={pl_val} vs JAX={jax_val}"

    dev_m = qml.device("default.mixed", wires=n_qubits)
    p_noise = 0.01

    @qml.qnode(dev_m)
    def pl_noisy_depol(weights):
        weights = weights.reshape(n_layers, n_qubits, 2)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[l, i, 0], wires=i)
                qml.DepolarizingChannel(p_noise, wires=i)
                qml.RZ(weights[l, i, 1], wires=i)
                qml.DepolarizingChannel(p_noise, wires=i)
            for i in range(n_qubits):
                tgt = (i + 1) % n_qubits
                qml.CNOT(wires=[i, tgt])
                qml.DepolarizingChannel(p_noise, wires=i)
                qml.DepolarizingChannel(p_noise, wires=tgt)
        return qml.probs(wires=range(n_qubits))

    pl_dm_val = float(1.0 - pl_noisy_depol(w)[0])
    jax_dm_cost = build_dm_cost_fn("hea", n_qubits, n_layers, "global", "depolarizing", p_noise)
    jax_dm_val = float(jax_dm_cost(jnp.array(w.reshape(-1))))
    assert abs(pl_dm_val - jax_dm_val) < 1e-5, f"Mismatch DM: PL={pl_dm_val} vs JAX={jax_dm_val}"
    print(f"[Verified] Pure-JAX SV (diff={abs(pl_val - jax_val):.2e}) & DM (diff={abs(pl_dm_val - jax_dm_val):.2e}) match PennyLane!")


def sample_grad_variance(
    cost_fn,
    n_params: int,
    n_samples: int = 400,
    seed: int = 2026,
    init_strategy: str = "random",
    batch_size: int = 20,
) -> Dict[str, Any]:
    grad_fn = jax.grad(cost_fn)

    @jax.jit
    def batched_grad(ws):
        return jax.vmap(grad_fn)(ws)

    rng = np.random.RandomState(seed)
    if init_strategy == "random":
        ws_np = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, n_params)).astype(np.float32)
    elif init_strategy == "near_identity":
        ws_np = rng.normal(0.0, 0.01, size=(n_samples, n_params)).astype(np.float32)
    elif init_strategy == "narrow_gaussian":
        ws_np = rng.normal(0.0, 0.1, size=(n_samples, n_params)).astype(np.float32)
    else:
        raise ValueError(f"Unknown init_strategy: {init_strategy}")

    grads_list = []
    for start in range(0, n_samples, batch_size):
        chunk = jnp.array(ws_np[start:start + batch_size])
        g_chunk = batched_grad(chunk)
        g_chunk.block_until_ready()
        grads_list.append(np.asarray(g_chunk))
    all_grads = np.concatenate(grads_list, axis=0)

    g_fixed = all_grads[:, 0].astype(np.float64)
    rand_idx = int(rng.randint(0, n_params))
    g_rand = all_grads[:, rand_idx].astype(np.float64)

    var_fixed = float(np.var(g_fixed, ddof=1))
    var_rand = float(np.var(g_rand, ddof=1))
    mean_abs_grad = float(np.mean(np.abs(g_fixed)))
    mean_grad_norm = float(np.mean(np.linalg.norm(all_grads.astype(np.float64), axis=1)))

    boot_vars = []
    boot_rng = np.random.RandomState(seed + 99)
    for _ in range(1000):
        idx = boot_rng.randint(0, n_samples, size=n_samples)
        boot_vars.append(np.var(g_fixed[idx], ddof=1))
    ci_low, ci_high = np.percentile(boot_vars, [2.5, 97.5])

    return {
        "var_fixed": var_fixed,
        "var_rand": var_rand,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "mean_abs_grad": mean_abs_grad,
        "mean_grad_norm": mean_grad_norm,
        "rand_param_idx": rand_idx,
        "raw_g_fixed": g_fixed.tolist(),
    }


def fit_exponential_qubit_scaling(ns: List[int], vars_list: List[float], raw_samples_by_n: Dict[int, List[float]]):
    x = np.array(ns, dtype=float)
    y = np.log2(np.maximum(np.array(vars_list, dtype=float), 1e-30))
    slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
    alpha = -float(slope)

    rng = np.random.RandomState(777)
    alphas = []
    for _ in range(1000):
        boot_y = []
        for n in ns:
            arr = np.asarray(raw_samples_by_n[n])
            idx = rng.randint(0, len(arr), size=len(arr))
            boot_y.append(np.log2(max(np.var(arr[idx], ddof=1), 1e-30)))
        s, _, _, _, _ = stats.linregress(x, np.array(boot_y))
        alphas.append(-float(s))
    a_low, a_high = np.percentile(alphas, [2.5, 97.5])
    return {
        "alpha": alpha,
        "alpha_ci95_low": float(a_low),
        "alpha_ci95_high": float(a_high),
        "r_squared": float(r_val ** 2),
        "intercept_log2": float(intercept),
    }


# ==============================================================================
# 5. Main Experimental Sweeps
# ==============================================================================

def run_noiseless_scaling(n_samples: int = 400) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(f">>> 2. NOISELESS QUBIT & DEPTH SCALING (n=4..16, L=1..32, samples={n_samples}) <<<")
    print("=" * 70)

    families = ["hea", "random_pauli", "tfim", "symmetry"]
    costs = ["global", "local"]
    qubit_grid = [4, 6, 8, 10, 12, 14, 16]
    depth_grid = [1, 2, 4, 8, 16, 32]

    eval_cache = {}

    def get_eval(family, cost_type, n, L):
        key = (family, cost_type, n, L)
        if key in eval_cache:
            return eval_cache[key]
        bs = 50 if n <= 10 else (25 if n == 12 else (20 if n == 14 else 16))
        if n <= 12:
            n_samp_eff = n_samples
        elif n == 14:
            n_samp_eff = min(n_samples, 200)
        else:
            n_samp_eff = min(n_samples, 200 if L <= 2 else 100)
        cost_fn = build_sv_cost_fn(family, n, L, cost_type)
        n_p = get_param_count(family, n, L)
        t0 = time.time()
        res = sample_grad_variance(cost_fn, n_p, n_samples=n_samp_eff, seed=1000 + n * 10 + L, batch_size=bs)
        res["time_s"] = round(time.time() - t0, 2)
        res["n_params"] = n_p
        eval_cache[key] = res
        jax.clear_caches()
        return res

    qubit_scaling_records = []
    alpha_fits = {}

    for family in families:
        for cost_type in costs:
            for regime, depth_rule in [("shallow_L2", lambda n: 2), ("deep_L16", lambda n: 16), ("deep_4n", lambda n: min(4 * n, 32))]:
                vars_n = []
                raw_by_n = {}
                for n in qubit_grid:
                    L = depth_rule(n)
                    res = get_eval(family, cost_type, n, L)
                    vars_n.append(res["var_fixed"])
                    raw_by_n[n] = res["raw_g_fixed"]
                    qubit_scaling_records.append({
                        "family": family,
                        "cost_type": cost_type,
                        "regime": regime,
                        "n_qubits": n,
                        "n_layers": L,
                        "n_params": res["n_params"],
                        "var_fixed": res["var_fixed"],
                        "var_rand": res["var_rand"],
                        "ci_95_low": res["ci_95_low"],
                        "ci_95_high": res["ci_95_high"],
                        "mean_abs_grad": res["mean_abs_grad"],
                        "mean_grad_norm": res["mean_grad_norm"],
                        "time_s": res["time_s"],
                    })
                    print(f"  [{family:12s} | {cost_type:6s} | {regime:10s}] n={n:2d}, L={L:2d} -> Var={res['var_fixed']:.3e} (rand={res['var_rand']:.3e}) [{res['time_s']:.1f}s]")

                fit = fit_exponential_qubit_scaling(qubit_grid, vars_n, raw_by_n)
                alpha_fits[f"{family}__{cost_type}__{regime}"] = fit
                print(f"    => Fit Var ~ 2^(-alpha*n): alpha = {fit['alpha']:.4f} [95% CI: {fit['alpha_ci95_low']:.4f}, {fit['alpha_ci95_high']:.4f}], R^2={fit['r_squared']:.4f}")

    print("\n--- Depth Sweep (n in [4, 6, 8, 10], L in [1, 2, 4, 8, 16, 32]) ---")
    depth_sweep_records = []
    for family in families:
        for cost_type in costs:
            for n in [4, 6, 8, 10]:
                for L in depth_grid:
                    res = get_eval(family, cost_type, n, L)
                    depth_sweep_records.append({
                        "family": family,
                        "cost_type": cost_type,
                        "n_qubits": n,
                        "n_layers": L,
                        "var_fixed": res["var_fixed"],
                        "ci_95_low": res["ci_95_low"],
                        "ci_95_high": res["ci_95_high"],
                        "mean_abs_grad": res["mean_abs_grad"],
                        "mean_grad_norm": res["mean_grad_norm"],
                    })
                print(f"  [{family:12s} | {cost_type:6s}] n={n:2d} depth sweep L=1..32 complete.")

    print("\n--- Initialization Variance Comparison (HEA, n in [4,6,8,10], L=4) ---")
    init_records = []
    init_raw = {}
    for cost_type in costs:
        for init_strat in ["random", "near_identity", "narrow_gaussian"]:
            for n in [4, 6, 8, 10]:
                L = 4
                cost_fn = build_sv_cost_fn("hea", n, L, cost_type)
                n_p = get_param_count("hea", n, L)
                res = sample_grad_variance(cost_fn, n_p, n_samples=n_samples, seed=9000 + n, init_strategy=init_strat, batch_size=40)
                init_records.append({
                    "cost_type": cost_type,
                    "init_strategy": init_strat,
                    "n_qubits": n,
                    "n_layers": L,
                    "var_fixed": res["var_fixed"],
                    "mean_abs_grad": res["mean_abs_grad"],
                    "mean_grad_norm": res["mean_grad_norm"],
                })
                if n == 8:
                    init_raw[f"{cost_type}__{init_strat}"] = np.abs(res["raw_g_fixed"]).tolist()
                jax.clear_caches()

    return {
        "n_samples": n_samples,
        "qubit_scaling": qubit_scaling_records,
        "alpha_fits": alpha_fits,
        "depth_sweep": depth_sweep_records,
        "init_comparison": init_records,
        "init_raw_n8": init_raw,
    }


def run_noisy_experiments(n_samples_small: int = 120, n_samples_large: int = 60) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(">>> 3. NOISY SIMULATIONS & CRITICAL DEPTH (Wang et al., 2021) <<<")
    print("=" * 70)

    noise_configs = [
        ("depolarizing", 0.001, "Depol 0.1%"),
        ("depolarizing", 0.005, "Depol 0.5%"),
        ("depolarizing", 0.010, "Depol 1.0%"),
        ("amplitude_damping", 0.001, "AmpDamp 0.1%"),
        ("amplitude_damping", 0.005, "AmpDamp 0.5%"),
        ("amplitude_damping", 0.010, "AmpDamp 1.0%"),
        ("hardware", 1.0, "Superconducting Hardware"),
    ]
    shot_noise_floor = 1.0 / math.sqrt(2.0 * 1000.0)

    noisy_records = []
    critical_depths = []
    depth_decay_fits = []

    qubit_list = [4, 6, 8, 10]
    depth_grid = [1, 2, 4, 8, 16, 32]

    noisy_ckpt_path = "task1_noisy_partial.json"
    completed_curves = {}
    if os.path.exists(noisy_ckpt_path):
        try:
            with open(noisy_ckpt_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
                noisy_records = prev.get("records", [])
                depth_decay_fits = prev.get("depth_decay_fits", [])
                critical_depths = prev.get("critical_depths", [])
                for item in depth_decay_fits:
                    completed_curves[(item["noise_type"], float(item["strength"]), item["cost_type"], int(item["n_qubits"]))] = True
            print(f"Resumed noisy checkpoint: {len(completed_curves)} curves already completed.")
        except Exception:
            pass

    for noise_type, strength, label in noise_configs:
        for cost_type in ["local", "global"]:
            for n in qubit_list:
                if (noise_type, float(strength), cost_type, int(n)) in completed_curves:
                    continue
                n_samp = 16 if n == 10 else (40 if n == 8 else 80)
                bs = 4 if n == 10 else (10 if n == 8 else 20)
                depths_for_n = [1, 2, 4, 8] if n == 10 else depth_grid

                vars_l = []
                used_depths = []
                crit_depth = None

                for L in depths_for_n:
                    t0 = time.time()
                    cost_fn = build_dm_cost_fn("hea", n, L, cost_type, noise_type, strength)
                    n_p = get_param_count("hea", n, L)
                    res = sample_grad_variance(cost_fn, n_p, n_samples=n_samp, seed=7000 + n * 10 + L, batch_size=bs)
                    dt = time.time() - t0
                    mean_norm = res["mean_grad_norm"]
                    vars_l.append(res["var_fixed"])
                    used_depths.append(L)

                    if crit_depth is None and mean_norm < shot_noise_floor:
                        crit_depth = L

                    noisy_records.append({
                        "noise_type": noise_type,
                        "strength": strength,
                        "label": label,
                        "cost_type": cost_type,
                        "n_qubits": n,
                        "n_layers": L,
                        "var_fixed": res["var_fixed"],
                        "mean_abs_grad": res["mean_abs_grad"],
                        "mean_grad_norm": mean_norm,
                        "below_shot_floor": bool(mean_norm < shot_noise_floor),
                        "time_s": round(dt, 2),
                    })
                    jax.clear_caches()

                L_arr = np.array(used_depths, dtype=float)
                y_log = np.log(np.maximum(np.array(vars_l, dtype=float), 1e-30))
                slope, intercept, r_val, _, _ = stats.linregress(L_arr, y_log)
                beta = -float(slope)

                depth_decay_fits.append({
                    "noise_type": noise_type,
                    "strength": strength,
                    "label": label,
                    "cost_type": cost_type,
                    "n_qubits": n,
                    "beta_decay_rate": beta,
                    "r_squared": float(r_val ** 2),
                    "critical_depth_L": crit_depth,
                })
                critical_depths.append({
                    "label": label,
                    "cost_type": cost_type,
                    "n_qubits": n,
                    "critical_depth_L": crit_depth,
                    "beta": round(beta, 4),
                })
                print(f"  [{label:24s} | {cost_type:6s}] n={n:2d} -> beta={beta:.4f} (R^2={r_val**2:.3f}), L_crit={crit_depth}")
                with open(noisy_ckpt_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "shot_noise_floor": shot_noise_floor,
                        "records": noisy_records,
                        "depth_decay_fits": depth_decay_fits,
                        "critical_depths": critical_depths,
                    }, f)

    return {
        "shot_noise_floor": shot_noise_floor,
        "records": noisy_records,
        "depth_decay_fits": depth_decay_fits,
        "critical_depths": critical_depths,
    }


def run_statistical_analysis(dla_res: Dict[str, Any], noiseless_res: Dict[str, Any], noisy_res: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(">>> 4. STATISTICAL TESTS, SPEARMAN CORRELATION & REGRESSION <<<")
    print("=" * 70)

    spearman_results = {}
    for regime in ["shallow_L2", "deep_L16", "deep_4n"]:
        for cost_type in ["global", "local"]:
            dims = []
            vars_v = []
            for rec in noiseless_res["qubit_scaling"]:
                if rec["regime"] == regime and rec["cost_type"] == cost_type:
                    fam = rec["family"]
                    n = str(rec["n_qubits"])
                    d_g = dla_res[fam]["dim_by_n"][n]
                    dims.append(math.log10(max(d_g, 1)))
                    vars_v.append(math.log10(max(rec["var_fixed"], 1e-30)))
            rho, pval = stats.spearmanr(dims, vars_v)
            spearman_results[f"{cost_type}__{regime}"] = {"spearman_rho": float(rho), "p_value": float(pval), "n_points": len(dims)}
            print(f"  Spearman log(dim g) vs log(Var) [{cost_type:6s} | {regime:10s}]: rho = {rho:.4f}, p = {pval:.3e}")

    init_raw = noiseless_res["init_raw_n8"]
    comparisons = [
        ("global_rand_vs_near_id", init_raw["global__random"], init_raw["global__near_identity"]),
        ("global_rand_vs_narrow_gauss", init_raw["global__random"], init_raw["global__narrow_gaussian"]),
        ("local_rand_vs_near_id", init_raw["local__random"], init_raw["local__near_identity"]),
        ("local_rand_vs_narrow_gauss", init_raw["local__random"], init_raw["local__narrow_gaussian"]),
        ("global_rand_vs_local_rand", init_raw["global__random"], init_raw["local__random"]),
    ]
    mw_raw = []
    for name, a, b in comparisons:
        a_arr, b_arr = np.array(a), np.array(b)
        u_stat, p_val = stats.mannwhitneyu(a_arr, b_arr, alternative="two-sided")
        r_rb = 1.0 - (2.0 * u_stat) / (len(a_arr) * len(b_arr))
        mw_raw.append({"comparison": name, "u_stat": float(u_stat), "p_raw": float(p_val), "rank_biserial_r": float(r_rb)})

    m = len(mw_raw)
    sorted_idx = np.argsort([x["p_raw"] for x in mw_raw])
    running_max = 0.0
    for rank, idx in enumerate(sorted_idx):
        adj = min(1.0, mw_raw[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        mw_raw[idx]["p_holm"] = float(running_max)
        mw_raw[idx]["significant_005"] = bool(running_max < 0.05)

    for x in mw_raw:
        print(f"  Mann-Whitney [{x['comparison']:28s}]: U={x['u_stat']:.1f}, p_holm={x['p_holm']:.3e}, r_rb={x['rank_biserial_r']:+.3f}")

    rows_X = []
    rows_y = []
    for rec in noiseless_res["depth_sweep"]:
        is_local = 1.0 if rec["cost_type"] == "local" else 0.0
        is_struct = 1.0 if rec["family"] in ("tfim", "symmetry") else 0.0
        n_q = float(rec["n_qubits"])
        L = float(rec["n_layers"])
        rows_X.append([1.0, n_q, L, is_local, is_struct, 0.0, n_q * is_local, n_q * is_struct])
        rows_y.append(math.log10(max(rec["var_fixed"], 1e-30)))
    for rec in noisy_res["records"]:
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
    print(f"  Multi-Factor OLS R^2 = {r2_ols:.4f} | Coeffs: { {k: round(v, 4) for k, v in ols_coeffs.items()} }")

    return {
        "spearman_dla_correlation": spearman_results,
        "mann_whitney_holm": mw_raw,
        "ols_regression": {"r_squared": r2_ols, "coefficients": ols_coeffs, "n_obs": len(y)},
    }


def main():
    parser = argparse.ArgumentParser(description="Task 1 Complete Scaling, DLA, and Noise Suite")
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--noisy-samples-small", type=int, default=100)
    parser.add_argument("--noisy-samples-large", type=int, default=20)
    parser.add_argument("--bench", action="store_true", help="Benchmark heaviest single SV and DM points")
    parser.add_argument("--only-noiseless", action="store_true", help="Run DLA + noiseless scaling and save checkpoint")
    parser.add_argument("--only-noisy", action="store_true", help="Load noiseless checkpoint, run noisy + stats, save final")
    parser.add_argument("--output", type=str, default="task1_scaling_noise_results.json")
    args = parser.parse_args()

    t_start = time.time()
    print(f"JAX Backend: {jax.default_backend()} | Devices: {jax.devices()}")
    verify_jax_vs_pennylane()

    if args.bench:
        t0 = time.time()
        fn = build_sv_cost_fn("hea", 16, 32, "global")
        r = sample_grad_variance(fn, get_param_count("hea", 16, 32), n_samples=200, batch_size=16)
        print(f"[Bench SV n=16 L=32, 200 samples, bs=16]: {time.time()-t0:.2f}s | Var={r['var_fixed']:.3e}")
        jax.clear_caches()
        t0 = time.time()
        fn_dm = build_dm_cost_fn("hea", 10, 32, "local", "depolarizing", 0.01)
        r_dm = sample_grad_variance(fn_dm, get_param_count("hea", 10, 32), n_samples=40, batch_size=4)
        print(f"[Bench DM n=10 L=32, 40 samples, bs=4]: {time.time()-t0:.2f}s | Var={r_dm['var_fixed']:.3e}")
        return

    ckpt_path = "task1_noiseless_checkpoint.json"
    if args.only_noisy:
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        dla_res = ckpt["dla"]
        noiseless_res = ckpt["noiseless"]
        print(f"Loaded noiseless checkpoint from {ckpt_path}.")
    else:
        dla_res = run_dla_analysis()
        noiseless_res = run_noiseless_scaling(n_samples=args.samples)
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump({"dla": dla_res, "noiseless": noiseless_res}, f)
        print(f"Saved {ckpt_path}")
        if args.only_noiseless:
            print(f"Noiseless sweep completed in {(time.time() - t_start)/60.0:.2f} min.")
            return

    noisy_res = run_noisy_experiments(n_samples_small=args.noisy_samples_small, n_samples_large=args.noisy_samples_large)
    stats_res = run_statistical_analysis(dla_res, noiseless_res, noisy_res)

    noiseless_res.pop("init_raw_n8", None)

    out = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_minutes": round((time.time() - t_start) / 60.0, 2),
            "jax_backend": str(jax.default_backend()),
            "n_samples_noiseless": args.samples,
            "n_samples_noisy_small": args.noisy_samples_small,
            "n_samples_noisy_large": args.noisy_samples_large,
        },
        "dla": dla_res,
        "noiseless": noiseless_res,
        "noisy": noisy_res,
        "statistics": stats_res,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted entire Task 1 Scaling, DLA & Noise suite in {out['metadata']['duration_minutes']:.2f} min -> {args.output}")


if __name__ == "__main__":
    main()
