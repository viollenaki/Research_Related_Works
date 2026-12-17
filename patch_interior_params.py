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
