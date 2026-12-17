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
