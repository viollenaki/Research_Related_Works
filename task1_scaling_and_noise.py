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
