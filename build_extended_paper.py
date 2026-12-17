#!/usr/bin/env python3
"""
Build Extended Paper: Merges Sections 1 & 2 from Akbar Sharipov's paper
with the completed Section 3: Empirical Results (Task 1: Ground-State Learning,
30-seed trajectories, SGD sensitivity, 4-16 qubit scaling, DLA, and Noise).
"""

import os
from export_notes_to_docx import compile_academic_note_docx

EXTENDED_PAPER_MD = "PAPER_EXTENDED_TASK1.md"
EXTENDED_PAPER_DOCX = "Why_Quantum_Neural_Networks_Are_Hard_to_Train_with_Section3.docx"

with open("PAPER_EXTENDED_TASK1.md", "r", encoding="utf-8") as f:
    old_text = f.read()

# Keep Sections 1 & 2 verbatim up to "## 3  Empirical Results: Task 1 (Ground-State Learning)"
marker = "## 3  Empirical Results: Task 1 (Ground-State Learning)"
idx = old_text.find(marker)
assert idx != -1, "Could not find Section 3 marker in PAPER_EXTENDED_TASK1.md"
