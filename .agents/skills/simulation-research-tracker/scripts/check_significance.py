#!/usr/bin/env python3
"""
check_significance.py
Compares simulation results from two JSON outputs to evaluate whether changes are statistically
and practically significant for inclusion in quantum research notes.
"""

import argparse
import json
import os
import sys
import numpy as np

def load_results(path):
    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def evaluate_metrics(baseline, candidate):
    report = []
    has_significant_changes = False

    report.append("# Simulation Significance Evaluation Report\n")

    # If dict with metrics or runs
    for key in set(list(baseline.keys()) + list(candidate.keys())):
        if key not in baseline:
            report.append(f"### [NEW FEATURE] Metric `{key}` detected in candidate run.")
            has_significant_changes = True
            continue
        if key not in candidate:
            report.append(f"### [REMOVED] Metric `{key}` absent in candidate run.")
            continue

        b_val = baseline[key]
        c_val = candidate[key]

        if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
            delta = c_val - b_val
            pct = (delta / (abs(b_val) + 1e-9)) * 100
            is_sig = abs(pct) >= 10.0
            status = "CRITICAL / SIGNIFICANT" if is_sig else "NOMINAL"
            if is_sig:
                has_significant_changes = True
            report.append(
                f"- **{key}**: Baseline = `{b_val:.6f}`, Candidate = `{c_val:.6f}` "
                f"(Delta: `{delta:+.6f}`, `{pct:+.2f}%`) -> **{status}**"
            )

        elif isinstance(b_val, list) and isinstance(c_val, list):
            try:
                b_arr = np.array(b_val, dtype=float)
                c_arr = np.array(c_val, dtype=float)
                if b_arr.size > 0 and c_arr.size > 0:
                    b_mean, c_mean = np.mean(b_arr), np.mean(c_arr)
                    b_std, c_std = np.std(b_arr), np.std(c_arr)
                    diff_mean = c_mean - b_mean
                    rel_change = (diff_mean / (abs(b_mean) + 1e-9)) * 100
                    is_sig = abs(rel_change) >= 10.0
                    if is_sig:
                        has_significant_changes = True
                    report.append(
                        f"- **{key} (Array, N={len(c_val)})**: Mean `{b_mean:.4f}±{b_std:.4f}` -> `{c_mean:.4f}±{c_std:.4f}` "
                        f"(Mean Shift: `{rel_change:+.2f}%`) -> **{'SIGNIFICANT' if is_sig else 'NOMINAL'}**"
                    )
            except Exception:
                pass

    report.append("\n## Research Recommendation:")
    if has_significant_changes:
        report.append(
            "> [!IMPORTANT]\n"
            "> **Significant changes detected!** Update relevant markdown files in `notes/` "
            "and sync `notes/00_RESEARCH_OVERVIEW_AND_INDEX.md`."
        )
    else:
        report.append("> Results are within expected variance bounds. Standard documentation logging is sufficient.")

    return has_significant_changes, "\n".join(report)

def main():
    parser = argparse.ArgumentParser(description="Evaluate simulation significance.")
    parser.add_argument("--baseline", required=True, help="Path to baseline JSON results")
    parser.add_argument("--candidate", required=True, help="Path to candidate JSON results")
    parser.add_argument("--out", help="Optional path to output markdown report")
    args = parser.parse_args()

    baseline = load_results(args.baseline)
    candidate = load_results(args.candidate)

    has_sig, report = evaluate_metrics(baseline, candidate)
    print(report)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport written to {args.out}")

if __name__ == "__main__":
    main()
