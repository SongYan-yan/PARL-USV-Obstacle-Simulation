#!/usr/bin/env python3
"""Summarize per-step U-PARL traces around collision or terminal failure.

This is deliberately diagnostic only: it does not alter a controller or
rewrite an experiment result.  The output makes it possible to distinguish
late detection, insufficient braking distance, and insufficient turning.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize_trace(path):
    frame = pd.read_csv(path)
    if frame.empty:
        return {"trace": path.name, "rows": 0}
    clearance = frame["clearance_after_m"].to_numpy(float)
    collision_indices = np.flatnonzero(clearance < 0.0)
    collision_index = int(collision_indices[0]) if len(collision_indices) else -1
    end_index = collision_index if collision_index >= 0 else len(frame) - 1
    prefix = frame.iloc[: end_index + 1]
    safety = frame["safety_event"].fillna("").astype(str)
    safety_indices = np.flatnonzero(safety.iloc[: end_index + 1].isin(["slow", "stop"]))
    first_safety_index = int(safety_indices[0]) if len(safety_indices) else -1
    stop_indices = np.flatnonzero(safety.iloc[: end_index + 1].eq("stop"))
    first_stop_index = int(stop_indices[0]) if len(stop_indices) else -1

    def value_at_or_before(column, index):
        if index < 0:
            return np.nan
        return float(frame.iloc[index][column])

    result = {
        "trace": path.name,
        "rows": len(frame),
        "collision": int(collision_index >= 0),
        "collision_time_s": value_at_or_before("time_s", collision_index),
        "first_safety_time_s": value_at_or_before("time_s", first_safety_index),
        "first_stop_time_s": value_at_or_before("time_s", first_stop_index),
        "safety_to_collision_s": (
            value_at_or_before("time_s", collision_index)
            - value_at_or_before("time_s", first_safety_index)
            if collision_index >= 0 and first_safety_index >= 0 else np.nan
        ),
        "clearance_at_end_m": float(prefix["clearance_after_m"].iloc[-1]),
        "minimum_clearance_m": float(prefix["clearance_after_m"].min()),
        "speed_at_end_mps": float(np.hypot(prefix["u_before_mps"].iloc[-1], prefix["v_before_mps"].iloc[-1])),
        "max_speed_before_end_mps": float(np.hypot(prefix["u_before_mps"], prefix["v_before_mps"]).max()),
        "thrust_left_at_end_n": float(prefix["thrust_left_n"].iloc[-1]),
        "thrust_right_at_end_n": float(prefix["thrust_right_n"].iloc[-1]),
        "parl_valid_fraction_before_end": float(prefix["parl_valid_execution"].mean()),
        "safety_override_count_before_end": int(prefix["safety_overridden"].sum()),
    }
    for horizon in (3.0, 2.0, 1.0):
        if collision_index >= 0:
            target_time = float(frame.iloc[collision_index]["time_s"]) - horizon
            candidates = np.flatnonzero(frame["time_s"].to_numpy(float) <= target_time)
            index = int(candidates[-1]) if len(candidates) else 0
            result[f"clearance_{horizon:.0f}s_before_collision_m"] = float(frame.iloc[index]["clearance_after_m"])
            result[f"speed_{horizon:.0f}s_before_collision_mps"] = float(np.hypot(frame.iloc[index]["u_before_mps"], frame.iloc[index]["v_before_mps"]))
        else:
            result[f"clearance_{horizon:.0f}s_before_collision_m"] = np.nan
            result[f"speed_{horizon:.0f}s_before_collision_mps"] = np.nan
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    traces = sorted(args.run_dir.glob("trace_*_seed*.csv"))
    if not traces:
        parser.error(f"no trace files found in {args.run_dir}")
    output = pd.DataFrame([summarize_trace(path) for path in traces])
    destination = args.run_dir / "failure_trace_summary.csv"
    output.to_csv(destination, index=False)
    print(output.to_string(index=False))
    print(f"summary: {destination}")


if __name__ == "__main__":
    main()
