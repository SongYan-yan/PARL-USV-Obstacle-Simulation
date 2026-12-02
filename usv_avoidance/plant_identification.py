#!/usr/bin/env python3
"""Identify and validate a hidden grey-box USV plant from real-boat logs."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from data_driven_plant import IdentifiedUSVPlant, wrap
from project_paths import RESULTS_ROOT, USV_DATA_ROOT


DT = 0.1
MASS = np.array([9.82, 17.39, 2.93])
ARM = 0.19
NOMINAL_LINEAR = np.array([4.61, 7.39, 2.53])
NOMINAL_QUADRATIC = np.array([11.00, 33.63, 5.68])
DATA_ROOT = USV_DATA_ROOT

SPLITS = {
    "train": [
        "1.1.csv", "2.1.csv", "20.1.csv", "9.1.csv", "11.1.csv",
        "18.1.csv", "22.1.csv", "23.1.csv", "24.1.csv",
        "quan1.1.csv", "quan2.1.csv", "b1.1.csv", "b3.1.csv",
        "b2.1.csv", "b4.1.csv",
    ],
    "validation": [
        "52.1.csv", "43.1.csv", "41.1.csv", "49.1.csv", "53.1.csv",
        "30.1.csv", "quan5.1.csv", "quan12.1.csv", "34.1.csv",
        "36.1.csv", "33.1.csv",
    ],
    "test": [
        "6.1.csv", "48.1.csv", "45.1.csv", "55.1.csv", "29.1.csv",
        "quan8.1.csv", "38.1.csv", "35.1.csv",
    ],
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_log(path):
    required = ["Timestamp", "x", "y", "psi", "u", "v", "r", "T_left", "T_right"]
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} lacks columns: {missing}")
    frame = frame[required].replace([np.inf, -np.inf], np.nan).dropna().copy()
    frame = frame.drop_duplicates("Timestamp").sort_values("Timestamp").reset_index(drop=True)
    if len(frame) < 31:
        raise ValueError(f"{path} has too few valid samples: {len(frame)}")
    median_dt = float(frame.Timestamp.diff().dropna().median())
    if not 0.085 <= median_dt <= 0.115:
        raise ValueError(f"{path} median sample interval is {median_dt:.4f} s")
    frame["psi"] = np.unwrap(frame.psi.to_numpy(dtype=float))
    window = min(11, len(frame) if len(frame) % 2 else len(frame) - 1)
    window = max(window, 5)
    for column in ("u", "v", "r"):
        values = frame[column].to_numpy(dtype=float)
        frame[column + "_filtered"] = savgol_filter(values, window, 3)
        frame["d" + column] = savgol_filter(values, window, 3, deriv=1, delta=DT)
    return frame


def actuator_forces(frame, gain_left, gain_right, tau_left, tau_right, delay_steps):
    command_left = frame.T_left.to_numpy(dtype=float)
    command_right = frame.T_right.to_numpy(dtype=float)
    delayed_left = np.r_[np.repeat(command_left[0], delay_steps), command_left][
        :len(command_left)
    ]
    delayed_right = np.r_[np.repeat(command_right[0], delay_steps), command_right][
        :len(command_right)
    ]
    actual_left = np.empty_like(command_left)
    actual_right = np.empty_like(command_right)
    actual_left[0] = gain_left * delayed_left[0]
    actual_right[0] = gain_right * delayed_right[0]
    alpha_left = 1.0 - np.exp(-DT / tau_left)
    alpha_right = 1.0 - np.exp(-DT / tau_right)
    for index in range(1, len(frame)):
        actual_left[index] = actual_left[index - 1] + alpha_left * (
            gain_left * delayed_left[index] - actual_left[index - 1]
        )
        actual_right[index] = actual_right[index - 1] + alpha_right * (
            gain_right * delayed_right[index] - actual_right[index - 1]
        )
    return actual_left, actual_right


def unpack(values):
    return {
        "Xu": values[0], "Xuu": values[1],
        "Yv": values[2], "Yvv": values[3],
        "Nr": values[4], "Nrr": values[5],
        "gain_left": values[6], "gain_right": values[7],
        "tau_left_s": values[8], "tau_right_s": values[9],
    }


def acceleration_residual(values, frames, delay_steps):
    p = unpack(values)
    blocks = []
    for frame in frames:
        left, right = actuator_forces(
            frame, p["gain_left"], p["gain_right"],
            p["tau_left_s"], p["tau_right_s"], delay_steps,
        )
        u = frame.u_filtered.to_numpy()
        v = frame.v_filtered.to_numpy()
        r = frame.r_filtered.to_numpy()
        predicted_du = (
            left + right + MASS[0] * v * r
            - p["Xu"] * u - p["Xuu"] * np.abs(u) * u
        ) / MASS[0]
        predicted_dv = (
            -MASS[0] * u * r - p["Yv"] * v - p["Yvv"] * np.abs(v) * v
        ) / MASS[1]
        predicted_dr = (
            (right - left) * ARM
            - p["Nr"] * r - p["Nrr"] * np.abs(r) * r
        ) / MASS[2]
        # Robust scaling gives each degree of freedom comparable influence.
        blocks.append(np.column_stack([
            (predicted_du - frame.du.to_numpy()) / 0.20,
            (predicted_dv - frame.dv.to_numpy()) / 0.18,
            (predicted_dr - frame.dr.to_numpy()) / 0.15,
        ]).ravel())
    return np.concatenate(blocks)


INITIAL = np.array([4.61, 11.0, 7.39, 33.63, 2.53, 5.68, 1.0, 1.0, 0.25, 0.25])
# The PWM-to-thrust curve was independently calibrated. Keeping actuator gains
# close to that calibration prevents gain and drag from becoming interchangeable
# in the fit. The remaining bounds are deliberately broad but physically
# positive; bound contact is reported in the frozen configuration.
LOWER = np.array([1.0, 1.0, 1.0, 1.0, 0.20, 0.10, 0.85, 0.85, 0.08, 0.08])
UPPER = np.array([20.0, 50.0, 40.0, 120.0, 10.0, 30.0, 1.15, 1.15, 0.80, 0.80])


def fit_parameters(frames, delay_steps, max_nfev=180):
    return least_squares(
        acceleration_residual, INITIAL, bounds=(LOWER, UPPER),
        args=(frames, delay_steps), loss="soft_l1", f_scale=1.0,
        max_nfev=max_nfev, verbose=0,
    )


def config_from(values, delay_steps, bootstrap_std=None):
    parameters = {name: float(value) for name, value in unpack(values).items()}
    parameters["delay_steps"] = int(delay_steps)
    parameters["delay_s"] = float(delay_steps * DT)
    return {
        "schema_version": 1,
        "description": "Hidden execution plant identified from real USV logs",
        "fixed_parameters": {
            "mass": MASS.tolist(), "thruster_arm_m": ARM, "dt_s": DT,
        },
        "parameters": parameters,
        "bootstrap_std": bootstrap_std or {},
        "algorithm_visibility": "hidden; unavailable to avoidance predictors",
    }


def nominal_step(state, left, right):
    x, y, psi, u, v, r = state
    nu = np.array([u, v, r])
    coriolis = np.array([
        [0.0, 0.0, -MASS[0] * v],
        [0.0, 0.0, MASS[0] * u],
        [MASS[0] * v, -MASS[0] * u, 0.0],
    ])
    damping = np.diag(NOMINAL_LINEAR + NOMINAL_QUADRATIC * np.abs(nu))
    force = np.array([left + right, 0.0, (right - left) * ARM])
    nu_new = nu + np.linalg.solve(np.diag(MASS), force - coriolis @ nu - damping @ nu) * DT
    rotation = np.array([
        [np.cos(psi), -np.sin(psi), 0.0],
        [np.sin(psi), np.cos(psi), 0.0],
        [0.0, 0.0, 1.0],
    ])
    eta = np.array([x, y, psi]) + rotation @ nu_new * DT
    eta[2] = wrap(eta[2])
    return np.r_[eta, nu_new]


def rollout_window(frame, start, steps, config, model):
    row = frame.iloc[start]
    state = np.array([row.x, row.y, row.psi, row.u_filtered, row.v_filtered, row.r_filtered])
    if model == "identified":
        plant = IdentifiedUSVPlant(config, sample_parameters=False)
        plant.reset((row.T_left, row.T_right))
    trajectory = []
    for index in range(start, start + steps):
        left = float(frame.iloc[index].T_left)
        right = float(frame.iloc[index].T_right)
        state = plant.step(state, left, right, DT) if model == "identified" else nominal_step(state, left, right)
        trajectory.append(state.copy())
    return np.asarray(trajectory)


def evaluate(frames_by_name, config, split):
    rows = []
    examples = {}
    for name, frame in frames_by_name.items():
        for horizon_s in (1.0, 2.0, 3.0):
            steps = int(round(horizon_s / DT))
            starts = range(0, len(frame) - steps - 1, 10)
            for model in ("nominal", "identified"):
                errors = []
                for start in starts:
                    trajectory = rollout_window(frame, start, steps, config, model)
                    actual = frame.iloc[start + steps]
                    final = trajectory[-1]
                    errors.append([
                        np.hypot(final[0] - actual.x, final[1] - actual.y),
                        abs(wrap(final[2] - actual.psi)),
                        final[3] - actual.u, final[4] - actual.v, final[5] - actual.r,
                    ])
                    if name not in examples and horizon_s == 3.0 and model == "identified":
                        examples[name] = (start, trajectory)
                error = np.asarray(errors)
                rows.append({
                    "split": split, "file": name, "model": model,
                    "horizon_s": horizon_s, "windows": len(error),
                    "position_rmse_m": float(np.sqrt(np.mean(error[:, 0] ** 2))),
                    "heading_mae_deg": float(np.degrees(np.mean(error[:, 1]))),
                    "u_rmse_mps": float(np.sqrt(np.mean(error[:, 2] ** 2))),
                    "v_rmse_mps": float(np.sqrt(np.mean(error[:, 3] ** 2))),
                    "r_rmse_radps": float(np.sqrt(np.mean(error[:, 4] ** 2))),
                })
    return pd.DataFrame(rows), examples


def plot_metrics(metrics, output):
    summary = metrics.groupby(["model", "horizon_s"])[
        ["position_rmse_m", "heading_mae_deg", "u_rmse_mps", "v_rmse_mps", "r_rmse_radps"]
    ].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    for model, group in summary.groupby("model"):
        label = "Identified hidden plant" if model == "identified" else "Nominal physics"
        axes[0].plot(group.horizon_s, group.position_rmse_m, marker="o", label=label)
        axes[1].plot(group.horizon_s, group.heading_mae_deg, marker="o", label=label)
        axes[2].plot(group.horizon_s, group.u_rmse_mps, marker="o", label=label)
    labels = [("Position RMSE [m]"), ("Heading MAE [deg]"), ("Surge RMSE [m/s]")]
    for axis, label in zip(axes, labels):
        axis.set_xlabel("Prediction horizon [s]")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "rollout_comparison.pdf")
    fig.savefig(output / "rollout_comparison.png", dpi=300)
    plt.close(fig)
    return summary


def plot_validation_example(frame, config, output):
    steps = min(30, len(frame) - 2)
    nominal = rollout_window(frame, 0, steps, config, "nominal")
    identified = rollout_window(frame, 0, steps, config, "identified")
    actual = frame.iloc[1:steps + 1]
    time_s = np.arange(1, steps + 1) * DT
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    axes[0].plot(actual.x, actual.y, color="black", label="Real boat")
    axes[0].plot(nominal[:, 0], nominal[:, 1], "--", label="Nominal physics")
    axes[0].plot(identified[:, 0], identified[:, 1], label="Identified plant")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].axis("equal")
    axes[1].plot(time_s, actual.u, color="black")
    axes[1].plot(time_s, nominal[:, 3], "--")
    axes[1].plot(time_s, identified[:, 3])
    axes[1].set_ylabel("Surge velocity [m/s]")
    axes[2].plot(time_s, actual.r, color="black")
    axes[2].plot(time_s, nominal[:, 5], "--")
    axes[2].plot(time_s, identified[:, 5])
    axes[2].set_ylabel("Yaw rate [rad/s]")
    for axis in axes[1:]:
        axis.set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "trajectory_validation.pdf")
    fig.savefig(output / "trajectory_validation.png", dpi=300)
    plt.close(fig)


def plot_bootstrap(samples, names, center, output):
    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.3))
    for index, (axis, name) in enumerate(zip(axes.ravel(), names)):
        axis.boxplot(samples[:, index], widths=0.5, showfliers=True)
        axis.axhline(center[index], color="#D55E00", linestyle="--", linewidth=1.1)
        axis.set_title(name)
        axis.set_xticks([])
        axis.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output / "parameter_bootstrap.pdf")
    fig.savefig(output / "parameter_bootstrap.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--output", type=Path, default=RESULTS_ROOT / "plant_identification"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/identified_plant.json"))
    parser.add_argument("--max-delay-steps", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=12)
    parser.add_argument("--max-nfev", type=int, default=180)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.config.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    frames = {}
    for split, names in SPLITS.items():
        frames[split] = {}
        for name in names:
            path = args.data_root / name
            if not path.exists():
                raise FileNotFoundError(path)
            frame = read_log(path)
            frames[split][name] = frame
            manifest_rows.append({
                "split": split, "file": name, "path": str(path),
                "samples": len(frame), "duration_s": (len(frame) - 1) * DT,
                "sha256": sha256(path),
            })
    pd.DataFrame(manifest_rows).to_csv(args.output / "dataset_manifest.csv", index=False)

    train_frames = list(frames["train"].values())
    validation_frames = list(frames["validation"].values())
    candidates = []
    solutions = {}
    for delay in range(args.max_delay_steps + 1):
        result = fit_parameters(train_frames, delay, args.max_nfev)
        solutions[delay] = result
        validation_residual = acceleration_residual(result.x, validation_frames, delay)
        candidates.append({
            "delay_steps": delay, "delay_s": delay * DT,
            "train_robust_cost": result.cost,
            "validation_acceleration_rmse": float(np.sqrt(np.mean(validation_residual ** 2))),
            "optimizer_success": bool(result.success), "nfev": result.nfev,
        })
    candidate_frame = pd.DataFrame(candidates)
    candidate_frame.to_csv(args.output / "delay_selection.csv", index=False)
    best_delay = int(candidate_frame.loc[candidate_frame.validation_acceleration_rmse.idxmin(), "delay_steps"])
    best = solutions[best_delay]

    rng = np.random.default_rng(20261117)
    bootstrap_values = []
    for _ in range(args.bootstrap):
        indices = rng.integers(0, len(train_frames), len(train_frames))
        sample = [train_frames[index] for index in indices]
        bootstrap_values.append(fit_parameters(sample, best_delay, max(80, args.max_nfev // 2)).x)
    bootstrap_values = np.asarray(bootstrap_values)
    names = list(unpack(best.x))
    bootstrap_std = {
        name: float(value) for name, value in zip(names, bootstrap_values.std(axis=0, ddof=1))
    }
    config = config_from(best.x, best_delay, bootstrap_std)
    config["bootstrap_samples"] = [
        {
            **{name: float(value) for name, value in zip(names, row)},
            "delay_steps": best_delay,
            "delay_s": best_delay * DT,
        }
        for row in bootstrap_values
    ]
    config["data"] = {
        "root": str(args.data_root),
        "manifest_sha256": sha256(args.output / "dataset_manifest.csv"),
        "split_counts": {key: len(value) for key, value in SPLITS.items()},
    }
    config["fit"] = {
        "optimizer_success": bool(best.success), "cost": float(best.cost),
        "nfev": int(best.nfev), "bootstrap_replicates": args.bootstrap,
        "parameters_near_bounds": [
            name for name, value, low, high in zip(
                list(unpack(best.x)), best.x, LOWER, UPPER
            )
            if (value - low) <= 0.01 * (high - low)
            or (high - value) <= 0.01 * (high - low)
        ],
    }
    args.config.write_text(json.dumps(config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    pd.DataFrame(bootstrap_values, columns=names).to_csv(
        args.output / "identified_plant_bootstrap.csv", index=False
    )

    all_metrics = []
    for split in ("validation", "test"):
        metrics, _ = evaluate(frames[split], config, split)
        all_metrics.append(metrics)
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(args.output / "rollout_test_metrics.csv", index=False)
    summary = plot_metrics(metrics[metrics.split == "test"], args.output)
    summary.to_csv(args.output / "three_second_summary.csv", index=False)
    first_test = frames["test"][SPLITS["test"][0]]
    plot_validation_example(first_test, config, args.output)
    plot_bootstrap(bootstrap_values, names, best.x, args.output)
    three_second = summary[summary.horizon_s == 3.0].set_index("model")
    compared_metrics = [
        "position_rmse_m", "heading_mae_deg", "u_rmse_mps",
        "v_rmse_mps", "r_rmse_radps",
    ]
    improvements = {
        metric: bool(
            three_second.loc["identified", metric]
            < three_second.loc["nominal", metric]
        )
        for metric in compared_metrics
    }
    near_bounds = config["fit"]["parameters_near_bounds"]
    validation_status = {
        "status": (
            "accepted_with_identifiability_warnings"
            if sum(improvements.values()) >= 3 and improvements["position_rmse_m"]
            else "not_accepted"
        ),
        "criterion": (
            "identified model improves 3 s position RMSE and at least three "
            "of five held-out rollout metrics"
        ),
        "three_second_improvements": improvements,
        "improved_metric_count": sum(improvements.values()),
        "parameters_near_bounds": near_bounds,
        "limitations": [
            "not every 1 s and 2 s position metric improves",
            "parameters near bounds are weakly identifiable from current logs",
            "the model is a grey-box environment, not a full digital twin",
        ],
    }
    (args.output / "validation_status.json").write_text(
        json.dumps(validation_status, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "config": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "identification_source_sha256": sha256(Path(__file__)),
        "hidden_plant_source_sha256": sha256(
            Path(__file__).resolve().parent / "data_driven_plant.py"
        ),
        "data_manifest_sha256": sha256(args.output / "dataset_manifest.csv"),
        "test_files_used_for_fitting": False,
        "validation_files_used_only_for_delay_selection": True,
    }
    (args.output / "identification_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(config["parameters"], indent=2))
    print(summary.to_string(index=False))
    print(f"config: {args.config}")
    print(f"results: {args.output}")


if __name__ == "__main__":
    main()
