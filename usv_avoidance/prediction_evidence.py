#!/usr/bin/env python3
"""Build short-horizon evidence for the PARL model used by Chapter 3."""

import __main__
import hashlib
import math
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from project_paths import PARL_PROJECT_ROOT, RESULTS_ROOT, USV_DATA_ROOT


PROJECT = PARL_PROJECT_ROOT
DATA_ROOT = USV_DATA_ROOT
MODEL_DIR = PROJECT / "models1"
NORMALIZER_PATH = PROJECT / "data1/baseline_normalizer_10_60.pkl"
OUT = RESULTS_ROOT / "prediction_evidence"

HISTORY_STEPS = 10
MODEL_STEPS = 60
EVALUATION_STEPS = 30
DT = 0.1
STRIDE = 10
BATCH_SIZE = 128
CALIBRATION_LEVEL = 0.90

CALIBRATION_FILES = (
    "52.1.csv", "43.1.csv", "41.1.csv", "49.1.csv", "53.1.csv",
    "30.1.csv", "quan5.1.csv", "quan12.1.csv", "34.1.csv",
    "36.1.csv", "33.1.csv",
)
TEST_FILES = (
    "6.1.csv", "48.1.csv", "45.1.csv", "55.1.csv", "29.1.csv",
    "quan8.1.csv", "38.1.csv", "35.1.csv",
)

MASS = np.array([9.82, 17.39, 2.93], dtype=float)
LINEAR_DAMPING = np.array([4.61, 7.39, 2.53], dtype=float)
QUADRATIC_DAMPING = np.array([11.00, 33.63, 5.68], dtype=float)
THRUSTER_ARM = 0.19


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def load_models():
    sys.path.insert(0, str(PROJECT))
    from motion_predictor import BaselineHybridNormalizer
    from train_residual_model import ConcatResidualPredictor

    __main__.BaselineHybridNormalizer = BaselineHybridNormalizer
    with NORMALIZER_PATH.open("rb") as stream:
        normalizer = pickle.load(stream)
    paths = sorted(MODEL_DIR.glob("best_concat_model_10_60_seed*.pth"))
    if len(paths) != 10:
        raise RuntimeError(f"expected 10 PARL checkpoints, found {len(paths)}")
    models = []
    for path in paths:
        model = ConcatResidualPredictor(
            sequence_input_size=6,
            control_input_size=3,
            hidden_size=128,
            output_size=3,
            prediction_steps=MODEL_STEPS,
            num_layers=2,
            dropout=0.3,
        )
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        models.append(model)
    return normalizer, models, paths


def make_windows(file_names):
    histories = []
    controls = []
    initial_states = []
    truths = []
    sources = []
    for name in file_names:
        path = DATA_ROOT / name
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if "N" not in frame:
            frame["N"] = (
                frame["T_right"] - frame["T_left"]
            ) * THRUSTER_ARM
        for start in range(
            0, len(frame) - HISTORY_STEPS - MODEL_STEPS + 1, STRIDE
        ):
            history = frame.iloc[
                start:start + HISTORY_STEPS
            ][["T_left", "T_right", "N", "u", "v", "r"]].to_numpy(float)
            future = frame.iloc[
                start + HISTORY_STEPS:start + HISTORY_STEPS + MODEL_STEPS
            ][["T_left", "T_right", "N"]].to_numpy(float)
            current = frame.iloc[start + HISTORY_STEPS - 1][
                ["x", "y", "psi", "u", "v", "r"]
            ].to_numpy(float)
            truth = frame.iloc[
                start + HISTORY_STEPS:start + HISTORY_STEPS + EVALUATION_STEPS
            ][["x", "y", "psi", "u", "v", "r"]].to_numpy(float)
            histories.append(history)
            controls.append(future)
            initial_states.append(current)
            truths.append(truth)
            sources.append(name)
    if not histories:
        raise RuntimeError("no evaluation windows were created")
    return {
        "history": np.asarray(histories),
        "controls": np.asarray(controls),
        "initial": np.asarray(initial_states),
        "truth": np.asarray(truths),
        "source": np.asarray(sources),
    }


def physics_velocity_rollout(initial_states, controls):
    count = len(initial_states)
    velocity = initial_states[:, 3:6].copy()
    output = np.zeros((count, MODEL_STEPS, 3), dtype=float)
    for step in range(MODEL_STEPS):
        u = velocity[:, 0]
        v = velocity[:, 1]
        coriolis = np.column_stack([
            -MASS[0] * v * velocity[:, 2],
            MASS[0] * u * velocity[:, 2],
            MASS[0] * v * u - MASS[0] * u * v,
        ])
        damping = (
            LINEAR_DAMPING + QUADRATIC_DAMPING * np.abs(velocity)
        ) * velocity
        thrust = np.column_stack([
            controls[:, step, 0] + controls[:, step, 1],
            np.zeros(count),
            controls[:, step, 2],
        ])
        velocity += (thrust - coriolis - damping) / MASS * DT
        output[:, step] = velocity
    return output


def normalize_batch(normalizer, values, method):
    shape = values.shape
    flattened = values.reshape(-1, shape[-1])
    return method(flattened).reshape(shape)


def ensemble_predictions(windows, normalizer, models):
    all_batches = []
    for first in range(0, len(windows["history"]), BATCH_SIZE):
        last = min(first + BATCH_SIZE, len(windows["history"]))
        history = windows["history"][first:last]
        controls = windows["controls"][first:last]
        initial = windows["initial"][first:last]
        history_norm = normalize_batch(
            normalizer, history, normalizer.normalize_historical_features
        )
        controls_norm = normalize_batch(
            normalizer, controls, normalizer.normalize_control_input
        )
        history_tensor = torch.as_tensor(history_norm, dtype=torch.float32)
        controls_tensor = torch.as_tensor(controls_norm, dtype=torch.float32)
        physics_velocity = physics_velocity_rollout(initial, controls)
        predictions = []
        with torch.inference_mode():
            for model in models:
                residual_norm = model(history_tensor, controls_tensor).numpy()
                residual = normalize_batch(
                    normalizer,
                    residual_norm,
                    normalizer.denormalize_residuals_to_original,
                )
                corrected_velocity = physics_velocity + residual
                eta = initial[:, :3].copy()
                trajectory = np.zeros(
                    (len(initial), EVALUATION_STEPS, 3), dtype=float
                )
                for step in range(EVALUATION_STEPS):
                    psi = eta[:, 2]
                    u = corrected_velocity[:, step, 0]
                    v = corrected_velocity[:, step, 1]
                    r = corrected_velocity[:, step, 2]
                    eta[:, 0] += (np.cos(psi) * u - np.sin(psi) * v) * DT
                    eta[:, 1] += (np.sin(psi) * u + np.cos(psi) * v) * DT
                    eta[:, 2] = wrap(eta[:, 2] + r * DT)
                    trajectory[:, step] = eta
                predictions.append(trajectory)
        all_batches.append(np.stack(predictions, axis=1))
    return np.concatenate(all_batches, axis=0)


def prediction_statistics(predictions, truth):
    mean = predictions.mean(axis=1)
    mean[:, :, 2] = np.arctan2(
        np.sin(predictions[:, :, :, 2]).mean(axis=1),
        np.cos(predictions[:, :, :, 2]).mean(axis=1),
    )
    ddof = 1 if predictions.shape[1] > 1 else 0
    std = predictions[:, :, :, :2].std(axis=1, ddof=ddof)
    position_error = np.linalg.norm(mean[:, :, :2] - truth[:, :, :2], axis=2)
    heading_error = np.abs(wrap(mean[:, :, 2] - truth[:, :, 2]))
    radial_spread = np.linalg.norm(std, axis=2)
    return position_error, heading_error, std, radial_spread


def conformal_quantile(values, level):
    n = len(values)
    adjusted = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(values, adjusted, method="higher"))


def build_profile(calibration, evaluation, model_paths):
    cal_error, _, _, _ = calibration
    error, heading, std, radial_spread = evaluation
    radius = np.asarray([
        conformal_quantile(cal_error[:, step], CALIBRATION_LEVEL)
        for step in range(EVALUATION_STEPS)
    ])
    return pd.DataFrame({
        "time_s": np.arange(1, EVALUATION_STEPS + 1) * DT,
        "sigma_x": std[:, :, 0].mean(axis=0),
        "sigma_y": std[:, :, 1].mean(axis=0),
        "radial_ensemble_spread_m": radial_spread.mean(axis=0),
        "position_mae_m": error.mean(axis=0),
        "position_rmse_m": np.sqrt(np.mean(error ** 2, axis=0)),
        "position_error_q90_m": np.quantile(error, 0.90, axis=0),
        "heading_mae_deg": np.degrees(heading).mean(axis=0),
        "raw_1spread_coverage": np.mean(error <= radial_spread, axis=0),
        "raw_2spread_coverage": np.mean(error <= 2.0 * radial_spread, axis=0),
        "calibrated_radius_90_m": radius,
        "calibrated_coverage_90": np.mean(error <= radius[None, :], axis=0),
        "calibration_windows": cal_error.shape[0],
        "evaluation_windows": error.shape[0],
        "ensemble_models": len(model_paths),
        "model_checkpoint": ";".join(path.name for path in model_paths),
        "history_steps": HISTORY_STEPS,
        "model_horizon_steps": MODEL_STEPS,
        "evaluated_horizon_steps": EVALUATION_STEPS,
    })


def plot_profile(profile, stem="short_horizon_evidence"):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    axes[0].plot(profile["time_s"], profile["position_mae_m"], label="MAE")
    axes[0].plot(profile["time_s"], profile["position_rmse_m"], label="RMSE")
    axes[0].plot(
        profile["time_s"], profile["calibrated_radius_90_m"],
        label="90% calibrated radius",
    )
    axes[0].set(xlabel="Prediction time [s]", ylabel="Position error [m]")
    axes[0].grid(alpha=0.22)
    axes[0].legend()
    axes[1].plot(
        profile["time_s"], profile["raw_2spread_coverage"],
        label="Raw 2-spread",
    )
    axes[1].plot(
        profile["time_s"], profile["calibrated_coverage_90"],
        label="Calibrated",
    )
    axes[1].axhline(CALIBRATION_LEVEL, color="black", linestyle="--")
    axes[1].set(
        xlabel="Prediction time [s]", ylabel="Test-set empirical coverage",
        ylim=(0.0, 1.02),
    )
    axes[1].grid(alpha=0.22)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=240)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    normalizer, models, model_paths = load_models()
    calibration_windows = make_windows(CALIBRATION_FILES)
    test_windows = make_windows(TEST_FILES)
    configurations = (
        ("deployed_seed10", models[:1], model_paths[:1]),
        ("ensemble10", models, model_paths),
    )
    summaries = []
    for label, selected_models, selected_paths in configurations:
        calibration_predictions = ensemble_predictions(
            calibration_windows, normalizer, selected_models
        )
        test_predictions = ensemble_predictions(
            test_windows, normalizer, selected_models
        )
        calibration = prediction_statistics(
            calibration_predictions, calibration_windows["truth"]
        )
        evaluation = prediction_statistics(
            test_predictions, test_windows["truth"]
        )
        profile = build_profile(calibration, evaluation, selected_paths)
        profile_path = OUT / f"parl_10_60_{label}_short_horizon.csv"
        profile.to_csv(profile_path, index=False)
        horizon = profile.iloc[-1]
        checkpoint = selected_paths[0]
        summaries.append({
            "profile": label,
            "model_family": "PARL-10-to-60",
            "evaluation_horizon_s": float(horizon["time_s"]),
            "calibration_files": len(CALIBRATION_FILES),
            "test_files": len(TEST_FILES),
            "calibration_windows": int(horizon["calibration_windows"]),
            "test_windows": int(horizon["evaluation_windows"]),
            "ensemble_models": int(horizon["ensemble_models"]),
            "model_checkpoint": str(horizon["model_checkpoint"]),
            "first_model_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "position_mae_m": float(horizon["position_mae_m"]),
            "position_rmse_m": float(horizon["position_rmse_m"]),
            "position_error_q90_m": float(horizon["position_error_q90_m"]),
            "heading_mae_deg": float(horizon["heading_mae_deg"]),
            "raw_2spread_coverage": float(horizon["raw_2spread_coverage"]),
            "calibrated_radius_90_m": float(horizon["calibrated_radius_90_m"]),
            "calibrated_coverage_90": float(horizon["calibrated_coverage_90"]),
        })
        plot_profile(profile, f"short_horizon_evidence_{label}")
        print(label, horizon.to_dict())
    pd.DataFrame(summaries).to_csv(
        OUT / "three_second_summary.csv", index=False
    )
    print(f"results: {OUT}")


if __name__ == "__main__":
    main()
