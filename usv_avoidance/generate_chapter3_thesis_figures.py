#!/usr/bin/env python3
"""Generate thesis-only Chapter 3 figures from frozen formal experiment outputs."""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
import pandas as pd

from project_paths import FORMAL_RESULTS_ROOT, THESIS_FIGURES_DIR


ROOT = FORMAL_RESULTS_ROOT
KNOWN = ROOT / "thesis_ch3_rrt_parl_uparl_known_10seeds_v1"
LIDAR = ROOT / "thesis_ch3_rrt_parl_uparl_lidar_10seeds_v1"
OUT = THESIS_FIGURES_DIR

METHOD_ORDER = ["RRT*", "PARL-RRT*", "U-PARL-RRT*"]
SCENARIO_ORDER = ["single", "staggered", "narrow"]
SCENARIO_LABEL = {"single": "Single buoy", "staggered": "Staggered buoys", "narrow": "Narrow channel"}
COLORS = {"RRT*": "#4878A8", "PARL-RRT*": "#E59F3A", "U-PARL-RRT*": "#3A9D5D"}


def method_name(value):
    for method in ("U-PARL-RRT*", "PARL-RRT*", "RRT*"):
        if value.endswith(method):
            return method
    raise ValueError(value)


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 140,
    })
    OUT.mkdir(parents=True, exist_ok=True)


def copy_formal_figures():
    for prefix, source in (("known", KNOWN), ("lidar", LIDAR)):
        for scenario in SCENARIO_ORDER:
            for kind in ("trajectory", "clearance"):
                shutil.copy2(source / f"{kind}_{scenario}.pdf", OUT / f"ch3_{prefix}_{kind}_{scenario}.pdf")


def architecture_figure():
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    boxes = [
        (0.3, 2.8, 1.65, 1.05, "RTK / IMU / LiDAR", "State and obstacle observations"),
        (2.25, 2.8, 1.65, 1.05, "Map manager", "Known map or online tracks"),
        (4.2, 2.8, 1.65, 1.05, "Global RRT*", "Topology and reference path"),
        (6.15, 2.8, 1.75, 1.05, "PARL primitives", "30-step candidate rollout"),
        (8.2, 2.8, 1.65, 1.05, "Risk evaluation", "Tracking + clearance cost"),
        (6.15, 0.75, 1.75, 1.05, "PI + allocation", "Left/right thrust [0, 12] N"),
        (3.75, 0.75, 1.75, 1.05, "Identified plant", "Hidden closed-loop object"),
        (1.35, 0.75, 1.75, 1.05, "Safety supervisor", "Brake / slow / stale-plan guard"),
    ]
    for x, y, w, h, title, subtitle in boxes:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                             facecolor="#F7F7F7", edgecolor="#333333", linewidth=1.1)
        ax.add_patch(box)
        ax.text(x + w / 2, y + 0.68, title, ha="center", va="center", weight="bold")
        ax.text(x + w / 2, y + 0.31, subtitle, ha="center", va="center", fontsize=7.4)
    arrows = [
        ((1.95, 3.33), (2.25, 3.33)), ((3.9, 3.33), (4.2, 3.33)),
        ((5.85, 3.33), (6.15, 3.33)), ((7.9, 3.33), (8.2, 3.33)),
        ((9.03, 2.8), (7.03, 1.8)), ((6.15, 1.28), (5.5, 1.28)),
        ((3.75, 1.28), (3.1, 1.28)), ((2.22, 1.8), (1.15, 2.8)),
        ((4.62, 1.8), (6.75, 2.8)), ((2.22, 1.8), (4.62, 2.8)),
    ]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.05, color="#444444", connectionstyle="arc3,rad=0.0"))
    ax.text(5.1, 4.45, "Hierarchical closed-loop planning and control", ha="center", fontsize=12, weight="bold")
    ax.text(5.1, 0.18, "Measurements close the loop; PARL is used for local candidates, not RRT* tree expansion.",
            ha="center", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(OUT / "ch3_system_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def scenario_figure():
    scenarios = {
        "single": [(9.0, 0.0, 0.70)],
        "staggered": [(7.0, 0.85, 0.65), (15.0, -0.85, 0.65)],
        "narrow": [(9.5, -2.10, 0.90), (9.5, 2.55, 0.45), (13.0, -2.05, 0.95), (13.0, 2.60, 0.40)],
    }
    goals = {"single": 18.0, "staggered": 23.0, "narrow": 20.0}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), constrained_layout=True)
    for ax, name in zip(axes, SCENARIO_ORDER):
        for x, y, radius in scenarios[name]:
            ax.add_patch(Circle((x, y), radius, facecolor="#D85C5C", edgecolor="#7A2525", alpha=0.72))
            ax.add_patch(Circle((x, y), radius + 0.8, facecolor="none", edgecolor="#D85C5C",
                                linestyle="--", linewidth=0.8, alpha=0.6))
        ax.scatter([0], [0], marker="o", s=48, color="#246BCE", label="Start")
        ax.scatter([goals[name]], [0], marker="*", s=95, color="#238B45", label="Goal")
        ax.annotate("Nominal direction", xy=(goals[name] * 0.58, -3.2), xytext=(goals[name] * 0.2, -3.2),
                    arrowprops=dict(arrowstyle="->", color="#555555"), fontsize=7.5)
        ax.set_xlim(-1, goals[name] + 1)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(SCENARIO_LABEL[name])
        ax.set_xlabel("East x [m]")
    axes[0].set_ylabel("North y [m]")
    axes[0].legend(loc="upper left", frameon=True)
    fig.savefig(OUT / "ch3_scenario_layouts.pdf", bbox_inches="tight")
    plt.close(fig)


def metrics_by_scenario(source, prefix):
    frame = pd.read_csv(source / "paper_main_table.csv")
    frame["method"] = frame["algorithm"].map(method_name)
    metrics = [
        ("success_rate", "Success rate", 100.0),
        ("collision_rate", "Collision rate", 100.0),
        ("mean_spl", "SPL", 1.0),
        ("mean_min_clearance_m", "Minimum clearance [m]", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), constrained_layout=True)
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.24
    for ax, (column, title, scale) in zip(axes.flat, metrics):
        for index, method in enumerate(METHOD_ORDER):
            values = []
            for scenario in SCENARIO_ORDER:
                row = frame[(frame.method == method) & (frame.scenario == scenario)].iloc[0]
                values.append(row[column] * scale)
            ax.bar(x + (index - 1) * width, values, width, label=method, color=COLORS[method])
        ax.set_xticks(x, [SCENARIO_LABEL[s] for s in SCENARIO_ORDER])
        ax.set_title(title)
        if "rate" in column:
            ax.set_ylabel("Rate [%]")
            ax.set_ylim(0, 108)
        elif column == "mean_spl":
            ax.set_ylim(0, 1.08)
        else:
            ax.set_ylim(bottom=0)
    axes[0, 0].legend(ncol=3, loc="lower center", bbox_to_anchor=(1.05, 1.12), frameon=True)
    fig.savefig(OUT / f"ch3_{prefix}_metrics_by_scenario.pdf", bbox_inches="tight")
    plt.close(fig)


def control_trace(source, prefix):
    frame = pd.read_csv(source / "trace_single_seed00.csv")
    t = frame.time_s.to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(10.4, 8.2), sharex=True, constrained_layout=True)
    axes[0].plot(t, frame.planner_v_cmd_mps, label="Planner command", linewidth=1.1)
    axes[0].plot(t, frame.applied_v_cmd_mps, label="Applied command", linewidth=1.0)
    axes[0].plot(t, frame.u_before_mps, label="Surge response", linewidth=1.0)
    axes[0].set_ylabel("Speed [m/s]")
    axes[0].legend(ncol=3)
    axes[1].plot(t, frame.planner_w_cmd_rps, label="Planner yaw-rate", linewidth=1.0)
    axes[1].plot(t, frame.applied_w_cmd_rps, label="Applied yaw-rate", linewidth=1.0)
    axes[1].plot(t, frame.r_before_rps, label="Yaw-rate response", linewidth=1.0)
    axes[1].set_ylabel("Yaw rate [rad/s]")
    axes[1].legend(ncol=3)
    axes[2].plot(t, frame.thrust_left_n, label="Left", linewidth=1.0)
    axes[2].plot(t, frame.thrust_right_n, label="Right", linewidth=1.0)
    axes[2].axhline(12, color="#9A2F2F", linestyle="--", linewidth=0.9, label="Actuator limit")
    axes[2].set_ylabel("Thrust [N]")
    axes[2].legend(ncol=3)
    clearance = frame.clearance_after_m.replace([np.inf, -np.inf], np.nan)
    axes[3].plot(t, clearance, color="#3A7D44", linewidth=1.1, label="Body clearance")
    event = frame.safety_overridden.astype(bool)
    if event.any():
        axes[3].fill_between(t, 0, np.nanmax(clearance), where=event, color="#D85C5C", alpha=0.18,
                             label="Safety override")
    axes[3].axhline(0, color="#9A2F2F", linestyle="--", linewidth=0.9)
    axes[3].set_ylabel("Clearance [m]")
    axes[3].set_xlabel("Time [s]")
    axes[3].legend(ncol=2)
    fig.savefig(OUT / f"ch3_{prefix}_control_trace.pdf", bbox_inches="tight")
    plt.close(fig)


def paired_effects(source, prefix):
    frame = pd.read_csv(source / "paired_comparisons.csv")
    comparator = [name for name in frame.comparator.unique() if name.endswith("PARL-RRT*") and "U-PARL" not in name][0]
    data = frame[frame.comparator == comparator].copy()
    labels = {"success": "Success", "spl": "SPL", "min_clearance_m": "Min. clearance", "path_length_m": "Path length"}
    order = ["success", "spl", "min_clearance_m", "path_length_m"]
    data = data.set_index("metric").loc[order].reset_index()
    mean = data.mean_paired_difference.to_numpy()
    low = data.paired_difference_ci95_low.to_numpy()
    high = data.paired_difference_ci95_high.to_numpy()
    fig, ax = plt.subplots(figsize=(8.7, 4.3))
    y = np.arange(len(data))
    ax.errorbar(mean, y, xerr=[mean - low, high - mean], fmt="o", color="#2F6B3F",
                ecolor="#555555", capsize=4, linewidth=1.2)
    ax.axvline(0, color="#8A2F2F", linestyle="--", linewidth=1.0)
    ax.set_yticks(y, [labels[v] for v in data.metric])
    ax.set_xlabel("Paired difference: U-PARL-RRT* minus PARL-RRT*")
    ax.set_title("Paired mean difference with bootstrap 95% interval")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / f"ch3_{prefix}_paired_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def failure_composition():
    frame = pd.read_csv(LIDAR / "failure_reasons.csv")
    frame["method"] = frame.algorithm.map(method_name)
    categories = ["success", "collision", "timeout", "stale_plan_after_compute_delay"]
    labels = ["Success", "Collision", "Timeout", "Stale plan"]
    pivot = frame.pivot_table(index="method", columns="failure_category", values="count", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    bottom = np.zeros(3)
    palette = ["#3A9D5D", "#C94C4C", "#E59F3A", "#7A6FA8"]
    for category, label, color in zip(categories, labels, palette):
        values = np.array([pivot.loc[m, category] if category in pivot.columns else 0 for m in METHOD_ORDER])
        ax.bar(METHOD_ORDER, values, bottom=bottom, label=label, color=color)
        bottom += values
    ax.set_ylabel("Number of trials")
    ax.set_ylim(0, 32)
    ax.set_title("Outcome composition in the unknown-obstacle experiment (30 trials/method)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.tight_layout()
    fig.savefig(OUT / "ch3_lidar_failure_composition.pdf", bbox_inches="tight")
    plt.close(fig)


def realtime_comparison():
    rows = []
    for mode, source in (("Known map", KNOWN), ("LiDAR map", LIDAR)):
        frame = pd.read_csv(source / "metrics_by_scenario.csv")
        frame["method"] = frame.algorithm.map(method_name)
        for method in METHOD_ORDER:
            subset = frame[frame.method == method]
            rows.append((mode, method, subset.control_ms.mean(), subset.get("control_p95_ms", pd.Series([np.nan])).mean(),
                         subset.replans.mean()))
    table = pd.DataFrame(rows, columns=["mode", "method", "mean", "p95", "replans"])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    x = np.arange(3)
    width = 0.34
    for idx, mode in enumerate(("Known map", "LiDAR map")):
        data = table[table["mode"] == mode].set_index("method").loc[METHOD_ORDER]
        axes[0].bar(x + (idx - 0.5) * width, data["mean"], width, label=mode,
                    color=("#4878A8" if idx == 0 else "#E59F3A"))
        axes[1].bar(x + (idx - 0.5) * width, data["replans"], width, label=mode,
                    color=("#4878A8" if idx == 0 else "#E59F3A"))
    axes[0].axhline(500, color="#9A2F2F", linestyle="--", linewidth=1.0, label="0.5 s decision period")
    axes[0].set_ylabel("Mean local computation [ms]")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_title("Local decision computation")
    axes[1].set_ylabel("Mean replans per trial")
    axes[1].set_title("Event-triggered global replanning")
    for ax in axes:
        ax.set_xticks(x, METHOD_ORDER)
    axes[0].legend()
    fig.savefig(OUT / "ch3_realtime_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    setup()
    copy_formal_figures()
    architecture_figure()
    scenario_figure()
    metrics_by_scenario(KNOWN, "known")
    metrics_by_scenario(LIDAR, "lidar")
    control_trace(KNOWN, "known")
    control_trace(LIDAR, "lidar")
    paired_effects(KNOWN, "known")
    paired_effects(LIDAR, "lidar")
    failure_composition()
    realtime_comparison()
    print("generated Chapter 3 thesis figures in", OUT)


if __name__ == "__main__":
    main()
