#!/usr/bin/env python3
"""Chapter 3 closed-loop simulation for known and lidar-mapped obstacles.

The primary experiment uses a known static obstacle map. An optional lidar-map
mode retains online perception for a supplementary robustness experiment. A
The primary comparison is geometric RRT*, PARL-RRT*, and uncertainty-aware
PARL-RRT*. All three methods share the same path planner, low-level PI loop,
actuator constraints, replanning logic, and terminal controller.
"""

import argparse
import atexit
import hashlib
import json
import math
import platform
import re
import sys
import time
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev

import avoidance_benchmark as bench
from uncertainty_mp_rrt import MODEL_STEPS, ParlEnsemble, UNCERTAINTY_CSV
from project_paths import RESULTS_ROOT


DEFAULT_OUTPUT_ROOT = (
    RESULTS_ROOT / "chapter3_pipeline"
)
OUT = DEFAULT_OUTPUT_ROOT
CORE_SCENARIOS = ("single", "staggered", "narrow")
SUPPLEMENTARY_SCENARIOS = ("gated",)
DEFAULT_SEEDS = 10

TRACKING_BUFFER_M = 0.18
PERCEPTION_BUFFER_M = 0.12
RISK_BASE_M = 0.12
PREDICTION_HORIZON_S = 3.0
RISK_HORIZON_S = PREDICTION_HORIZON_S
RISK_SCALE = 1.00
# Shared by every RRT-based controller for a fair comparison.  The 0.8--1.0
# m/s actions cover the real-data cruise regime, while 0.6 m/s provides the
# lower-speed manoeuvre needed near obstacles.  PARL candidates are still
# accepted only when their full thrust sequence stays in the learned domain.
CONTROL_CRUISE_SPEEDS_MPS = (0.60, 0.80, 1.00)
CONTROL_TRANSITION_SPEEDS_MPS = (0.35, 0.50, 0.60, 0.80)
CONTROL_MANEUVER_SPEEDS_MPS = (0.20, 0.35, 0.50, 0.60)
CONTROL_TRANSITION_CLEARANCE_M = 2.00
CONTROL_MANEUVER_CLEARANCE_M = 1.20
CONTROL_TRANSITION_HEADING_ERROR_RAD = 0.35
CONTROL_MANEUVER_HEADING_ERROR_RAD = 0.70
CONTROL_HORIZON_STEPS = int(round(PREDICTION_HORIZON_S / bench.DT))
LIDAR_UPDATE_STEPS = bench.REPLAN_STEPS
CONTROL_UPDATE_STEPS = bench.REPLAN_STEPS
SAFETY_UPDATE_STEPS = 1
REPLAN_COOLDOWN_STEPS = 10
REPLAN_ATTEMPTS_PER_EVENT = 2
REPLAN_RECOVERY_SPEED_MPS = 0.16
TRACKING_REPLAN_ERROR_M = 0.65
SAFETY_STOP_CLEARANCE_M = 0.30
SAFETY_SLOW_CLEARANCE_M = 0.65
SAFETY_LIMIT_SPEED_MPS = 0.16
SAFETY_STOP_MAX_YAW_RATE_RPS = 0.05
SAFETY_SLOW_MAX_YAW_RATE_RPS = 0.10
SAFETY_TOTAL_THRUST_CAP_N = 1.25
TERMINAL_TOTAL_THRUST_CAP_N = 1.50
# The slow threshold is increased with measured speed so that the shared
# safety layer starts decelerating before the remaining distance is smaller
# than the vessel's estimated stopping distance.
SAFETY_BRAKING_DECEL_MPS2 = 0.18
SAFETY_REACTION_TIME_S = 0.20
SAFETY_BRAKING_BUFFER_M = 0.15
MAPPED_SAFETY_REACTION_TIME_S = LIDAR_UPDATE_STEPS * bench.DT
MAPPED_SAFETY_MAX_YAW_RATE_RPS = bench.MAX_W

if CONTROL_HORIZON_STEPS > MODEL_STEPS:
    raise ValueError(
        f"control horizon requires {CONTROL_HORIZON_STEPS} model steps, "
        f"but the PARL model provides only {MODEL_STEPS}"
    )


def identified_plant_warnings(config_path):
    """Return traceability warnings without changing the frozen plant."""
    config = json.loads(Path(config_path).read_text())
    near_bounds = config.get("fit", {}).get("parameters_near_bounds", [])
    if not near_bounds:
        return []
    return [
        "identified plant has weakly identifiable parameters near fit "
        f"bounds: {', '.join(near_bounds)}; interpret it as a "
        "real-data-constrained grey-box environment, not a digital twin"
    ]


@dataclass
class Node:
    point: np.ndarray
    parent: int
    cost: float


@dataclass
class LidarConfig:
    range_m: float = 8.0
    field_of_view_deg: float = 270.0
    center_noise_m: float = 0.06
    radius_noise_m: float = 0.03
    rtk_noise_m: float = 0.03
    heading_noise_rad: float = 0.012
    miss_probability: float = 0.03


class SimulatedLidar:
    """Generate noisy world-frame obstacle detections via body-frame sensing."""

    def __init__(self, seed, config=None):
        self.config = config or LidarConfig()
        self.rng = np.random.default_rng(seed)
        self.position_errors = []

    def scan(self, state, obstacles):
        cfg = self.config
        measured_position = state[:2] + self.rng.normal(0.0, cfg.rtk_noise_m, 2)
        measured_heading = state[2] + self.rng.normal(0.0, cfg.heading_noise_rad)
        cos_yaw, sin_yaw = math.cos(state[2]), math.sin(state[2])
        rotation_world_to_body = np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
        cos_meas, sin_meas = math.cos(measured_heading), math.sin(measured_heading)
        rotation_body_to_world = np.array([[cos_meas, -sin_meas], [sin_meas, cos_meas]])
        detections = []
        half_fov = math.radians(cfg.field_of_view_deg) / 2.0
        for ox, oy, radius in obstacles:
            center = np.array([ox, oy], dtype=float)
            relative_body = rotation_world_to_body @ (center-state[:2])
            bearing = math.atan2(relative_body[1], relative_body[0])
            surface_range = np.linalg.norm(relative_body)-radius
            if surface_range > cfg.range_m or abs(bearing) > half_fov:
                continue
            if self.rng.random() < cfg.miss_probability:
                continue
            measured_body = relative_body + self.rng.normal(0.0, cfg.center_noise_m, 2)
            measured_center = measured_position + rotation_body_to_world @ measured_body
            measured_radius = max(0.08, radius+self.rng.normal(0.0, cfg.radius_noise_m))
            detections.append((measured_center[0], measured_center[1], measured_radius))
            self.position_errors.append(float(np.linalg.norm(measured_center-center)))
        return detections


class StaticObstacleMap:
    """Fuse repeated lidar detections into persistent static obstacle tracks."""

    def __init__(self, initial_obstacles=(), association_distance=1.2,
                 update_gain=0.35, center_change_m=0.08,
                 radius_change_m=0.02):
        self.association_distance = association_distance
        self.update_gain = update_gain
        self.center_change_m = center_change_m
        self.radius_change_m = radius_change_m
        self.tracks = [np.asarray(item, dtype=float) for item in initial_obstacles]

    @property
    def obstacles(self):
        return [(float(t[0]), float(t[1]), float(t[2])) for t in self.tracks]

    def update(self, detections):
        changed = False
        for detection in detections:
            value = np.asarray(detection, dtype=float)
            if not self.tracks:
                self.tracks.append(value)
                changed = True
                continue
            distances = [np.linalg.norm(track[:2]-value[:2]) for track in self.tracks]
            index = int(np.argmin(distances))
            if distances[index] > self.association_distance:
                self.tracks.append(value)
                changed = True
                continue
            previous = self.tracks[index].copy()
            updated = previous.copy()
            updated[:2] += self.update_gain*(value[:2]-previous[:2])
            # Never shrink a static obstacle from noisy radius estimates. The
            # separate perception buffer covers center uncertainty, while the
            # maximum observed radius prevents an initially small estimate
            # from making later plans optimistic.
            updated[2] = max(previous[2], value[2])
            self.tracks[index] = updated
            center_change = np.linalg.norm(updated[:2]-previous[:2])
            radius_change = updated[2]-previous[2]
            if (
                center_change > self.center_change_m
                or radius_change > self.radius_change_m
            ):
                changed = True
        return changed


class RiskAwareRRTStar:
    def __init__(self, iterations=1200, step=1.0, neighbor=2.5, seed=0,
                 risk_margin=0.18):
        self.iterations = iterations
        self.step = step
        self.neighbor = neighbor
        self.rng = np.random.default_rng(seed)
        self.risk_margin = risk_margin
        self.escape_edge_count = 0

    def _bounds(self, scenario):
        if scenario.y_bounds is not None:
            ymin, ymax = scenario.y_bounds
        else:
            ys = [scenario.start[1], scenario.goal[1]] + [o[1] for o in scenario.obstacles]
            ymin, ymax = min(ys)-4.0, max(ys)+4.0
        return (-1.0, scenario.goal[0]+1.5, ymin, ymax)

    def _free(self, point, scenario):
        margin = bench.SHIP_RADIUS + self.risk_margin
        if scenario.y_bounds is not None:
            if point[1] < scenario.y_bounds[0]+margin or point[1] > scenario.y_bounds[1]-margin:
                return False
        return all(np.linalg.norm(point-np.array([x, y])) >= radius+margin
                   for x, y, radius in scenario.obstacles)

    def _edge_free(self, a, b, scenario):
        distance = np.linalg.norm(b-a)
        count = max(2, int(math.ceil(distance/0.12))+1)
        points = np.linspace(a, b, count)
        if all(self._free(point, scenario) for point in points):
            return True

        # A moving vessel can be collision-free yet already lie inside the
        # planner's inflated safety margin. Rejecting the root point would
        # trap RRT* and make every recovery attempt impossible. In that case
        # permit only an escape edge whose physical clearance never becomes
        # negative and increases monotonically until the full margin is
        # recovered. Edges from a safe point back into the margin stay
        # forbidden.
        clearances = np.asarray([
            bench.clearance(point, scenario.obstacles, scenario.y_bounds)
            for point in points
        ])
        if clearances[0] >= self.risk_margin or np.any(clearances < 0.0):
            return False
        below_margin = clearances < self.risk_margin
        last_inside = int(np.flatnonzero(below_margin)[-1])
        escape_clearances = clearances[:last_inside + 1]
        if np.any(np.diff(escape_clearances) < -1e-6):
            return False
        if clearances[-1] <= clearances[0] + 1e-6:
            return False
        self.escape_edge_count += 1
        return True

    def plan(self, scenario):
        start = scenario.start[:2].copy()
        goal = scenario.goal.copy()
        bounds = self._bounds(scenario)
        nodes = [Node(start, -1, 0.0)]
        best_goal_parent = None
        best_goal_cost = math.inf
        for _ in range(self.iterations):
            if self.rng.random() < 0.16:
                sample = goal
            else:
                sample = np.array([
                    self.rng.uniform(bounds[0], bounds[1]),
                    self.rng.uniform(bounds[2], bounds[3]),
                ])
            points = np.asarray([node.point for node in nodes])
            nearest = int(np.argmin(np.linalg.norm(points-sample, axis=1)))
            direction = sample-nodes[nearest].point
            norm = np.linalg.norm(direction)
            if norm < 1e-9:
                continue
            new_point = nodes[nearest].point + direction/norm*min(self.step, norm)
            if not self._edge_free(nodes[nearest].point, new_point, scenario):
                continue
            distances = np.linalg.norm(points-new_point, axis=1)
            near = np.where(distances <= self.neighbor)[0].tolist()
            parent = nearest
            cost = nodes[nearest].cost + np.linalg.norm(new_point-nodes[nearest].point)
            for index in near:
                candidate = nodes[index].cost + np.linalg.norm(new_point-nodes[index].point)
                if candidate < cost and self._edge_free(nodes[index].point, new_point, scenario):
                    parent, cost = index, candidate
            nodes.append(Node(new_point, parent, cost))
            new_index = len(nodes)-1
            for index in near:
                candidate = cost + np.linalg.norm(nodes[index].point-new_point)
                if candidate+1e-9 < nodes[index].cost and self._edge_free(new_point, nodes[index].point, scenario):
                    delta = candidate-nodes[index].cost
                    nodes[index].parent = new_index
                    nodes[index].cost = candidate
                    # Keep all descendant costs consistent after RRT* rewiring.
                    frontier = [index]
                    while frontier:
                        ancestor = frontier.pop()
                        for child, node in enumerate(nodes):
                            if node.parent == ancestor:
                                node.cost += delta
                                frontier.append(child)
            goal_cost = cost + np.linalg.norm(goal-new_point)
            if (np.linalg.norm(new_point-goal) <= self.step
                    and goal_cost < best_goal_cost
                    and self._edge_free(new_point, goal, scenario)):
                best_goal_parent = new_index
                best_goal_cost = goal_cost
        if best_goal_parent is None:
            candidates = [i for i, node in enumerate(nodes) if self._edge_free(node.point, goal, scenario)]
            if not candidates:
                raise RuntimeError(f"RRT* failed in scenario {scenario.name}")
            best_goal_parent = min(
                candidates,
                key=lambda i: nodes[i].cost + np.linalg.norm(nodes[i].point-goal),
            )
            best_goal_cost = (
                nodes[best_goal_parent].cost
                + np.linalg.norm(nodes[best_goal_parent].point-goal)
            )
        nodes.append(Node(goal.copy(), best_goal_parent, best_goal_cost))
        goal_index = len(nodes)-1
        path = []
        cursor = goal_index
        while cursor >= 0:
            path.append(nodes[cursor].point)
            cursor = nodes[cursor].parent
        return np.asarray(path[::-1]), nodes


def _densify_polyline(path, spacing=0.12):
    output = [path[0]]
    for start, end in zip(path[:-1], path[1:]):
        distance = np.linalg.norm(end-start)
        count = max(2, int(math.ceil(distance/spacing))+1)
        output.extend(np.linspace(start, end, count)[1:])
    return np.asarray(output)


def smooth_path(path, scenario, safety_margin, spacing=0.12):
    if len(path) < 4:
        return _densify_polyline(path, spacing)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1e-6]
    path, distance = path[keep], distance[keep]
    degree = min(3, len(path)-1)
    samples = max(2, int(math.ceil(distance[-1]/spacing))+1)
    for smoothing in (0.03*len(path), 0.0):
        tck, _ = splprep(
            path.T, u=distance/distance[-1], s=smoothing, k=degree
        )
        candidate = np.column_stack(
            splev(np.linspace(0.0, 1.0, samples), tck)
        )
        if all(
            bench.clearance(point, scenario.obstacles, scenario.y_bounds)
            >= safety_margin for point in candidate
        ):
            return candidate
    # A polyline preserves the collision-free RRT* edges when a spline cuts a
    # corner. It remains a valid reference and avoids claiming unsafe smoothing.
    return _densify_polyline(path, spacing)


def planning_scene(scenario, state, obstacles):
    """Build a planner-facing scene from the selected obstacle source."""
    return bench.Scenario(
        scenario.name,
        state.copy(),
        scenario.goal.copy(),
        list(obstacles),
        current=scenario.current,
        y_bounds=scenario.y_bounds,
        waypoints=scenario.waypoints,
        known_obstacle_indices=scenario.known_obstacle_indices,
    )


def obstacle_sources(scenario, map_mode):
    """Return the initial persistent map and obstacles visible to lidar."""
    if map_mode == "known":
        return list(scenario.obstacles), []
    if map_mode == "lidar":
        return [], list(scenario.obstacles)
    if map_mode == "mixed":
        known = set(scenario.known_obstacle_indices)
        return (
            [item for index, item in enumerate(scenario.obstacles) if index in known],
            [item for index, item in enumerate(scenario.obstacles) if index not in known],
        )
    raise ValueError(f"unsupported map mode: {map_mode}")


def map_prefix(map_mode):
    return {"known": "KnownMap", "lidar": "LidarMap", "mixed": "MixedMap"}[map_mode]


def reference_tracking_error(reference, state):
    """Distance from the vessel to the nearest point on its reference path."""
    if reference is None or not len(reference):
        return np.inf
    return float(np.min(np.linalg.norm(reference-state[:2], axis=1)))


def remaining_path_is_safe(reference, state, scene, safety_margin):
    if reference is None or not len(reference):
        return False
    start = int(np.argmin(np.linalg.norm(reference-state[:2], axis=1)))
    connection = np.linspace(
        state[:2], reference[start],
        max(2, int(math.ceil(
            np.linalg.norm(reference[start]-state[:2]) / 0.12
        )) + 1),
    )
    return all(
        bench.clearance(point, scene.obstacles, scene.y_bounds) >= safety_margin
        for point in connection
    ) and all(
        bench.clearance(point, scene.obstacles, scene.y_bounds) >= safety_margin
        for point in reference[start::2]
    )


def planning_delay_steps(elapsed_s, map_mode):
    """Convert planner wall time to simulated latency for online maps."""
    if map_mode == "known":
        return 0
    return max(1, int(math.ceil(max(0.0, elapsed_s) / bench.DT)))


def guard_target_while_replanning(target, replan_pending, path_safe):
    """Limit motion while an online replacement path is being computed."""
    requested = (float(target[0]), float(target[1]))
    if not replan_pending:
        return requested, "inactive"
    if path_safe:
        return (
            min(requested[0], REPLAN_RECOVERY_SPEED_MPS),
            requested[1],
        ), "reuse"
    return (0.0, 0.0), "hold"


def safe_mean(values):
    return float(np.mean(values)) if len(values) else np.nan


def safe_quantile(values, probability):
    return float(np.quantile(values, probability)) if len(values) else np.nan


def deadline_statistics(milliseconds, deadline_s):
    """Return deterministic deadline counts for exported timing evidence."""
    samples = np.asarray(milliseconds, dtype=float)
    if samples.size == 0:
        return 0, np.nan
    misses = int(np.count_nonzero(samples > float(deadline_s) * 1000.0))
    return misses, misses / int(samples.size)


def safety_episode_increment(previous_event, current_event):
    """Count a new safety episode only when its discrete state starts."""
    return int(current_event in ("slow", "stop") and current_event != previous_event)


def failure_label(success, collision, failure_reason=""):
    """Return an explicit terminal label for exported run metrics."""
    if success:
        return ""
    if collision:
        return "collision"
    return str(failure_reason or "timeout")


def safety_braking_distance(state, reaction_time_s=SAFETY_REACTION_TIME_S):
    """Conservative stopping distance from the measured horizontal speed."""
    speed = float(np.linalg.norm(np.asarray(state[3:5], dtype=float)))
    return (
        speed * reaction_time_s
        + speed * speed / (2.0 * SAFETY_BRAKING_DECEL_MPS2)
        + SAFETY_BRAKING_BUFFER_M
    )


def apply_safety_supervisor(
    target, state, obstacles, y_bounds, enabled=True,
    clearance_buffer_m=0.0,
    reaction_time_s=SAFETY_REACTION_TIME_S,
    slow_max_yaw_rate_rps=SAFETY_SLOW_MAX_YAW_RATE_RPS,
    stop_max_yaw_rate_rps=SAFETY_STOP_MAX_YAW_RATE_RPS,
):
    """Apply the shared last-resort safety layer used by every method."""
    requested = (float(target[0]), float(target[1]))
    measured_clearance = (
        bench.clearance(state[:2], obstacles, y_bounds)
        - max(0.0, float(clearance_buffer_m))
    )
    if not enabled:
        return requested, measured_clearance, "disabled", False
    dynamic_slow_clearance = max(
        SAFETY_SLOW_CLEARANCE_M,
        safety_braking_distance(state, reaction_time_s),
    )
    if measured_clearance < SAFETY_STOP_CLEARANCE_M:
        command = (0.0, float(np.clip(
            requested[1],
            -stop_max_yaw_rate_rps,
            stop_max_yaw_rate_rps,
        )))
        event = "stop"
    elif measured_clearance < dynamic_slow_clearance:
        command = (
            min(requested[0], SAFETY_LIMIT_SPEED_MPS),
            float(np.clip(
                requested[1],
                -slow_max_yaw_rate_rps,
                slow_max_yaw_rate_rps,
            )),
        )
        event = "slow"
    else:
        command = requested
        event = "pass"
    overridden = not np.allclose(command, requested, atol=1e-12)
    return command, measured_clearance, event, overridden


def control_candidate_speeds(local_clearance, heading_error):
    """Shared adaptive speed lattice for all RRT tracking controllers."""
    if (
        local_clearance < CONTROL_MANEUVER_CLEARANCE_M
        or abs(heading_error) > CONTROL_MANEUVER_HEADING_ERROR_RAD
    ):
        return CONTROL_MANEUVER_SPEEDS_MPS
    if (
        local_clearance < CONTROL_TRANSITION_CLEARANCE_M
        or abs(heading_error) > CONTROL_TRANSITION_HEADING_ERROR_RAD
    ):
        return CONTROL_TRANSITION_SPEEDS_MPS
    return CONTROL_CRUISE_SPEEDS_MPS


class PrimitiveMPC:
    WEIGHTS = {
        "terminal": 0.45,
        "heading": 0.65,
        "safety": 1.20,
        "turn_effort": 0.08,
        "speed_effort": 0.02,
        "collision": 1.0e4,
    }

    def __init__(self, ensemble, predictor="parl", horizon=CONTROL_HORIZON_STEPS):
        self.ensemble = ensemble
        self.predictor = predictor
        self.horizon = horizon
        self.parl_calls = 0
        self.history_samples = 0
        self.history_ood_samples = 0
        self.candidate_samples = 0
        self.candidate_ood_samples = 0
        self.candidate_actions = 0
        self.candidate_physics_fallback_actions = 0
        self.no_valid_parl_action_updates = 0
        self.selected_action_ood_updates = 0

    def _rollout(
        self, state, history, action, applied_action, low_level_state=None
    ):
        if self.predictor == "parl":
            return self.ensemble.predict(
                history, state, action, self.horizon,
                initial_action=applied_action,
                low_level_state=low_level_state,
            )[0]
        predicted = state.copy()
        applied = tuple(applied_action)
        low_level = bench.VelocityPIController.from_snapshot(low_level_state)
        trajectory = []
        for _ in range(self.horizon):
            applied = bench.limit_action(applied, action)
            left, right = low_level.command(predicted, *applied)
            predicted = bench.dynamics_step(
                predicted, left, right, bench.NOMINAL, bench.DT
            )
            trajectory.append(predicted.copy())
        return np.asarray(trajectory)

    @staticmethod
    def nearest_index(reference, point, start=0):
        subset = reference[start:]
        return start+int(np.argmin(np.linalg.norm(subset-point, axis=1)))

    def command(
        self, state, history, reference, progress, scenario, risk_profile,
        applied_action, low_level_state=None,
    ):
        progress = self.nearest_index(reference, state[:2], progress)
        lookahead = min(progress+12, len(reference)-1)
        target_vector = reference[lookahead]-state[:2]
        desired_heading = math.atan2(target_vector[1], target_vector[0])
        heading_error = bench.wrap(desired_heading-state[2])
        nominal_w = float(np.clip(1.4*heading_error, -bench.MAX_W, bench.MAX_W))
        local_clearance = bench.clearance(
            state[:2], scenario.obstacles, scenario.y_bounds
        )
        speeds = control_candidate_speeds(local_clearance, heading_error)
        turns = np.unique(np.clip(
            [nominal_w-0.12, nominal_w-0.06, nominal_w,
             nominal_w+0.06, nominal_w+0.12],
            -bench.MAX_W, bench.MAX_W,
        ))
        actions = [(float(v), float(w)) for v in speeds for w in turns]
        if self.predictor == "parl":
            history_stats = self.ensemble.thrust_domain_stats(history)
            self.history_samples += history_stats["samples"]
            self.history_ood_samples += history_stats["ood_samples"]
            predicted = self.ensemble.predict_batch(
                history, state, actions, self.horizon,
                initial_action=applied_action,
                low_level_state=low_level_state,
            )
            candidate_stats = self.ensemble.last_control_domain_stats
            self.candidate_samples += candidate_stats["samples"]
            self.candidate_ood_samples += candidate_stats["ood_samples"]
            valid_actions = self.ensemble.last_action_in_domain
            self.candidate_actions += len(actions)
            self.candidate_physics_fallback_actions += int(
                (~valid_actions).sum()
            )
            predicted = np.asarray(predicted)
            if np.any(valid_actions):
                eligible = valid_actions
                self.parl_calls += 1
            else:
                # No candidate lies inside the learned model domain. Keep the
                # vessel controllable with the physics fallback, but never
                # present that update as a PARL decision.
                eligible = np.ones(len(actions), dtype=bool)
                self.no_valid_parl_action_updates += 1
        else:
            predicted = [
                self._rollout(
                    state, history, action, applied_action, low_level_state
                )
                for action in actions
            ]
            eligible = np.ones(len(actions), dtype=bool)
        best = None
        best_index = None
        for action_index, (action, trajectory) in enumerate(zip(actions, predicted)):
            if not eligible[action_index]:
                continue
            indices = []
            cursor = progress
            for point in trajectory[:, :2]:
                cursor = self.nearest_index(reference, point, cursor)
                indices.append(cursor)
            targets = reference[np.asarray(indices)]
            tracking = np.mean(np.sum((trajectory[:, :2]-targets)**2, axis=1))
            terminal = np.linalg.norm(trajectory[-1, :2]-reference[min(progress+18, len(reference)-1)])
            final_heading = math.atan2(
                reference[min(indices[-1]+5, len(reference)-1), 1]-trajectory[-1, 1],
                reference[min(indices[-1]+5, len(reference)-1), 0]-trajectory[-1, 0],
            )
            heading_cost = abs(bench.wrap(final_heading-trajectory[-1, 2]))
            clearances = np.asarray([
                bench.clearance(p[:2], scenario.obstacles, scenario.y_bounds)
                for p in trajectory
            ])
            margins = np.broadcast_to(risk_profile, clearances.shape)
            risk_clearance = clearances - margins
            collision = (
                self.WEIGHTS["collision"]
                if np.any(risk_clearance < 0.0) else 0.0
            )
            safety = self.WEIGHTS["safety"] / max(
                float(np.min(risk_clearance)), 0.04
            )
            effort = (self.WEIGHTS["turn_effort"]*action[1]**2
                      + self.WEIGHTS["speed_effort"]
                      * (bench.CRUISE_V-action[0])**2)
            score = (
                tracking + self.WEIGHTS["terminal"]*terminal
                + self.WEIGHTS["heading"]*heading_cost
                + safety + effort + collision
            )
            if best is None or score < best[0]:
                best = (score, action)
                best_index = action_index
        if best is None:
            raise RuntimeError("controller has no eligible control candidate")
        if (self.predictor == "parl" and best_index is not None
                and not valid_actions[best_index]):
            self.selected_action_ood_updates += 1
        return best[1], progress


class GeometricRRTTracker(PrimitiveMPC):
    """Track the RRT* reference without a physics or learned rollout model."""

    def __init__(self):
        super().__init__(ensemble=None, predictor="geometry", horizon=0)

    def command(
        self, state, history, reference, progress, scenario, risk_profile,
        applied_action, low_level_state=None,
    ):
        del history, risk_profile, applied_action, low_level_state
        progress = self.nearest_index(reference, state[:2], progress)
        lookahead = min(progress + 12, len(reference) - 1)
        target_vector = reference[lookahead] - state[:2]
        desired_heading = math.atan2(target_vector[1], target_vector[0])
        heading_error = bench.wrap(desired_heading - state[2])
        local_clearance = bench.clearance(
            state[:2], scenario.obstacles, scenario.y_bounds
        )
        speeds = control_candidate_speeds(local_clearance, heading_error)
        target_speed = float(max(speeds))
        target_yaw_rate = float(np.clip(
            1.4 * heading_error, -bench.MAX_W, bench.MAX_W
        ))
        return (target_speed, target_yaw_rate), progress


def simulate(
    scenario,
    seed,
    planner_margin,
    predictor,
    ensemble,
    rrt_iterations=1200,
    event_replanning=True,
    algorithm_name=None,
    risk_scale=np.nan,
    map_mode="known",
    safety_supervisor=True,
    execution_plant="identified",
    plant_config=None,
):
    if map_mode not in ("known", "lidar", "mixed"):
        raise ValueError(f"unsupported map mode: {map_mode}")
    tracking_buffer = TRACKING_BUFFER_M
    perception_buffer = 0.0 if map_mode == "known" else PERCEPTION_BUFFER_M
    safety_reaction_time = (
        SAFETY_REACTION_TIME_S
        if map_mode == "known" else MAPPED_SAFETY_REACTION_TIME_S
    )
    safety_slow_yaw_limit = (
        SAFETY_SLOW_MAX_YAW_RATE_RPS
        if map_mode == "known" else MAPPED_SAFETY_MAX_YAW_RATE_RPS
    )
    safety_stop_yaw_limit = (
        SAFETY_STOP_MAX_YAW_RATE_RPS
        if map_mode == "known" else MAPPED_SAFETY_MAX_YAW_RATE_RPS
    )
    effective_margin = planner_margin + tracking_buffer + perception_buffer
    local_risk_profile = np.full(
        CONTROL_HORIZON_STEPS,
        RISK_BASE_M + tracking_buffer + perception_buffer,
    )
    if predictor == "parl" and np.isfinite(risk_scale) and risk_scale > 0.0:
        local_risk_profile += (
            risk_scale * ensemble.calibrated_radii(CONTROL_HORIZON_STEPS)
        )
    controller = (
        GeometricRRTTracker()
        if predictor == "geometry"
        else PrimitiveMPC(ensemble, predictor=predictor)
    )
    bootstrap_controller = PrimitiveMPC(ensemble, predictor="physics")
    state = scenario.start.copy()
    plant = bench.create_execution_plant(
        seed, mode=execution_plant, config_path=plant_config
    )
    lidar = SimulatedLidar(seed+7001)
    initial_obstacles, sensed_obstacles = obstacle_sources(scenario, map_mode)
    obstacle_map = StaticObstacleMap(initial_obstacles)
    history = ParlEnsemble.empty_history()
    trajectory = [state.copy()]
    applied = (0.0, 0.0)
    low_level = bench.VelocityPIController()
    target = (0.0, 0.0)
    terminal_controller = bench.TerminalApproachController()
    progress = 0
    energies = []
    control_times = []
    planning_times = []
    reference = None
    raw_path = np.empty((0, 2))
    nodes = []
    replan_points = []
    replan_count = 0
    replan_attempt_count = 0
    initial_plan_count = 0
    obstacle_replan_count = 0
    tracking_replan_count = 0
    tracking_replan_requests = 0
    failed_replans = 0
    safe_path_reuse_updates = 0
    unsafe_path_hold_updates = 0
    escape_edge_count = 0
    emergency_stops = 0
    safety_slow_events = 0
    safety_override_events = 0
    safety_stop_episodes = 0
    safety_slow_episodes = 0
    safety_override_episodes = 0
    previous_safety_event = "pass"
    previous_safety_override = False
    bootstrap_control_updates = 0
    terminal_guidance_updates = 0
    parl_activation_step = None
    executed_thrust_samples = 0
    executed_thrust_ood_samples = 0
    parl_active_thrust_samples = 0
    parl_active_thrust_ood_samples = 0
    parl_valid_execution_steps = 0
    parl_low_thrust_fallback_steps = 0
    parl_override_fallback_steps = 0
    executed_zero_thrust_values = 0
    clearance_history = []
    trace_rows = []
    replan_steps = []
    detection_points = []
    first_detection_step = None
    first_detection_distance = np.nan
    map_update_count = 0
    detection_to_replan_latencies = []
    pending_map_change_step = None
    last_replan_attempt_step = -1000
    replan_pending = False
    recovery_path_safe = False
    collision = False
    success = False
    failure_reason = ""
    tracking_error = np.inf
    active_thrust_cap = None
    entered_goal_position_tolerance = False
    parl_active_command = False
    pending_plan = None
    stale_plan_count = 0
    planning_wait_updates = 0
    planning_obstacles = obstacle_map.obstacles
    scene = planning_scene(scenario, state, planning_obstacles)
    for step in range(int(bench.MAX_TIME/bench.DT)):
        planner_target = (float(target[0]), float(target[1]))
        control_due = step % CONTROL_UPDATE_STEPS == 0
        lidar_due = (
            map_mode != "known" and step % LIDAR_UPDATE_STEPS == 0
        )
        map_changed = False
        if lidar_due:
            detections = lidar.scan(state, sensed_obstacles)
            map_changed = obstacle_map.update(detections)
            planning_obstacles = obstacle_map.obstacles
            if detections and first_detection_step is None:
                first_detection_step = step
                first_detection_distance = min(
                    max(
                        0.0,
                        np.linalg.norm(state[:2]-np.asarray(item[:2]))-item[2],
                    )
                    for item in sensed_obstacles
                )
            if map_changed:
                map_update_count += 1
                if pending_map_change_step is None:
                    pending_map_change_step = step
                detection_points.append(state[:2].copy())
        if lidar_due or control_due:
            scene = planning_scene(scenario, state, planning_obstacles)

        plan_activated = False
        if pending_plan is not None and step >= pending_plan["ready_step"]:
            candidate_reference = pending_plan["reference"]
            if remaining_path_is_safe(
                candidate_reference, state, scene, effective_margin
            ):
                raw_path = pending_plan["raw_path"]
                reference = candidate_reference
                nodes = pending_plan["nodes"]
                progress = 0
                failure_reason = ""
                replan_pending = False
                recovery_path_safe = False
                replan_count += 1
                reason = pending_plan["reason"]
                if reason == "initial":
                    initial_plan_count += 1
                elif reason == "obstacle":
                    obstacle_replan_count += 1
                    detected_step = pending_plan.get("map_change_step")
                    if detected_step is not None:
                        detection_to_replan_latencies.append(
                            (step-detected_step)*bench.DT
                        )
                    pending_map_change_step = None
                elif reason == "tracking":
                    tracking_replan_count += 1
                replan_points.append(state[:2].copy())
                replan_steps.append(step)
                plan_activated = True
                control_due = True
            else:
                stale_plan_count += 1
                failed_replans += 1
                failure_reason = "stale_plan_after_compute_delay"
                replan_pending = True
            pending_plan = None

        planning_check_due = (
            control_due or lidar_due or reference is None or replan_pending
        )
        if planning_check_due:
            path_safe = remaining_path_is_safe(
                reference, state, scene, effective_margin
            )
            tracking_error = reference_tracking_error(reference, state)
            tracking_deviation = bool(
                control_due and reference is not None
                and tracking_error > TRACKING_REPLAN_ERROR_M
            )
            if tracking_deviation:
                tracking_replan_requests += 1
            if replan_pending:
                recovery_path_safe = bool(reference is not None and path_safe)
            needs_plan = (
                reference is None or replan_pending
                or not path_safe or tracking_deviation
            )
            cooldown_ready = (
                replan_attempt_count == 0
                or step-last_replan_attempt_step >= REPLAN_COOLDOWN_STEPS
            )
            should_replan = pending_plan is None and cooldown_ready and (
                reference is None
                or (event_replanning and needs_plan)
            )
            if should_replan:
                is_initial_plan = reference is None
                is_tracking_replan = tracking_deviation and not is_initial_plan
                plan_reason = (
                    "initial" if is_initial_plan else
                    "tracking" if is_tracking_replan else "obstacle"
                )
                last_replan_attempt_step = step
                plan_succeeded = False
                for _ in range(REPLAN_ATTEMPTS_PER_EVENT):
                    started = time.perf_counter()
                    rrt = RiskAwareRRTStar(
                        rrt_iterations,
                        seed=seed*1009+replan_attempt_count*37,
                        risk_margin=effective_margin,
                    )
                    replan_attempt_count += 1
                    try:
                        candidate_path, candidate_nodes = rrt.plan(scene)
                        candidate_reference = smooth_path(
                            candidate_path, scene, effective_margin
                        )
                        elapsed_s = time.perf_counter()-started
                        planning_times.append(elapsed_s*1000.0)
                        delay_steps = planning_delay_steps(
                            elapsed_s, map_mode
                        )
                        pending_plan = {
                            "raw_path": candidate_path,
                            "reference": candidate_reference,
                            "nodes": candidate_nodes,
                            "ready_step": step+delay_steps,
                            "reason": plan_reason,
                            "map_change_step": pending_map_change_step,
                        }
                        replan_pending = delay_steps > 0
                        recovery_path_safe = bool(
                            reference is not None and path_safe
                        )
                        plan_succeeded = True
                    except RuntimeError as error:
                        failed_replans += 1
                        failure_reason = str(error)
                    escape_edge_count += rrt.escape_edge_count
                    if not plan_succeeded:
                        planning_times.append(
                            (time.perf_counter()-started)*1000.0
                        )
                    if plan_succeeded:
                        break
                if plan_succeeded and pending_plan["ready_step"] == step:
                    raw_path = pending_plan["raw_path"]
                    reference = pending_plan["reference"]
                    nodes = pending_plan["nodes"]
                    progress = 0
                    failure_reason = ""
                    replan_pending = False
                    recovery_path_safe = False
                    replan_count += 1
                    if plan_reason == "initial":
                        initial_plan_count += 1
                    elif plan_reason == "obstacle":
                        obstacle_replan_count += 1
                        if pending_map_change_step is not None:
                            detection_to_replan_latencies.append(
                                (step-pending_map_change_step)*bench.DT
                                + planning_times[-1]/1000.0
                            )
                        pending_map_change_step = None
                    elif plan_reason == "tracking":
                        tracking_replan_count += 1
                    replan_points.append(state[:2].copy())
                    replan_steps.append(step)
                    pending_plan = None
                    plan_activated = True
                    control_due = True
                if not plan_succeeded:
                    if is_initial_plan:
                        failure_reason = "initial_plan_failure"
                    elif is_tracking_replan:
                        failure_reason = "tracking_replan_failure"
                    elif map_changed or not path_safe:
                        failure_reason = "obstacle_replan_failure"
                    replan_pending = event_replanning
                    # Keep following the old reference only when it remains
                    # collision-free under the newly updated map. Otherwise
                    # hold position until a later planning event succeeds.
                    recovery_path_safe = bool(
                        reference is not None and path_safe
                    )

        if pending_plan is not None:
            planning_wait_updates += 1
        if reference is None:
            target = (0.0, 0.0)
            parl_active_command = False
            if map_mode == "known" and pending_plan is None:
                failure_reason = failure_reason or "global_plan_unavailable"
                break

        if control_due and reference is not None:
            tick = time.perf_counter()
            history_stats = (
                ensemble.thrust_domain_stats(history)
                if predictor == "parl" and ensemble is not None
                else None
            )
            history_ready = (
                len(history) >= 10
                and history_stats is not None
                and history_stats["ood_samples"] == 0
            )
            active_controller = (
                controller
                if predictor != "parl" or history_ready
                else bootstrap_controller
            )
            parl_active_command = (
                active_controller is controller and predictor == "parl"
            )
            if predictor == "parl" and not history_ready:
                bootstrap_control_updates += 1
            elif predictor == "parl" and parl_activation_step is None:
                parl_activation_step = step
            target, progress = active_controller.command(
                state, history, reference, progress, scene,
                local_risk_profile, applied, low_level.snapshot(),
            )
            control_times.append((time.perf_counter()-tick)*1000.0)
            if np.linalg.norm(state[:2] - scenario.goal) < bench.GOAL_APPROACH_DISTANCE:
                target = terminal_controller.command(
                    state, scenario.goal, target, scenario.current
                )
                terminal_guidance_updates += 1
                if parl_active_command:
                    parl_active_command = False
                    parl_override_fallback_steps += 1
        target, replan_guard = guard_target_while_replanning(
            target, replan_pending, recovery_path_safe
        )
        if replan_guard == "reuse":
            safe_path_reuse_updates += 1
        elif replan_guard == "hold":
            unsafe_path_hold_updates += 1
        if replan_guard != "inactive":
            if parl_active_command:
                parl_active_command = False
                parl_override_fallback_steps += 1

        planner_target = (float(target[0]), float(target[1]))
        target, measured_clearance, safety_event, overridden = (
            apply_safety_supervisor(
                target, state, planning_obstacles, scenario.y_bounds,
                enabled=safety_supervisor,
                clearance_buffer_m=perception_buffer,
                reaction_time_s=safety_reaction_time,
                slow_max_yaw_rate_rps=safety_slow_yaw_limit,
                stop_max_yaw_rate_rps=safety_stop_yaw_limit,
            )
        )
        if safety_event == "stop":
            emergency_stops += 1
            safety_stop_episodes += safety_episode_increment(
                previous_safety_event, safety_event
            )
        elif safety_event == "slow":
            safety_slow_events += 1
            safety_slow_episodes += safety_episode_increment(
                previous_safety_event, safety_event
            )
        safety_override_events += int(overridden)
        safety_override_episodes += int(
            overridden and not previous_safety_override
        )
        previous_safety_event = safety_event
        previous_safety_override = bool(overridden)
        active_thrust_cap = None
        if terminal_controller.phase != "cruise":
            active_thrust_cap = TERMINAL_TOTAL_THRUST_CAP_N
        if safety_event in ("slow", "stop"):
            active_thrust_cap = (
                SAFETY_TOTAL_THRUST_CAP_N
                if active_thrust_cap is None
                else min(active_thrust_cap, SAFETY_TOTAL_THRUST_CAP_N)
            )
        if overridden and parl_active_command:
            parl_active_command = False
            parl_override_fallback_steps += 1
        applied = bench.limit_action(applied, target)
        left, right = low_level.command(
            state, *applied, total_thrust_cap=active_thrust_cap
        )
        parl_selected_for_step = parl_active_command
        actuator_thrust_ok = (
            bench.ACTUATOR_THRUST_MIN_N <= left <= bench.ACTUATOR_THRUST_MAX_N
            and bench.ACTUATOR_THRUST_MIN_N <= right <= bench.ACTUATOR_THRUST_MAX_N
        )
        if not actuator_thrust_ok:
            raise RuntimeError("allocated thrust violates actuator hard limits")
        executed_in_parl_domain = bool(
            ensemble is not None
            and ensemble.thrust_min <= left <= ensemble.thrust_max
            and ensemble.thrust_min <= right <= ensemble.thrust_max
        )
        if parl_active_command and not executed_in_parl_domain:
            # The final command can differ from the evaluated PARL primitive
            # because of action slew limits. Do not present that interval as
            # valid PARL operation; the out-of-domain sample also makes the
            # physics bootstrap controller take over at the next update.
            parl_active_command = False
            parl_low_thrust_fallback_steps += 1
        elif parl_active_command:
            parl_valid_execution_steps += 1
        state_before = state.copy()
        state = bench.execution_dynamics_step(
            plant, state, left, right, bench.DT, scenario.current
        )
        history = ParlEnsemble.append_history(history, state, left, right)
        executed_stats = (
            ensemble.thrust_domain_stats([[left, right, 0.0]])
            if ensemble is not None else None
        )
        if executed_stats is not None:
            executed_thrust_samples += executed_stats["samples"]
            executed_thrust_ood_samples += executed_stats["ood_samples"]
            if parl_selected_for_step:
                parl_active_thrust_samples += executed_stats["samples"]
                parl_active_thrust_ood_samples += executed_stats["ood_samples"]
        executed_zero_thrust_values += int(left == 0.0) + int(right == 0.0)
        trajectory.append(state.copy())
        clearance_history.append(
            bench.clearance(state[:2], scenario.obstacles, scenario.y_bounds)
        )
        trace_rows.append({
            "step": step,
            "time_s": (step + 1) * bench.DT,
            "x_before_m": float(state_before[0]),
            "y_before_m": float(state_before[1]),
            "yaw_before_rad": float(state_before[2]),
            "u_before_mps": float(state_before[3]),
            "v_before_mps": float(state_before[4]),
            "r_before_rps": float(state_before[5]),
            "planner_v_cmd_mps": float(planner_target[0]),
            "planner_w_cmd_rps": float(planner_target[1]),
            "applied_v_cmd_mps": float(applied[0]),
            "applied_w_cmd_rps": float(applied[1]),
            "thrust_left_n": float(left),
            "thrust_right_n": float(right),
            "thrust_total_n": float(left+right),
            "active_thrust_cap_n": (
                float(active_thrust_cap)
                if active_thrust_cap is not None else np.nan
            ),
            "surge_integral": float(low_level.surge_integral),
            "yaw_rate_integral": float(low_level.yaw_integral),
            "tracking_error_m": float(tracking_error),
            "parl_selected": int(parl_selected_for_step),
            "parl_valid_execution": int(parl_active_command),
            "safety_event": safety_event,
            "safety_overridden": int(overridden),
            "clearance_before_m": float(measured_clearance),
            "clearance_after_m": float(clearance_history[-1]),
            "replan_pending": int(replan_pending),
            "terminal_phase": terminal_controller.phase,
        })
        energies.append((left**2+right**2)*bench.DT)
        if bench.clearance(state[:2], scenario.obstacles, scenario.y_bounds) < 0.0:
            collision = True
            break
        if bench.goal_reached(state, scenario.goal):
            success = True
            break
        if np.linalg.norm(state[:2]-scenario.goal) <= bench.GOAL_TOLERANCE:
            entered_goal_position_tolerance = True
    trajectory = np.asarray(trajectory)
    if (
        not success and not collision and not failure_reason
        and entered_goal_position_tolerance
    ):
        failure_reason = "terminal_overshoot"
    failure_reason = failure_label(success, collision, failure_reason)
    length = float(np.linalg.norm(np.diff(trajectory[:, :2], axis=0), axis=1).sum())
    straight = float(np.linalg.norm(scenario.goal-scenario.start[:2]))
    clearances = [bench.clearance(p[:2], scenario.obstacles, scenario.y_bounds) for p in trajectory]
    prefix = map_prefix(map_mode)
    name = algorithm_name or (
        f"{prefix}-U-PARL-RRT*"
        if predictor == "parl" and planner_margin > 0.15
        else f"{prefix}-PARL-RRT*" if predictor == "parl"
        else f"{prefix}-RRT*" if predictor == "geometry"
        else f"{prefix}-Physics-RRT*"
    )
    mean_detection_error = (
        float(np.mean(lidar.position_errors)) if lidar.position_errors else np.nan
    )
    decision_deadline_s = CONTROL_UPDATE_STEPS * bench.DT
    planning_budget_s = LIDAR_UPDATE_STEPS * bench.DT
    control_deadline_misses, control_deadline_miss_fraction = (
        deadline_statistics(control_times, decision_deadline_s)
    )
    planning_budget_misses, planning_budget_miss_fraction = (
        deadline_statistics(planning_times, planning_budget_s)
    )
    metrics = {
        "algorithm": name, "scenario": scenario.name, "seed": seed,
        "success": int(success), "collision": int(collision),
        "timeout": int(failure_reason == "timeout"),
        "failure_reason": failure_reason,
        "spl": straight/max(length, straight) if success else 0.0,
        "min_clearance_m": min(clearances), "path_length_m": length,
        "travel_time_s": (len(trajectory)-1)*bench.DT,
        "energy_per_m": sum(energies)/max(length, 1e-9),
        "lidar_period_s": LIDAR_UPDATE_STEPS * bench.DT,
        "decision_period_s": CONTROL_UPDATE_STEPS * bench.DT,
        "safety_period_s": SAFETY_UPDATE_STEPS * bench.DT,
        "cruise_speed_mps": bench.CRUISE_V,
        "max_speed_mps": bench.MAX_V,
        "max_executed_speed_mps": float(
            np.max(np.linalg.norm(trajectory[:, 3:5], axis=1))
        ),
        "goal_distance_tolerance_m": bench.GOAL_TOLERANCE,
        "goal_speed_tolerance_mps": bench.GOAL_SPEED_TOLERANCE,
        "final_goal_distance_m": float(
            np.linalg.norm(trajectory[-1, :2] - scenario.goal)
        ),
        "final_horizontal_speed_mps": float(
            np.linalg.norm(trajectory[-1, 3:5])
        ),
        "global_planning_ms": float(np.sum(planning_times)),
        "mean_replan_ms": safe_mean(planning_times),
        "p95_replan_ms": safe_quantile(planning_times, 0.95),
        "mean_control_ms": safe_mean(control_times),
        "p95_control_ms": safe_quantile(control_times, 0.95),
        "decision_deadline_s": decision_deadline_s,
        "control_update_count": len(control_times),
        "control_deadline_miss_count": control_deadline_misses,
        "control_deadline_miss_fraction": control_deadline_miss_fraction,
        "planning_budget_s": planning_budget_s,
        "planning_attempt_count": len(planning_times),
        "planning_budget_miss_count": planning_budget_misses,
        "planning_budget_miss_fraction": planning_budget_miss_fraction,
        "rrt_nodes": len(nodes), "risk_margin_m": planner_margin,
        "total_extra_margin_m": effective_margin,
        "prediction_horizon_s": controller.horizon * bench.DT,
        "prediction_horizon_steps": controller.horizon,
        "risk_horizon_s": RISK_HORIZON_S,
        "local_risk_margin_start_m": float(local_risk_profile[0]),
        "local_risk_margin_end_m": float(local_risk_profile[-1]),
        "history_required_steps": 10,
        "parl_activation_time_s": (
            parl_activation_step * bench.DT
            if parl_activation_step is not None else np.nan
        ),
        "bootstrap_control_updates": bootstrap_control_updates,
        "terminal_guidance_updates": terminal_guidance_updates,
        "parl_prediction_calls": controller.parl_calls,
        "parl_no_valid_action_updates": controller.no_valid_parl_action_updates,
        "parl_selected_action_ood_updates": controller.selected_action_ood_updates,
        "parl_history_ood_fraction": (
            controller.history_ood_samples / controller.history_samples
            if controller.history_samples else np.nan
        ),
        "parl_candidate_ood_fraction": (
            controller.candidate_ood_samples / controller.candidate_samples
            if controller.candidate_samples else np.nan
        ),
        "parl_candidate_physics_fallback_fraction": (
            controller.candidate_physics_fallback_actions
            / controller.candidate_actions
            if controller.candidate_actions else np.nan
        ),
        "executed_thrust_ood_fraction": (
            executed_thrust_ood_samples / executed_thrust_samples
            if executed_thrust_samples else np.nan
        ),
        "executed_thrust_ood_while_parl_fraction": (
            parl_active_thrust_ood_samples / parl_active_thrust_samples
            if parl_active_thrust_samples else np.nan
        ),
        "executed_zero_thrust_value_fraction": (
            executed_zero_thrust_values / (2 * executed_thrust_samples)
            if executed_thrust_samples else np.nan
        ),
        "parl_valid_execution_steps": parl_valid_execution_steps,
        "parl_low_thrust_fallback_steps": parl_low_thrust_fallback_steps,
        "parl_override_fallback_steps": parl_override_fallback_steps,
        "actuator_thrust_min_n": bench.ACTUATOR_THRUST_MIN_N,
        "actuator_thrust_max_n": bench.ACTUATOR_THRUST_MAX_N,
        "training_thrust_min_n": (
            ensemble.thrust_min if ensemble is not None else np.nan
        ),
        "training_thrust_max_n": (
            ensemble.thrust_max if ensemble is not None else np.nan
        ),
        "risk_scale": risk_scale,
        "tracking_buffer_m": tracking_buffer,
        "perception_buffer_m": perception_buffer,
        "event_replanning": int(event_replanning),
        "safety_supervisor_enabled": int(safety_supervisor),
        "safety_stop_clearance_m": SAFETY_STOP_CLEARANCE_M,
        "safety_slow_clearance_m": SAFETY_SLOW_CLEARANCE_M,
        "safety_limit_speed_mps": SAFETY_LIMIT_SPEED_MPS,
        "safety_braking_decel_mps2": SAFETY_BRAKING_DECEL_MPS2,
        "safety_reaction_time_s": safety_reaction_time,
        "safety_clearance_buffer_m": perception_buffer,
        "safety_slow_max_yaw_rate_rps": safety_slow_yaw_limit,
        "safety_stop_max_yaw_rate_rps": safety_stop_yaw_limit,
        "safety_braking_buffer_m": SAFETY_BRAKING_BUFFER_M,
        "safety_slow_events": safety_slow_events,
        "safety_override_events": safety_override_events,
        "safety_stop_episode_count": safety_stop_episodes,
        "safety_slow_episode_count": safety_slow_episodes,
        "safety_override_episode_count": safety_override_episodes,
        "safety_stop_duration_s": emergency_stops * bench.DT,
        "safety_slow_duration_s": safety_slow_events * bench.DT,
        "safety_override_duration_s": safety_override_events * bench.DT,
        "map_mode": map_mode,
        "execution_plant": execution_plant,
        "replan_count": replan_count,
        "replan_attempt_count": replan_attempt_count,
        "initial_plan_count": initial_plan_count,
        "obstacle_replan_count": obstacle_replan_count,
        "tracking_replan_count": tracking_replan_count,
        "tracking_replan_requests": tracking_replan_requests,
        "tracking_replan_error_m": TRACKING_REPLAN_ERROR_M,
        "map_update_count": map_update_count,
        "first_detection_time_s": (
            first_detection_step*bench.DT if first_detection_step is not None else np.nan
        ),
        "first_detection_distance_m": first_detection_distance,
        "mean_detection_to_replan_latency_s": safe_mean(
            detection_to_replan_latencies
        ),
        "failed_replans": failed_replans,
        "safe_path_reuse_updates": safe_path_reuse_updates,
        "unsafe_path_hold_updates": unsafe_path_hold_updates,
        "planning_wait_updates": planning_wait_updates,
        "stale_plan_count": stale_plan_count,
        "rrt_escape_edge_count": escape_edge_count,
        "replan_pending_at_end": int(replan_pending),
        "replan_recovery_speed_mps": REPLAN_RECOVERY_SPEED_MPS,
        "replan_attempts_per_event": REPLAN_ATTEMPTS_PER_EVENT,
        "emergency_stops": emergency_stops,
        "terminal_total_thrust_cap_n": TERMINAL_TOTAL_THRUST_CAP_N,
        "safety_total_thrust_cap_n": SAFETY_TOTAL_THRUST_CAP_N,
        "mapped_obstacles": (
            len(obstacle_map.obstacles)
        ),
        "lidar_detection_error_m": mean_detection_error,
    }
    diagnostics = {
        "time_s": np.arange(1, len(clearance_history)+1)*bench.DT,
        "clearance_m": np.asarray(clearance_history),
        "replan_time_s": np.asarray(replan_steps)*bench.DT,
        "detection_points": np.asarray(detection_points).reshape(-1, 2),
        "total_extra_margin_m": effective_margin,
        "trace_rows": trace_rows,
    }
    return (trajectory, reference, raw_path, metrics,
            np.asarray(replan_points), diagnostics)


def plot_run(scenario, runs, map_mode, diagnostics=None):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = {
        "U-PARL-RRT*": "#0072B2",
        "PARL-RRT*": "#E69F00",
        "RRT*": "#009E73",
        "Physics-RRT*": "#009E73",
        "DWA": "#D55E00",
    }
    for name, (traj, ref, raw, replans) in runs.items():
        method = name.split("-", 1)[1]
        ax.plot(
            traj[:, 0], traj[:, 1],
            color=colors[method], lw=2.1, label=name,
        )
        if method == "U-PARL-RRT*":
            ax.plot(ref[:, 0], ref[:, 1], color="0.25", ls="--", lw=1.0, label="B-spline reference")
            if len(replans):
                ax.scatter(replans[:, 0], replans[:, 1], marker="x", s=28,
                           color="#CC3311", label="RRT* replanning")
            stride = max(1, len(traj)//12)
            headings = traj[::stride, 2]
            ax.quiver(
                traj[::stride, 0], traj[::stride, 1],
                np.cos(headings), np.sin(headings),
                color="#0072B2", alpha=0.60, scale=18, width=0.003,
                label="USV heading",
            )
    if diagnostics is not None and len(diagnostics["detection_points"]):
        points = diagnostics["detection_points"]
        ax.scatter(
            points[:, 0], points[:, 1], marker="o", facecolors="none",
            edgecolors="#AA3377", s=34, label="Map update",
        )
    perception_buffer = 0.0 if map_mode == "known" else PERCEPTION_BUFFER_M
    safety_radius = (
        bench.SHIP_RADIUS + RISK_BASE_M
        + TRACKING_BUFFER_M + perception_buffer
    )
    for index, (x, y, radius) in enumerate(scenario.obstacles):
        ax.add_patch(plt.Circle(
            (x, y), radius+safety_radius, fill=False,
            edgecolor="#0072B2", linestyle="--", linewidth=0.75, alpha=0.38,
            label="Shared global planning boundary" if index == 0 else None,
        ))
        ax.add_patch(plt.Circle(
            (x, y), radius, facecolor="0.30", edgecolor="0.15",
            linewidth=0.7, alpha=0.78,
            label="Physical obstacle" if index == 0 else None,
        ))
    if scenario.y_bounds:
        ax.axhline(scenario.y_bounds[0], color="black")
        ax.axhline(scenario.y_bounds[1], color="black")
    ax.scatter(*scenario.start[:2], color="#009E73", zorder=5)
    ax.scatter(*scenario.goal, marker="*", s=120, color="#D55E00", zorder=5)
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.2)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(fontsize=7.4, ncol=2, loc="best")
    fig.tight_layout(); fig.savefig(OUT/f"trajectory_{scenario.name}.pdf")
    fig.savefig(OUT/f"trajectory_{scenario.name}.png", dpi=300); plt.close(fig)


def draw_trajectory_panel(ax, scenario, runs, map_mode, title):
    colors = {
        "U-PARL-RRT*": "#0072B2", "PARL-RRT*": "#E69F00",
        "RRT*": "#009E73",
        "Physics-RRT*": "#009E73", "DWA": "#D55E00",
    }
    for name, (trajectory, _, _, _) in runs.items():
        method = name.split("-", 1)[1]
        ax.plot(
            trajectory[:, 0], trajectory[:, 1], color=colors[method],
            linewidth=2.0 if method == "U-PARL-RRT*" else 1.45,
            linestyle="-" if method == "U-PARL-RRT*" else "--",
            label=method,
        )
    perception_buffer = 0.0 if map_mode == "known" else PERCEPTION_BUFFER_M
    boundary = (
        bench.SHIP_RADIUS + RISK_BASE_M
        + TRACKING_BUFFER_M + perception_buffer
    )
    for index, (x, y, radius) in enumerate(scenario.obstacles):
        ax.add_patch(plt.Circle(
            (x, y), radius+boundary, fill=False, edgecolor="#0072B2",
            linestyle=":", linewidth=0.8, alpha=0.45,
            label="Global planning boundary" if index == 0 else None,
        ))
        ax.add_patch(plt.Circle(
            (x, y), radius, facecolor="0.35", edgecolor="0.15", alpha=0.82,
            label="Obstacle" if index == 0 else None,
        ))
    if scenario.y_bounds:
        ax.axhline(scenario.y_bounds[0], color="0.15", linewidth=1.0)
        ax.axhline(scenario.y_bounds[1], color="0.15", linewidth=1.0)
    ax.scatter(*scenario.start[:2], color="#009E73", s=42, zorder=5,
               label="Start")
    ax.scatter(*scenario.goal, marker="*", color="#D55E00", s=92, zorder=5,
               label="Goal")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.20)


def plot_trajectory_overview(first_seed_runs, map_mode):
    if not all(name in first_seed_runs for name in CORE_SCENARIOS):
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    titles = {
        "single": "(a) Single obstacle",
        "staggered": "(b) Staggered obstacles",
        "narrow": "(c) Narrow channel",
    }
    for ax, name in zip(axes, CORE_SCENARIOS):
        scenario, runs = first_seed_runs[name]
        draw_trajectory_panel(ax, scenario, runs, map_mode, titles[name])
        if name == "narrow":
            inset = ax.inset_axes([0.42, 0.52, 0.55, 0.44])
            draw_trajectory_panel(inset, scenario, runs, map_mode, "")
            inset.set_xlim(7.5, 14.5)
            inset.set_ylim(-2.8, 2.9)
            inset.set_xlabel("")
            inset.set_ylabel("")
            inset.tick_params(labelsize=6)
            ax.indicate_inset_zoom(inset, edgecolor="0.35", alpha=0.65)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(), unique.keys(), loc="outside lower center",
        ncol=8, fontsize=8, frameon=False,
    )
    fig.savefig(OUT/"paper_trajectory_overview.pdf", bbox_inches="tight")
    fig.savefig(OUT/"paper_trajectory_overview.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def uncertainty_margin(
    horizon_s=RISK_HORIZON_S,
    base=RISK_BASE_M,
    scale=RISK_SCALE,
):
    profile = pd.read_csv(UNCERTAINTY_CSV)
    row = profile.iloc[(profile["time_s"]-horizon_s).abs().argmin()]
    selected_time = float(row["time_s"])
    if not math.isclose(selected_time, horizon_s, abs_tol=1e-9):
        raise ValueError(
            f"uncertainty profile has no exact sample at {horizon_s:.3f} s; "
            f"nearest sample is {selected_time:.3f} s"
        )
    if "calibrated_radius_90_m" not in row:
        raise ValueError(
            "uncertainty profile must contain calibrated_radius_90_m"
        )
    calibrated_radius = float(row["calibrated_radius_90_m"])
    return base + scale * calibrated_radius


def plot_clearance_timeline(scenario, diagnostics):
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.plot(
        diagnostics["time_s"], diagnostics["clearance_m"],
        color="#0072B2", linewidth=1.8, label="Actual clearance",
    )
    ax.axhline(0.0, color="#D55E00", linestyle="--", linewidth=1.2,
               label="Collision boundary")
    for index, value in enumerate(diagnostics["replan_time_s"]):
        ax.axvline(
            value, color="#CC3311", alpha=0.32, linewidth=0.9,
            label="RRT* replanning" if index == 0 else None,
        )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Clearance [m]")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT/f"clearance_{scenario.name}.pdf")
    fig.savefig(OUT/f"clearance_{scenario.name}.png", dpi=300)
    plt.close(fig)


def plot_risk_sensitivity(frame):
    grouped = frame.groupby("risk_scale").agg(
        success=("success", "mean"),
        clearance=("min_clearance_m", "mean"),
        length=("path_length_m", "mean"),
    ).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    labels = [
        ("success", "Success rate"),
        ("clearance", "Mean minimum clearance [m]"),
        ("length", "Mean path length [m]"),
    ]
    for axis, (column, ylabel) in zip(axes, labels):
        axis.plot(grouped["risk_scale"], grouped[column], marker="o",
                  color="#0072B2", linewidth=1.7)
        axis.set_xlabel(r"Risk scale $\gamma$")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT/"risk_sensitivity.pdf")
    fig.savefig(OUT/"risk_sensitivity.png", dpi=240)
    plt.close(fig)


def wilson_interval(successes, trials, z=1.959963984540054):
    if trials == 0:
        return np.nan, np.nan
    rate = successes/trials
    denominator = 1.0+z*z/trials
    center = (rate+z*z/(2.0*trials))/denominator
    half = z*math.sqrt(rate*(1.0-rate)/trials+z*z/(4.0*trials*trials))/denominator
    return center-half, center+half


def write_statistical_outputs(frame, proposed_name):
    """Write compact thesis tables while retaining paired run-level evidence."""
    summary_rows = []
    for (algorithm, scenario), group in frame.groupby(["algorithm", "scenario"]):
        low, high = wilson_interval(int(group["success"].sum()), len(group))
        summary_rows.append({
            "algorithm": algorithm,
            "scenario": scenario,
            "trials": len(group),
            "success_rate": group["success"].mean(),
            "success_ci95_low": low,
            "success_ci95_high": high,
            "collision_rate": group["collision"].mean(),
            "timeout_rate": group["timeout"].mean(),
            "mean_spl": group["spl"].mean(),
            "mean_min_clearance_m": group["min_clearance_m"].mean(),
            "mean_path_length_m": group["path_length_m"].mean(),
            "mean_control_ms": group["mean_control_ms"].mean(),
        })
    pd.DataFrame(summary_rows).to_csv(OUT/"paper_main_table.csv", index=False)

    rng = np.random.default_rng(20261116)
    paired_rows = []
    key = ["scenario", "seed"]
    proposed = frame[frame["algorithm"] == proposed_name].set_index(key)
    for comparator in sorted(set(frame["algorithm"])-{proposed_name}):
        other = frame[frame["algorithm"] == comparator].set_index(key)
        shared = proposed.index.intersection(other.index)
        for metric in ("success", "spl", "min_clearance_m", "path_length_m"):
            differences = (
                proposed.loc[shared, metric].to_numpy(dtype=float)
                - other.loc[shared, metric].to_numpy(dtype=float)
            )
            differences = differences[np.isfinite(differences)]
            if not len(differences):
                continue
            draws = rng.choice(differences, size=(2000, len(differences)), replace=True)
            means = draws.mean(axis=1)
            paired_rows.append({
                "proposed": proposed_name,
                "comparator": comparator,
                "metric": metric,
                "paired_runs": len(differences),
                "mean_paired_difference": differences.mean(),
                "paired_difference_ci95_low": np.quantile(means, 0.025),
                "paired_difference_ci95_high": np.quantile(means, 0.975),
            })
    pd.DataFrame(paired_rows).to_csv(OUT/"paired_comparisons.csv", index=False)

    failures = frame.copy()
    failures["failure_category"] = np.select(
        [failures["collision"].eq(1), failures["timeout"].eq(1), failures["success"].eq(1)],
        ["collision", "timeout", "success"],
        default=failures["failure_reason"].fillna("planning_failure").replace("", "planning_failure"),
    )
    failures.groupby(
        ["algorithm", "scenario", "failure_category"]
    ).size().rename("count").reset_index().to_csv(
        OUT/"failure_reasons.csv", index=False
    )


def dwa_run(
    scenario, seed, map_mode="known", safety_supervisor=True,
    execution_plant="identified", plant_config=None, rrt_iterations=1200,
):
    if map_mode not in ("known", "lidar", "mixed"):
        raise ValueError(f"unsupported map mode: {map_mode}")
    controller = bench.DWAController(
        alternating_passages=scenario.name in ("staggered", "gated")
    )
    controller.set_environment(scenario)
    lidar = SimulatedLidar(seed+7001)
    initial_obstacles, sensed_obstacles = obstacle_sources(scenario, map_mode)
    obstacle_map = StaticObstacleMap(initial_obstacles)
    state = scenario.start.copy()
    plant = bench.create_execution_plant(
        seed, mode=execution_plant, config_path=plant_config
    )
    trajectory = [state.copy()]
    energies = []
    planning_times = []
    global_planning_times = []
    reference = None
    rrt_nodes = 0
    replan_count = 0
    tracking_replan_count = 0
    failed_replans = 0
    last_plan_step = -REPLAN_COOLDOWN_STEPS
    target = (0.0, 0.0)
    applied = (0.0, 0.0)
    low_level = bench.VelocityPIController()
    active_thrust_cap = None
    terminal_controller = bench.TerminalApproachController()
    collision = False
    success = False
    emergency_stops = 0
    safety_slow_events = 0
    safety_override_events = 0
    terminal_guidance_updates = 0
    map_update_count = 0
    first_detection_step = None
    first_detection_distance = np.nan
    sensor_response_latencies = []
    for step in range(int(bench.MAX_TIME/bench.DT)):
        if step % bench.REPLAN_STEPS == 0:
            controller.set_prediction_control_state(low_level.snapshot())
            if map_mode == "known":
                detections = []
                planning_obstacles = obstacle_map.obstacles
                map_changed = False
            else:
                detections = lidar.scan(state, sensed_obstacles)
                map_changed = obstacle_map.update(detections)
                planning_obstacles = obstacle_map.obstacles
                if detections and first_detection_step is None:
                    first_detection_step = step
                    first_detection_distance = min(
                        max(0.0, np.linalg.norm(state[:2]-np.asarray(item[:2]))-item[2])
                        for item in sensed_obstacles
                    )
                if map_changed:
                    map_update_count += 1
            tracking_deviation = bool(
                reference is not None
                and reference_tracking_error(reference, state)
                > 1.20
            )
            needs_tracking_replan = bool(
                tracking_deviation
                and step-last_plan_step >= REPLAN_COOLDOWN_STEPS
            )
            if reference is None or map_changed or needs_tracking_replan:
                scene = planning_scene(scenario, state, planning_obstacles)
                planning_margin = (
                    RISK_BASE_M + TRACKING_BUFFER_M
                    + (0.0 if map_mode == "known" else PERCEPTION_BUFFER_M)
                )
                started = time.perf_counter()
                try:
                    rrt = RiskAwareRRTStar(
                        iterations=rrt_iterations,
                        seed=seed*1009+replan_count*37,
                        risk_margin=planning_margin,
                    )
                    raw_reference, nodes = rrt.plan(scene)
                    reference = smooth_path(
                        raw_reference, scene, planning_margin
                    )
                    controller.set_reference(reference)
                    rrt_nodes = max(rrt_nodes, len(nodes))
                    replan_count += 1
                    tracking_replan_count += int(needs_tracking_replan)
                    last_plan_step = step
                except RuntimeError:
                    failed_replans += 1
                    controller.set_reference(None)
                global_planning_times.append(
                    (time.perf_counter()-started)*1000.0
                )
            tick = time.perf_counter()
            local_goal = bench.navigation_goal(scenario, state[:2])
            target = controller.plan(state, local_goal, planning_obstacles)
            elapsed = time.perf_counter()-tick
            planning_times.append(elapsed*1000.0)
            if map_mode != "known" and map_changed:
                sensor_response_latencies.append(elapsed)
            if np.linalg.norm(state[:2]-scenario.goal) < bench.GOAL_APPROACH_DISTANCE:
                target = terminal_controller.command(
                    state, scenario.goal, target, scenario.current
                )
                terminal_guidance_updates += 1
            target, measured_clearance, safety_event, overridden = (
                apply_safety_supervisor(
                    target, state, planning_obstacles, scenario.y_bounds,
                    enabled=safety_supervisor,
                )
            )
            if safety_event == "stop":
                emergency_stops += 1
            elif safety_event == "slow":
                safety_slow_events += 1
            safety_override_events += int(overridden)
            active_thrust_cap = None
            if terminal_controller.phase != "cruise":
                active_thrust_cap = TERMINAL_TOTAL_THRUST_CAP_N
            if safety_event in ("slow", "stop"):
                active_thrust_cap = (
                    SAFETY_TOTAL_THRUST_CAP_N
                    if active_thrust_cap is None
                    else min(active_thrust_cap, SAFETY_TOTAL_THRUST_CAP_N)
                )
        applied = bench.limit_action(applied, target)
        controller.set_applied_action(applied)
        left, right = low_level.command(
            state, *applied, total_thrust_cap=active_thrust_cap
        )
        controller.update_history(state, left, right)
        state = bench.execution_dynamics_step(
            plant, state, left, right, bench.DT, scenario.current
        )
        trajectory.append(state.copy())
        energies.append((left**2+right**2)*bench.DT)
        if bench.clearance(state[:2], scenario.obstacles, scenario.y_bounds) < 0.0:
            collision = True
            break
        if bench.goal_reached(state, scenario.goal):
            success = True
            break
    trajectory = np.asarray(trajectory)
    failure_reason = failure_label(success, collision)
    length = float(np.linalg.norm(np.diff(trajectory[:, :2], axis=0), axis=1).sum())
    straight = float(np.linalg.norm(scenario.goal-scenario.start[:2]))
    clearances = [
        bench.clearance(point[:2], scenario.obstacles, scenario.y_bounds)
        for point in trajectory
    ]
    prefix = map_prefix(map_mode)
    metrics = {
        "algorithm": f"{prefix}-DWA",
        "scenario": scenario.name, "seed": seed,
        "success": int(success), "collision": int(collision),
        "timeout": int(not success and not collision),
        "failure_reason": failure_reason,
        "spl": straight/max(length, straight) if success else 0.0,
        "min_clearance_m": min(clearances),
        "path_length_m": length,
        "travel_time_s": (len(trajectory)-1)*bench.DT,
        "energy_per_m": sum(energies)/max(length, 1e-9),
        "decision_period_s": bench.REPLAN_STEPS * bench.DT,
        "cruise_speed_mps": bench.CRUISE_V,
        "max_speed_mps": bench.MAX_V,
        "max_executed_speed_mps": float(
            np.max(np.linalg.norm(trajectory[:, 3:5], axis=1))
        ),
        "goal_distance_tolerance_m": bench.GOAL_TOLERANCE,
        "goal_speed_tolerance_mps": bench.GOAL_SPEED_TOLERANCE,
        "final_goal_distance_m": float(
            np.linalg.norm(trajectory[-1, :2] - scenario.goal)
        ),
        "final_horizontal_speed_mps": float(
            np.linalg.norm(trajectory[-1, 3:5])
        ),
        "global_planning_ms": safe_mean(global_planning_times),
        "mean_replan_ms": 0.0,
        "mean_control_ms": float(np.mean(planning_times)),
        "p95_control_ms": float(np.quantile(planning_times, 0.95)),
        "rrt_nodes": rrt_nodes, "risk_margin_m": RISK_BASE_M,
        "tracking_buffer_m": TRACKING_BUFFER_M,
        "perception_buffer_m": (
            0.0 if map_mode == "known" else PERCEPTION_BUFFER_M
        ),
        "safety_supervisor_enabled": int(safety_supervisor),
        "safety_stop_clearance_m": SAFETY_STOP_CLEARANCE_M,
        "safety_slow_clearance_m": SAFETY_SLOW_CLEARANCE_M,
        "safety_limit_speed_mps": SAFETY_LIMIT_SPEED_MPS,
        "safety_braking_decel_mps2": SAFETY_BRAKING_DECEL_MPS2,
        "safety_reaction_time_s": SAFETY_REACTION_TIME_S,
        "safety_braking_buffer_m": SAFETY_BRAKING_BUFFER_M,
        "safety_slow_events": safety_slow_events,
        "safety_override_events": safety_override_events,
        "map_mode": map_mode,
        "execution_plant": execution_plant,
        "replan_count": replan_count,
        "tracking_replan_count": tracking_replan_count,
        "initial_plan_count": int(replan_count > 0),
        "obstacle_replan_count": max(0, replan_count-1),
        "map_update_count": map_update_count,
        "first_detection_time_s": (
            first_detection_step*bench.DT if first_detection_step is not None else np.nan
        ),
        "first_detection_distance_m": first_detection_distance,
        "mean_detection_to_replan_latency_s": safe_mean(sensor_response_latencies),
        "terminal_guidance_updates": terminal_guidance_updates,
        "failed_replans": failed_replans,
        "emergency_stops": emergency_stops,
        "mapped_obstacles": (
            len(obstacle_map.obstacles)
        ),
        "lidar_detection_error_m": (
            float(np.mean(lidar.position_errors))
            if lidar.position_errors else np.nan
        ),
    }
    return trajectory, metrics


def selected_experiment_scenarios(
    seed, requested="all", include_supplementary=False
):
    available = {item.name: item for item in bench.scenarios(seed)}
    if requested != "all":
        return [available[requested]]
    names = list(CORE_SCENARIOS)
    if include_supplementary:
        names.extend(SUPPLEMENTARY_SCENARIOS)
    return [available[name] for name in names]


def scenario_group(name):
    if name in CORE_SCENARIOS:
        return "core"
    if name in SUPPLEMENTARY_SCENARIOS:
        return "supplementary"
    return "diagnostic"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def default_run_name(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scenario = args.scenario
    if args.scenario == "all" and args.include_supplementary:
        scenario = "all_plus_gated"
    seed_label = (
        f"s{args.seeds}"
        if args.seed_start == 0
        else f"seed{args.seed_start}_n{args.seeds}"
    )
    return f"{timestamp}_{args.map_mode}_{scenario}_{seed_label}"


def create_run_directory(output_root, run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_name):
        raise ValueError(
            "run name must contain only letters, numbers, '.', '_' or '-' "
            "and be at most 96 characters"
        )
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / run_name
    try:
        run_dir.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"refusing to overwrite existing experiment: {run_dir}"
        ) from error
    return run_dir


def write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def primary_acceptance_report(
    frame, expected_keys, expected_obstacle_counts, args
):
    """Validate completeness without treating algorithm failures as bad data."""
    key_columns = ["algorithm", "scenario", "seed"]
    actual_keys = [tuple(row) for row in frame[key_columns].itertuples(
        index=False, name=None
    )]
    actual_key_set = set(actual_keys)
    expected_key_set = set(expected_keys)
    duplicate_keys = sorted({
        key for key in actual_key_set if actual_keys.count(key) > 1
    })
    periods_ok = bool(
        np.allclose(frame["lidar_period_s"], LIDAR_UPDATE_STEPS * bench.DT)
        and np.allclose(
            frame["decision_period_s"], CONTROL_UPDATE_STEPS * bench.DT
        )
        and np.allclose(
            frame["safety_period_s"], SAFETY_UPDATE_STEPS * bench.DT
        )
    )
    obstacle_mismatches = []
    if args.map_mode == "lidar":
        for row in frame.itertuples(index=False):
            expected = expected_obstacle_counts[row.scenario]
            if int(row.mapped_obstacles) != expected:
                obstacle_mismatches.append({
                    "algorithm": row.algorithm,
                    "scenario": row.scenario,
                    "seed": int(row.seed),
                    "expected": expected,
                    "actual": int(row.mapped_obstacles),
                })
    missing = sorted(expected_key_set - actual_key_set)
    extra = sorted(actual_key_set - expected_key_set)
    accepted = bool(
        len(frame) == len(expected_keys)
        and not missing
        and not extra
        and not duplicate_keys
        and periods_ok
        and not obstacle_mismatches
    )
    return {
        "status": "accepted" if accepted else "rejected",
        "formal_lidar_mode": bool(args.formal_lidar),
        "expected_primary_rows": len(expected_keys),
        "actual_primary_rows": len(frame),
        "missing_primary_keys": [list(item) for item in missing],
        "extra_primary_keys": [list(item) for item in extra],
        "duplicate_primary_keys": [list(item) for item in duplicate_keys],
        "periods_match_frozen_design": periods_ok,
        "mapped_obstacle_mismatches": obstacle_mismatches,
        "algorithm_outcomes_retained": {
            "successes": int(frame["success"].sum()),
            "collisions": int(frame["collision"].sum()),
            "timeouts": int(frame["timeout"].sum()),
        },
    }


def experiment_manifest(args, ensemble, run_dir, adaptive_margin):
    source_names = (
        "avoidance_benchmark.py", "chapter3_pipeline.py",
        "uncertainty_mp_rrt.py", "prediction_evidence.py",
        "data_driven_plant.py", "plant_identification.py",
    )
    source_root = Path(__file__).resolve().parent
    sources = {
        name: file_sha256(source_root / name) for name in source_names
    }
    models = [
        {"path": str(path), "sha256": file_sha256(path)}
        for path in ensemble.model_paths
    ]
    arguments = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    return {
        "schema_version": 2,
        "created_at_local": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "arguments": arguments,
        "run_directory": str(run_dir),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "experiment_design": {
            "core_scenarios": list(CORE_SCENARIOS),
            "supplementary_scenarios": list(SUPPLEMENTARY_SCENARIOS),
            "goal_distance_tolerance_m": bench.GOAL_TOLERANCE,
            "goal_speed_tolerance_mps": bench.GOAL_SPEED_TOLERANCE,
            "prediction_horizon_s": PREDICTION_HORIZON_S,
            "lidar_period_s": LIDAR_UPDATE_STEPS * bench.DT,
            "decision_period_s": CONTROL_UPDATE_STEPS * bench.DT,
            "safety_period_s": SAFETY_UPDATE_STEPS * bench.DT,
            "timing_evidence": {
                "decision_deadline_s": CONTROL_UPDATE_STEPS * bench.DT,
                "planning_reference_budget_s": (
                    LIDAR_UPDATE_STEPS * bench.DT
                ),
                "planning_execution": "asynchronous_event_triggered",
            },
            "safety_event_reporting": {
                "legacy_step_counts_retained": True,
                "episode_counts_and_duration_s_exported": True,
            },
            "risk_horizon_s": RISK_HORIZON_S,
            "risk_base_m": RISK_BASE_M,
            "risk_scale": RISK_SCALE,
            "global_planner_margin_m": RISK_BASE_M,
            "local_terminal_risk_margin_m": adaptive_margin,
            "shared_control_candidate_speeds_mps": {
                "cruise": list(CONTROL_CRUISE_SPEEDS_MPS),
                "transition": list(CONTROL_TRANSITION_SPEEDS_MPS),
                "maneuver": list(CONTROL_MANEUVER_SPEEDS_MPS),
            },
            "low_level_controller": {
                "type": "model_feedforward_plus_pi",
                "surge_kp": bench.SURGE_KP,
                "surge_ki": bench.SURGE_KI,
                "yaw_rate_kp": bench.YAW_RATE_KP,
                "yaw_rate_ki": bench.YAW_RATE_KI,
                "conditional_anti_windup": True,
            },
            "parl_training_thrust_range_n": [
                ensemble.thrust_min, ensemble.thrust_max,
            ],
            "actuator_thrust_range_n": [
                bench.ACTUATOR_THRUST_MIN_N,
                bench.ACTUATOR_THRUST_MAX_N,
            ],
            "uncertainty_application": "time_varying_local_prediction_only",
            "tracking_buffer_m": TRACKING_BUFFER_M,
            "perception_buffer_m": (
                0.0 if args.map_mode == "known" else PERCEPTION_BUFFER_M
            ),
            "obstacle_source_semantics": {
                "known": "all obstacles available before motion",
                "lidar": "no prior obstacles; all obstacles mapped online",
                "mixed": "scenario-declared prior subset plus lidar discoveries",
            },
            "primary_comparators": [
                "RRT*", "PARL-RRT*", "U-PARL-RRT*",
            ],
            "supplementary_comparators_enabled": (
                args.include_supplementary_comparators
            ),
            "execution_plant": args.execution_plant,
            "identified_parameter_selection": (
                "frozen_center"
                if args.execution_plant == "identified" else None
            ),
        },
        "execution_plant_config": (
            {
                "path": str(args.plant_config),
                "sha256": file_sha256(args.plant_config),
            }
            if args.execution_plant == "identified" else None
        ),
        "uncertainty_profile": {
            "path": str(UNCERTAINTY_CSV),
            "sha256": file_sha256(UNCERTAINTY_CSV),
        },
        "models": models,
        "source_sha256": sources,
    }


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, default=DEFAULT_SEEDS,
        help="number of paired seeds; formal Chapter 3 default is 10",
    )
    parser.add_argument(
        "--seed-start", type=int, default=0,
        help="first paired seed (diagnostic subsets only; default: 0)",
    )
    parser.add_argument(
        "--scenario", default="all",
        choices=["all", "single", "staggered", "narrow", "gated"],
        help="all runs the three frozen core scenarios",
    )
    parser.add_argument(
        "--include-supplementary", action="store_true",
        help="add the gated scenario when --scenario all is used",
    )
    parser.add_argument(
        "--include-supplementary-comparators", action="store_true",
        help=(
            "also run Physics-RRT* and DWA; the primary thesis comparison "
            "contains only RRT*, PARL-RRT*, and U-PARL-RRT*"
        ),
    )
    parser.add_argument("--rrt-iterations", type=int, default=1200)
    parser.add_argument(
        "--map-mode", choices=["known", "lidar", "mixed"], default="known",
        help=(
            "obstacle source: known uses the complete fixed map (primary "
            "experiment); lidar builds the whole map online; mixed starts "
            "with the scenario prior subset and discovers the rest online"
        ),
    )
    parser.add_argument(
        "--disable-safety-supervisor", action="store_true",
        help="disable the shared emergency slow/stop layer for diagnosis only",
    )
    parser.add_argument(
        "--execution-plant", choices=["identified", "nominal"],
        default="identified",
        help=(
            "hidden plant used to advance the simulated boat; planner "
            "rollouts always retain their declared nominal/PARL model"
        ),
    )
    parser.add_argument(
        "--plant-config", type=Path,
        default=bench.DEFAULT_IDENTIFIED_PLANT_CONFIG,
        help="frozen data-identified hidden-plant configuration",
    )
    parser.add_argument(
        "--run-analysis", action="store_true",
        help=(
            "run risk-scale sensitivity and, in lidar/mixed modes, the "
            "event-replanning ablation"
        ),
    )
    parser.add_argument(
        "--risk-scales", default="0.65,1.95",
        help="additional comma-separated gamma values used with --run-analysis",
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
        help="parent directory for immutable versioned experiment runs",
    )
    parser.add_argument(
        "--run-name",
        help=(
            "unique output directory name; default includes timestamp, map, "
            "scenario and seed count"
        ),
    )
    parser.add_argument(
        "--formal-lidar", action="store_true",
        help=(
            "lock the formal unknown-obstacle design to lidar mapping, "
            "10 paired seeds, three core scenarios, three primary methods, "
            "the identified plant, safety supervision and 1200 RRT* iterations"
        ),
    )
    args = parser.parse_args()
    if args.formal_lidar:
        args.seeds = 10
        args.seed_start = 0
        args.scenario = "all"
        args.include_supplementary = False
        args.include_supplementary_comparators = False
        args.rrt_iterations = 1200
        args.map_mode = "lidar"
        args.disable_safety_supervisor = False
        args.execution_plant = "identified"
        args.run_analysis = False
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.seed_start < 0:
        parser.error("--seed-start must be non-negative")
    if args.rrt_iterations < 1:
        parser.error("--rrt-iterations must be at least 1")
    if args.execution_plant == "identified" and not args.plant_config.is_file():
        parser.error(
            f"identified plant config does not exist: {args.plant_config}; "
            "run plant_identification.py first"
        )
    if args.execution_plant == "identified":
        try:
            plant_warnings = identified_plant_warnings(args.plant_config)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"invalid identified plant config: {exc}")
        for warning in plant_warnings:
            print(f"WARNING: {warning}", file=sys.stderr, flush=True)
    prefix = map_prefix(args.map_mode)
    safety_supervisor = not args.disable_safety_supervisor
    run_name = args.run_name or default_run_name(args)
    OUT = create_run_directory(args.output_root, run_name)
    run_state = {"complete": False}
    write_json(OUT / "run_status.json", {
        "status": "running",
        "started_at_local": datetime.now().astimezone().isoformat(),
    })

    def mark_incomplete():
        if not run_state["complete"]:
            write_json(OUT / "run_status.json", {
                "status": "incomplete",
                "updated_at_local": datetime.now().astimezone().isoformat(),
                "message": "process exited before all result files were written",
            })

    atexit.register(mark_incomplete)
    ensemble = ParlEnsemble(1, "cpu", use_profile=True)
    adaptive_margin = uncertainty_margin()
    write_json(
        OUT / "run_manifest.json",
        experiment_manifest(args, ensemble, OUT, adaptive_margin),
    )
    print(f"run directory: {OUT}", flush=True)
    print(
        f"3 s local uncertainty margin: {adaptive_margin:.4f} m; "
        f"global planner base margin: {RISK_BASE_M:.4f} m",
        flush=True,
    )
    rows = []
    analysis_rows = []
    first_seed_runs = {}
    primary_names = [
        f"{prefix}-U-PARL-RRT*",
        f"{prefix}-PARL-RRT*",
        f"{prefix}-RRT*",
    ]
    expected_primary_keys = []
    expected_obstacle_counts = {}
    for expected_seed in range(
        args.seed_start, args.seed_start + args.seeds
    ):
        for expected_scenario in selected_experiment_scenarios(
            expected_seed, args.scenario, args.include_supplementary
        ):
            expected_obstacle_counts[expected_scenario.name] = len(
                expected_scenario.obstacles
            )
            expected_primary_keys.extend(
                (name, expected_scenario.name, expected_seed)
                for name in primary_names
            )
    total_primary_jobs = len(expected_primary_keys)
    completed_primary_jobs = 0
    experiment_started = time.perf_counter()
    print(
        f"primary experiment jobs: {total_primary_jobs}; "
        f"methods={len(primary_names)} seeds={args.seeds}",
        flush=True,
    )
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        scenarios = selected_experiment_scenarios(
            seed, args.scenario, args.include_supplementary
        )
        for scenario in scenarios:
            runs = {}
            proposed_diagnostics = None
            baseline_specs = [
                (
                    "parl", RISK_BASE_M,
                    f"{prefix}-U-PARL-RRT*", RISK_SCALE,
                    "complete_method",
                ),
                (
                    "parl", RISK_BASE_M,
                    f"{prefix}-PARL-RRT*", 0.0,
                    "without_uncertainty",
                ),
                (
                    "geometry", RISK_BASE_M,
                    f"{prefix}-RRT*", 0.0,
                    "traditional_rrt",
                ),
            ]
            if args.include_supplementary_comparators:
                baseline_specs.append((
                    "physics", RISK_BASE_M,
                    f"{prefix}-Physics-RRT*", 0.0,
                    "physics_comparator",
                ))
            baseline_results = {}
            for predictor, margin, name, scale, ablation_role in baseline_specs:
                job_number = completed_primary_jobs + 1
                print(
                    f"[primary {job_number:03d}/{total_primary_jobs:03d}] "
                    f"start seed={seed:02d} scenario={scenario.name} "
                    f"method={name}",
                    flush=True,
                )
                job_started = time.perf_counter()
                traj, ref, raw, metrics, replans, diagnostics = simulate(
                    scenario, seed, margin, predictor, ensemble,
                    args.rrt_iterations, algorithm_name=name, risk_scale=scale,
                    map_mode=args.map_mode,
                    safety_supervisor=safety_supervisor,
                    execution_plant=args.execution_plant,
                    plant_config=args.plant_config,
                )
                metrics["scenario_group"] = scenario_group(scenario.name)
                metrics["configured_seed_count"] = args.seeds
                metrics["ablation_role"] = ablation_role
                rows.append(metrics); runs[metrics["algorithm"]] = (traj, ref, raw, replans)
                baseline_results[name] = metrics
                completed_primary_jobs += 1
                elapsed = time.perf_counter() - job_started
                total_elapsed = time.perf_counter() - experiment_started
                mean_job_s = total_elapsed / completed_primary_jobs
                eta_s = mean_job_s * (
                    total_primary_jobs - completed_primary_jobs
                )
                print(
                    f"[primary {completed_primary_jobs:03d}/"
                    f"{total_primary_jobs:03d}] done seed={seed:02d} "
                    f"scenario={scenario.name} method={name} "
                    f"success={metrics['success']} "
                    f"collision={metrics['collision']} "
                    f"job_s={elapsed:.1f} eta_min={eta_s/60.0:.1f}",
                    flush=True,
                )
                if predictor == "parl" and scale == RISK_SCALE:
                    pd.DataFrame(diagnostics["trace_rows"]).to_csv(
                        OUT / f"trace_{scenario.name}_seed{seed:02d}.csv",
                        index=False,
                    )
                print(metrics, flush=True)
                if seed == args.seed_start and name == f"{prefix}-U-PARL-RRT*":
                    proposed_diagnostics = diagnostics
                    plot_clearance_timeline(scenario, diagnostics)
            if args.include_supplementary_comparators:
                dwa_trajectory, dwa_metrics = dwa_run(
                    scenario, seed, map_mode=args.map_mode,
                    safety_supervisor=safety_supervisor,
                    execution_plant=args.execution_plant,
                    plant_config=args.plant_config,
                    rrt_iterations=args.rrt_iterations,
                )
                dwa_metrics["scenario_group"] = scenario_group(scenario.name)
                dwa_metrics["configured_seed_count"] = args.seeds
                dwa_metrics["ablation_role"] = "external_comparator"
                rows.append(dwa_metrics)
                runs[f"{prefix}-DWA"] = (
                    dwa_trajectory, np.empty((0, 2)), np.empty((0, 2)),
                    np.empty((0, 2)),
                )
                print(dwa_metrics, flush=True)
            if seed == args.seed_start:
                first_seed_runs[scenario.name] = (scenario, runs)
                plot_run(
                    scenario, runs, args.map_mode,
                    diagnostics=proposed_diagnostics,
                )

            if args.run_analysis:
                for name in (
                    f"{prefix}-U-PARL-RRT*",
                    f"{prefix}-PARL-RRT*",
                ):
                    copied = dict(baseline_results[name])
                    copied["analysis"] = "risk_sensitivity"
                    analysis_rows.append(copied)

                if args.map_mode in ("lidar", "mixed"):
                    no_replan = simulate(
                        scenario, seed, RISK_BASE_M, "parl", ensemble,
                        args.rrt_iterations, event_replanning=False,
                        algorithm_name=f"{prefix}-U-PARL-RRT*-NoReplan",
                        risk_scale=RISK_SCALE,
                        map_mode=args.map_mode,
                        safety_supervisor=safety_supervisor,
                        execution_plant=args.execution_plant,
                        plant_config=args.plant_config,
                    )[3]
                    no_replan["analysis"] = "event_replanning"
                    analysis_rows.append(no_replan)
                    event_baseline = dict(
                        baseline_results[f"{prefix}-U-PARL-RRT*"]
                    )
                    event_baseline["analysis"] = "event_replanning"
                    analysis_rows.append(event_baseline)
                    print(no_replan, flush=True)

                extra_scales = [
                    float(item) for item in args.risk_scales.split(",")
                    if item.strip()
                ]
                for scale in extra_scales:
                    metrics = simulate(
                        scenario, seed, RISK_BASE_M, "parl", ensemble,
                        args.rrt_iterations,
                        algorithm_name=f"{prefix}-U{scale:.2f}-PARL-RRT*",
                        risk_scale=scale,
                        map_mode=args.map_mode,
                        safety_supervisor=safety_supervisor,
                        execution_plant=args.execution_plant,
                        plant_config=args.plant_config,
                    )[3]
                    metrics["analysis"] = "risk_sensitivity"
                    analysis_rows.append(metrics)
                    print(metrics, flush=True)
    plot_trajectory_overview(first_seed_runs, args.map_mode)
    frame = pd.DataFrame(rows); frame.to_csv(OUT/"metrics_raw.csv", index=False)
    acceptance = primary_acceptance_report(
        frame, expected_primary_keys, expected_obstacle_counts, args
    )
    write_json(OUT / "experiment_acceptance.json", acceptance)
    write_statistical_outputs(frame, f"{prefix}-U-PARL-RRT*")
    metrics = ["success", "collision", "timeout", "spl", "min_clearance_m",
               "path_length_m", "travel_time_s", "energy_per_m",
               "lidar_period_s", "decision_period_s", "safety_period_s",
               "cruise_speed_mps", "max_speed_mps",
               "max_executed_speed_mps",
               "goal_distance_tolerance_m", "goal_speed_tolerance_mps",
               "final_goal_distance_m", "final_horizontal_speed_mps",
               "global_planning_ms", "mean_replan_ms", "p95_replan_ms",
               "mean_control_ms", "p95_control_ms",
               "decision_deadline_s", "control_update_count",
               "control_deadline_miss_count",
               "control_deadline_miss_fraction",
               "planning_budget_s", "planning_attempt_count",
               "planning_budget_miss_count",
               "planning_budget_miss_fraction",
               "replan_count", "failed_replans", "emergency_stops",
               "planning_wait_updates", "stale_plan_count",
               "initial_plan_count", "obstacle_replan_count",
               "map_update_count", "first_detection_time_s",
               "first_detection_distance_m",
               "mean_detection_to_replan_latency_s",
               "safety_slow_events", "safety_override_events",
               "safety_stop_episode_count", "safety_slow_episode_count",
               "safety_override_episode_count", "safety_stop_duration_s",
               "safety_slow_duration_s", "safety_override_duration_s",
               "mapped_obstacles", "lidar_detection_error_m",
               "parl_activation_time_s", "bootstrap_control_updates",
               "terminal_guidance_updates",
               "parl_prediction_calls", "parl_history_ood_fraction",
               "parl_no_valid_action_updates",
               "parl_selected_action_ood_updates",
               "parl_candidate_ood_fraction",
               "parl_candidate_physics_fallback_fraction",
               "executed_thrust_ood_fraction",
               "executed_thrust_ood_while_parl_fraction",
               "executed_zero_thrust_value_fraction"]
    summary = frame.groupby(["algorithm", "scenario"])[metrics].agg(["mean", "std"])
    summary.to_csv(OUT/"metrics_summary.csv")
    overall = frame.groupby("algorithm")[metrics].agg(["mean", "std"])
    overall.to_csv(OUT/"metrics_overall.csv")
    by_scenario = frame.groupby(["algorithm", "scenario"]).agg(
        trials=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        spl=("spl", "mean"),
        clearance_m=("min_clearance_m", "mean"),
        path_length_m=("path_length_m", "mean"),
        control_ms=("mean_control_ms", "mean"),
        control_p95_ms=("p95_control_ms", "mean"),
        control_deadline_miss_rate=(
            "control_deadline_miss_fraction", "mean"
        ),
        replan_ms=("mean_replan_ms", "mean"),
        replan_p95_ms=("p95_replan_ms", "mean"),
        planning_budget_miss_rate=(
            "planning_budget_miss_fraction", "mean"
        ),
        replans=("replan_count", "mean"),
        obstacle_replans=("obstacle_replan_count", "mean"),
        map_updates=("map_update_count", "mean"),
        first_detection_s=("first_detection_time_s", "mean"),
        detection_response_s=("mean_detection_to_replan_latency_s", "mean"),
        safety_stops=("emergency_stops", "mean"),
        safety_slowdowns=("safety_slow_events", "mean"),
        safety_overrides=("safety_override_events", "mean"),
        stop_episodes=("safety_stop_episode_count", "mean"),
        slow_episodes=("safety_slow_episode_count", "mean"),
        override_episodes=("safety_override_episode_count", "mean"),
        stop_duration_s=("safety_stop_duration_s", "mean"),
        slow_duration_s=("safety_slow_duration_s", "mean"),
        override_duration_s=("safety_override_duration_s", "mean"),
        candidate_fallback=(
            "parl_candidate_physics_fallback_fraction", "mean"
        ),
        executed_thrust_ood=("executed_thrust_ood_fraction", "mean"),
        executed_thrust_ood_while_parl=(
            "executed_thrust_ood_while_parl_fraction", "mean"
        ),
        no_valid_parl_actions=("parl_no_valid_action_updates", "mean"),
        selected_ood_actions=("parl_selected_action_ood_updates", "sum"),
        terminal_guidance_updates=("terminal_guidance_updates", "mean"),
    ).reset_index()
    by_scenario.to_csv(OUT/"metrics_by_scenario.csv", index=False)
    ablation = frame[frame["ablation_role"].isin([
        "complete_method", "without_uncertainty", "traditional_rrt",
    ])]
    ablation.groupby("ablation_role").agg(
        trials=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        timeout_rate=("timeout", "mean"),
        spl=("spl", "mean"),
        clearance_m=("min_clearance_m", "mean"),
        path_length_m=("path_length_m", "mean"),
        travel_time_s=("travel_time_s", "mean"),
        control_ms=("mean_control_ms", "mean"),
    ).to_csv(OUT/"essential_ablation.csv")
    latex_frame = frame.groupby("algorithm").agg(
        success=("success", "mean"), collision=("collision", "mean"),
        spl=("spl", "mean"), clearance=("min_clearance_m", "mean"),
        length=("path_length_m", "mean"), control_ms=("mean_control_ms", "mean"),
        replans=("replan_count", "mean"),
    )
    latex_frame.to_latex(
        OUT/"metrics_table.tex", float_format=lambda value: f"{value:.3f}",
        caption="Closed-loop avoidance results across simulation scenarios.",
        label="tab:chapter3-simulation",
    )
    if analysis_rows:
        analysis = pd.DataFrame(analysis_rows)
        analysis.to_csv(OUT/"analysis_raw.csv", index=False)
        risk = analysis[analysis["analysis"] == "risk_sensitivity"].copy()
        event = analysis[analysis["analysis"] == "event_replanning"].copy()
        risk.groupby("risk_scale").agg(
            trials=("success", "size"),
            success_rate=("success", "mean"),
            collision_rate=("collision", "mean"),
            clearance_m=("min_clearance_m", "mean"),
            path_length_m=("path_length_m", "mean"),
            replans=("replan_count", "mean"),
        ).to_csv(OUT/"risk_sensitivity.csv")
        if not event.empty:
            event.groupby("event_replanning").agg(
                trials=("success", "size"),
                success_rate=("success", "mean"),
                collision_rate=("collision", "mean"),
                clearance_m=("min_clearance_m", "mean"),
                path_length_m=("path_length_m", "mean"),
                replans=("replan_count", "mean"),
            ).to_csv(OUT/"event_replanning_ablation.csv")
        plot_risk_sensitivity(risk)
    result_hashes = {
        path.name: file_sha256(path)
        for path in OUT.iterdir()
        if path.is_file()
        and path.name not in ("run_status.json", "result_sha256.json")
    }
    write_json(OUT / "result_sha256.json", result_hashes)
    write_json(OUT / "run_status.json", {
        "status": "complete",
        "completed_at_local": datetime.now().astimezone().isoformat(),
        "primary_rows": len(rows),
        "analysis_rows": len(analysis_rows),
        "acceptance_status": acceptance["status"],
        "formal_lidar_mode": bool(args.formal_lidar),
        "output_files": sorted(path.name for path in OUT.iterdir()),
    })
    run_state["complete"] = True
    print(f"results: {OUT}")


if __name__ == "__main__":
    main()
