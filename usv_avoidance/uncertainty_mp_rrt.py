#!/usr/bin/env python3
"""Uncertainty-aware motion-primitive RRT validation for Chapter 3.

The planner expands a tree in the full 3-DOF USV state space.  Each edge is a
finite-duration control primitive.  PARL ensembles provide the edge mean and
position covariance; the latter enlarges the collision envelope.  The plant is
an independently perturbed dynamics model, so planning and execution do not
share an identical model.
"""

import argparse
import __main__
import hashlib
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import avoidance_benchmark as bench
from project_paths import (
    PARL_PROJECT_ROOT,
    RESULTS_ROOT,
    UNCERTAINTY_PROFILE,
    UNCERTAINTY_SUMMARY,
)


PROJECT = PARL_PROJECT_ROOT
MODEL_DIR = PROJECT / "models1"
NORMALIZER_PATH = PROJECT / "data1/baseline_normalizer_10_60.pkl"
OUTPUT_DIR = RESULTS_ROOT / "uncertainty_mp_rrt"
UNCERTAINTY_CSV = UNCERTAINTY_PROFILE
MODEL_STEPS = 60
HISTORY_STEPS = 10
DEPLOYED_MODEL_NAME = "best_concat_model_10_60_seed10.pth"


def _load_model_classes():
    sys.path.insert(0, str(PROJECT))
    from motion_predictor import BaselineHybridNormalizer
    from train_residual_model import ConcatResidualPredictor

    # The historic normalizer pickle was saved from a script entry point.
    __main__.BaselineHybridNormalizer = BaselineHybridNormalizer
    return BaselineHybridNormalizer, ConcatResidualPredictor


class ParlEnsemble:
    """Batched access to independently trained PARL residual models."""

    def __init__(self, ensemble_size=1, device="cpu", use_profile=True):
        _, model_class = _load_model_classes()
        self.device = torch.device(device)
        with NORMALIZER_PATH.open("rb") as stream:
            self.normalizer = pickle.load(stream)
        self.thrust_min = float(self.normalizer.T_min)
        self.thrust_max = float(self.normalizer.T_max)
        self.last_control_domain_stats = self.thrust_domain_stats(
            np.empty((0, 3), dtype=float)
        )
        self.last_action_in_domain = np.empty(0, dtype=bool)
        paths = sorted(MODEL_DIR.glob("best_concat_model_10_60_seed*.pth"))
        if len(paths) < ensemble_size:
            raise FileNotFoundError(
                f"need {ensemble_size} PARL checkpoints, found {len(paths)}"
            )
        if ensemble_size == 1:
            deployed = MODEL_DIR / DEPLOYED_MODEL_NAME
            if not deployed.exists():
                raise FileNotFoundError(f"missing deployed model: {deployed}")
            self.model_paths = [deployed]
        else:
            indices = np.linspace(0, len(paths) - 1, ensemble_size, dtype=int)
            self.model_paths = [paths[index] for index in indices]
        self.models = []
        for path in self.model_paths:
            model = model_class(
                sequence_input_size=6,
                control_input_size=3,
                hidden_size=128,
                output_size=3,
                prediction_steps=MODEL_STEPS,
                num_layers=2,
                dropout=0.3,
            )
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval().to(self.device)
            self.models.append(model)
        self.use_profile = bool(use_profile)
        self.profile_time = None
        self.profile_sigma = None
        self.profile_radius = None
        if self.use_profile:
            if not UNCERTAINTY_CSV.exists():
                raise FileNotFoundError(
                    f"missing uncertainty profile: {UNCERTAINTY_CSV}"
                )
            profile = pd.read_csv(UNCERTAINTY_CSV)
            self.profile_time = profile["time_s"].to_numpy(dtype=float)
            self.profile_sigma = profile[["sigma_x", "sigma_y"]].to_numpy(
                dtype=float
            )
            self.profile_radius = profile[
                "calibrated_radius_90_m"
            ].to_numpy(dtype=float)
            checkpoints = set(profile["model_checkpoint"].dropna().astype(str))
            expected = {path.name for path in self.model_paths}
            if checkpoints != expected:
                raise RuntimeError(
                    "uncertainty profile/model mismatch: "
                    f"profile={sorted(checkpoints)}, model={sorted(expected)}"
                )
            summary = pd.read_csv(UNCERTAINTY_SUMMARY)
            deployed_row = summary.loc[summary["profile"] == "deployed_seed10"]
            if len(deployed_row) != 1:
                raise RuntimeError("missing unique deployed_seed10 evidence summary")
            actual_hash = hashlib.sha256(self.model_paths[0].read_bytes()).hexdigest()
            expected_hash = str(deployed_row.iloc[0]["first_model_sha256"])
            if actual_hash != expected_hash:
                raise RuntimeError("deployed model SHA-256 does not match calibration")

    def calibrated_radii(self, steps):
        if not self.use_profile or self.profile_radius is None:
            return np.zeros(steps, dtype=float)
        query_time = np.arange(1, steps + 1) * bench.DT
        return np.interp(query_time, self.profile_time, self.profile_radius)

    @staticmethod
    def initial_history(state):
        feature = np.array([0.0, 0.0, 0.0, *state[3:6]], dtype=float)
        return np.tile(feature, (HISTORY_STEPS, 1))

    @staticmethod
    def empty_history():
        """Return an uninitialized history for real closed-loop collection."""
        return np.empty((0, 6), dtype=float)

    @staticmethod
    def append_history(history, state, left, right):
        row = np.array([
            left, right, (right-left)*bench.THRUSTER_ARM, *state[3:6]
        ])
        return np.vstack([history, row])[-HISTORY_STEPS:]

    def thrust_domain_stats(self, controls):
        """Count samples outside the thrust interval used for PARL training."""
        values = np.asarray(controls, dtype=float)
        if values.size == 0:
            return {
                "samples": 0, "ood_samples": 0,
                "thrust_values": 0, "low_values": 0, "high_values": 0,
            }
        values = values.reshape(-1, values.shape[-1])
        thrust = values[:, :2]
        low = thrust < self.thrust_min
        high = thrust > self.thrust_max
        return {
            "samples": int(len(thrust)),
            "ood_samples": int(np.any(low | high, axis=1).sum()),
            "thrust_values": int(thrust.size),
            "low_values": int(low.sum()),
            "high_values": int(high.sum()),
        }

    def actions_in_thrust_domain(self, controls):
        """Return one validity flag for each candidate control sequence."""
        values = np.asarray(controls, dtype=float)
        if values.ndim != 3 or values.shape[-1] < 2:
            raise ValueError("candidate controls must have shape (N, steps, >=2)")
        thrust = values[:, :, :2]
        return np.all(
            (thrust >= self.thrust_min) & (thrust <= self.thrust_max),
            axis=(1, 2),
        )

    def _controls_and_physics(
        self, state, action, initial_action=None, low_level_state=None
    ):
        controls = np.zeros((MODEL_STEPS, 3), dtype=float)
        physics = np.zeros((MODEL_STEPS, 6), dtype=float)
        predicted = state.copy()
        applied = None if initial_action is None else tuple(initial_action)
        low_level = bench.VelocityPIController.from_snapshot(low_level_state)
        for index in range(MODEL_STEPS):
            if applied is None:
                command = action
            else:
                applied = bench.limit_action(applied, action)
                command = applied
            left, right = low_level.command(predicted, *command)
            controls[index] = [
                left,
                right,
                (right - left) * bench.THRUSTER_ARM,
            ]
            predicted = bench.dynamics_step(
                predicted, left, right, bench.NOMINAL, bench.DT
            )
            physics[index] = predicted
        return controls, physics

    def predict(
        self, history, state, action, edge_steps, initial_action=None,
        low_level_state=None,
    ):
        controls, physics = self._controls_and_physics(
            state, action, initial_action=initial_action,
            low_level_state=low_level_state,
        )
        relevant_controls = controls[:edge_steps]
        self.last_control_domain_stats = self.thrust_domain_stats(
            relevant_controls
        )
        self.last_action_in_domain = self.actions_in_thrust_domain(
            relevant_controls[None, :, :]
        )
        hist_norm = self.normalizer.normalize_historical_features(history)
        ctrl_norm = self.normalizer.normalize_control_input(controls)
        hist_tensor = torch.as_tensor(
            hist_norm, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        ctrl_tensor = torch.as_tensor(
            ctrl_norm, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        trajectories = []
        with torch.inference_mode():
            for model in self.models:
                residual_norm = model(hist_tensor, ctrl_tensor)[0].cpu().numpy()
                residual = self.normalizer.denormalize_residuals_to_original(
                    residual_norm
                )
                corrected_eta = state[:3].copy()
                trajectory = np.zeros((edge_steps, 6), dtype=float)
                for step in range(edge_steps):
                    corrected_nu = physics[step, 3:6] + residual[step]
                    psi = corrected_eta[2]
                    rotation = np.array([
                        [math.cos(psi), -math.sin(psi), 0.0],
                        [math.sin(psi), math.cos(psi), 0.0],
                        [0.0, 0.0, 1.0],
                    ])
                    corrected_eta += rotation @ corrected_nu * bench.DT
                    corrected_eta[2] = bench.wrap(corrected_eta[2])
                    trajectory[step] = np.r_[corrected_eta, corrected_nu]
                trajectories.append(trajectory)

        samples = np.asarray(trajectories)
        mean = samples.mean(axis=0)
        sin_mean = np.sin(samples[:, :, 2]).mean(axis=0)
        cos_mean = np.cos(samples[:, :, 2]).mean(axis=0)
        mean[:, 2] = np.arctan2(sin_mean, cos_mean)
        covariance = np.zeros((edge_steps, 2, 2), dtype=float)
        if self.use_profile:
            query_time = np.arange(1, edge_steps + 1) * bench.DT
            sigma_x = np.interp(
                query_time, self.profile_time, self.profile_sigma[:, 0]
            )
            sigma_y = np.interp(
                query_time, self.profile_time, self.profile_sigma[:, 1]
            )
            covariance[:, 0, 0] = sigma_x ** 2
            covariance[:, 1, 1] = sigma_y ** 2
        elif len(samples) > 1:
            for step in range(edge_steps):
                covariance[step] = np.cov(samples[:, step, :2], rowvar=False)
        next_history = self.extend_history(history, controls, mean)
        return mean, covariance, next_history

    def predict_batch(
        self, history, state, actions, edge_steps, initial_action=None,
        low_level_state=None,
    ):
        """Predict many control primitives with one network forward pass."""
        controls_all, physics_all = zip(*[
            self._controls_and_physics(
                state, action, initial_action=initial_action
                , low_level_state=low_level_state
            )
            for action in actions
        ])
        controls_all = np.asarray(controls_all)
        physics_all = np.asarray(physics_all)
        relevant_controls = controls_all[:, :edge_steps, :]
        self.last_control_domain_stats = self.thrust_domain_stats(
            relevant_controls
        )
        self.last_action_in_domain = self.actions_in_thrust_domain(
            relevant_controls
        )
        valid_indices = np.flatnonzero(self.last_action_in_domain)
        output = physics_all[:, :edge_steps, :].copy()
        if not len(valid_indices):
            return output
        hist_norm = self.normalizer.normalize_historical_features(history)
        histories = np.repeat(
            hist_norm[None, :, :], len(valid_indices), axis=0
        )
        controls_norm = np.asarray([
            self.normalizer.normalize_control_input(item)
            for item in controls_all[valid_indices]
        ])
        hist_tensor = torch.as_tensor(
            histories, dtype=torch.float32, device=self.device
        )
        ctrl_tensor = torch.as_tensor(
            controls_norm, dtype=torch.float32, device=self.device
        )
        with torch.inference_mode():
            residual_norm = self.models[0](hist_tensor, ctrl_tensor).cpu().numpy()
        residuals = np.asarray([
            self.normalizer.denormalize_residuals_to_original(item)
            for item in residual_norm
        ])
        for residual_index, batch in enumerate(valid_indices):
            eta = state[:3].copy()
            for step in range(edge_steps):
                nu = (
                    physics_all[batch, step, 3:6]
                    + residuals[residual_index, step]
                )
                psi = eta[2]
                rotation = np.array([
                    [math.cos(psi), -math.sin(psi), 0.0],
                    [math.sin(psi), math.cos(psi), 0.0],
                    [0.0, 0.0, 1.0],
                ])
                eta += rotation @ nu * bench.DT
                eta[2] = bench.wrap(eta[2])
                output[batch, step] = np.r_[eta, nu]
        return output

    @staticmethod
    def extend_history(history, controls, trajectory):
        rows = np.column_stack([controls[:len(trajectory)], trajectory[:, 3:6]])
        return np.vstack([history, rows])[-HISTORY_STEPS:]


@dataclass
class TreeNode:
    state: np.ndarray
    history: np.ndarray
    parent: int
    action: tuple
    edge: np.ndarray
    covariance: np.ndarray
    cost: float
    depth: int


class MotionPrimitiveRRT:
    """RRT whose steering operation is a dynamically predicted primitive."""

    def __init__(
        self,
        ensemble,
        predictor="parl",
        uncertainty_scale=1.0,
        iterations=48,
        edge_steps=15,
        max_depth=8,
        seed=0,
    ):
        self.ensemble = ensemble
        self.predictor = predictor
        self.uncertainty_scale = uncertainty_scale
        self.iterations = iterations
        self.edge_steps = edge_steps
        self.max_depth = max_depth
        self.rng = np.random.default_rng(seed)
        self.base_margin = 0.12
        self.goal_bias = 0.22
        self.guide_bias = 0.48
        self.rewire_radius = 2.8
        self.last_tree = []
        self.last_path = []
        self.domain_fallbacks = 0

    @property
    def name(self):
        if self.predictor == "physics":
            return "Physics-MP-RRT"
        if self.uncertainty_scale <= 0.0:
            return "PARL-MP-RRT"
        return "U-PARL-MP-RRT"

    def _primitives(self, state, obstacles, y_bounds):
        near = bench.clearance(state[:2], obstacles, y_bounds)
        speed = 0.38 if near < 1.2 else bench.MAX_V
        return [
            (speed, -0.30), (speed, -0.15), (speed, 0.0),
            (speed, 0.15), (speed, 0.30),
            (0.28, -0.30), (0.28, 0.0), (0.28, 0.30),
        ]

    def _predict(self, node, action):
        if self.predictor == "physics":
            trajectory = bench.physics_rollout(
                node.state, *action, steps=self.edge_steps
            )
            controls = np.zeros((self.edge_steps, 3), dtype=float)
            pred = node.state.copy()
            for step in range(self.edge_steps):
                left, right = bench.allocate_thrust(pred, *action)
                controls[step] = [left, right, (right-left) * bench.THRUSTER_ARM]
                pred = trajectory[step]
            history = ParlEnsemble.extend_history(
                node.history, controls, trajectory
            )
            covariance = np.zeros((self.edge_steps, 2, 2), dtype=float)
            return trajectory, covariance, history
        controls, physics = self.ensemble._controls_and_physics(
            node.state, action
        )
        valid = self.ensemble.actions_in_thrust_domain(
            controls[None, :self.edge_steps, :]
        )[0]
        if not valid:
            self.domain_fallbacks += 1
            history = ParlEnsemble.extend_history(
                node.history, controls, physics[:self.edge_steps]
            )
            covariance = np.zeros((self.edge_steps, 2, 2), dtype=float)
            return physics[:self.edge_steps], covariance, history
        return self.ensemble.predict(
            node.history, node.state, action, self.edge_steps
        )

    def _risk_clearance(self, point, covariance, obstacles, y_bounds):
        largest = max(float(np.linalg.eigvalsh(covariance).max()), 0.0)
        risk_radius = self.base_margin + self.uncertainty_scale * math.sqrt(largest)
        return bench.clearance(point, obstacles, y_bounds) - risk_radius

    def _edge_is_safe(self, trajectory, covariance, obstacles, y_bounds):
        clearances = np.array([
            self._risk_clearance(state[:2], covariance[index], obstacles, y_bounds)
            for index, state in enumerate(trajectory)
        ])
        return bool(np.all(clearances >= 0.0)), clearances

    def _guide_point(self, state, goal, obstacles, y_bounds):
        heading = state[2]
        forward = np.array([math.cos(heading), math.sin(heading)])
        candidates = []
        for ox, oy, radius in obstacles:
            delta = np.array([ox, oy])-state[:2]
            along = float(delta @ forward)
            lateral = float(delta @ np.array([-forward[1], forward[0]]))
            if 0.0 < along < 8.0 and abs(lateral) < radius+2.2:
                candidates.append((along, ox, oy, radius))
        if not candidates:
            return np.asarray(goal, dtype=float)
        _, ox, oy, radius = min(candidates)
        # Use a deterministic common homotopy: pass opposite the obstacle's
        # displacement from the local route. This creates alternating S turns.
        sign = -1.0 if oy >= goal[1] else 1.0
        offset = radius + bench.SHIP_RADIUS + self.base_margin + 0.75
        guide = np.array([ox+0.8, oy+sign*offset])
        if y_bounds is not None:
            guide[1] = np.clip(
                guide[1], y_bounds[0]+bench.SHIP_RADIUS+0.15,
                y_bounds[1]-bench.SHIP_RADIUS-0.15,
            )
        return guide

    def _sample(self, state, goal, obstacles, y_bounds):
        if self.rng.random() < self.goal_bias:
            return np.asarray(goal, dtype=float)
        if self.rng.random() < self.guide_bias:
            guide = self._guide_point(state, goal, obstacles, y_bounds)
            return guide + self.rng.normal(0.0, [0.35, 0.35])
        x_low = state[0] - 1.0
        x_high = max(goal[0] + 1.0, state[0] + 4.0)
        if y_bounds is None:
            y_low, y_high = min(state[1], goal[1])-5.0, max(state[1], goal[1])+5.0
        else:
            y_low, y_high = y_bounds
        return np.array([
            self.rng.uniform(x_low, x_high),
            self.rng.uniform(y_low, y_high),
        ])

    def _nearest(self, nodes, sample, count=3):
        valid = [index for index, node in enumerate(nodes) if node.depth < self.max_depth]
        valid.sort(key=lambda index: np.linalg.norm(nodes[index].state[:2]-sample))
        return valid[:count]

    def _geometric_rank(self, state, actions, sample):
        ranked = []
        for action in actions:
            endpoint = bench.geometry_rollout(
                state, *action, steps=self.edge_steps
            )[-1, :2]
            ranked.append((np.linalg.norm(endpoint-sample), action))
        ranked.sort(key=lambda item: item[0])
        return [action for _, action in ranked[:5]]

    def plan(self, state, history, goal, obstacles, y_bounds=None):
        planning_target = self._guide_point(
            state, goal, obstacles, y_bounds
        )
        nodes = [TreeNode(
            state=state.copy(), history=history.copy(), parent=-1,
            action=(0.0, 0.0), edge=np.empty((0, 6)),
            covariance=np.empty((0, 2, 2)), cost=0.0, depth=0,
        )]
        for _ in range(self.iterations):
            sample = self._sample(state, goal, obstacles, y_bounds)
            best = None
            for parent_index in self._nearest(nodes, sample):
                parent = nodes[parent_index]
                actions = self._geometric_rank(
                    parent.state,
                    self._primitives(parent.state, obstacles, y_bounds),
                    sample,
                )
                for action in actions:
                    trajectory, covariance, next_history = self._predict(parent, action)
                    safe, clearances = self._edge_is_safe(
                        trajectory, covariance, obstacles, y_bounds
                    )
                    if not safe:
                        continue
                    length = np.linalg.norm(np.diff(
                        np.vstack([parent.state[:2], trajectory[:, :2]]), axis=0
                    ), axis=1).sum()
                    risk_cost = 0.03 * np.mean(1.0 / np.maximum(clearances, 0.05))
                    smooth_cost = 0.15 * abs(action[1] - parent.action[1])
                    candidate_cost = parent.cost + length + risk_cost + smooth_cost
                    sample_distance = np.linalg.norm(trajectory[-1, :2] - sample)
                    score = sample_distance + 0.12 * candidate_cost
                    if best is None or score < best[0]:
                        best = (
                            score, parent_index, action, trajectory, covariance,
                            next_history, candidate_cost,
                        )
            if best is None:
                continue
            _, parent_index, action, trajectory, covariance, next_history, cost = best
            parent = nodes[parent_index]
            nodes.append(TreeNode(
                state=trajectory[-1].copy(), history=next_history,
                parent=parent_index, action=action, edge=trajectory,
                covariance=covariance, cost=cost, depth=parent.depth+1,
            ))

        if len(nodes) == 1:
            self.last_tree, self.last_path = nodes, [0]
            # A deterministic safety fallback prevents deadlock when all
            # sampled tree branches are rejected by the risk envelope.
            desired = math.atan2(
                planning_target[1]-state[1], planning_target[0]-state[0]
            )
            heading_error = bench.wrap(desired-state[2])
            action = (
                0.25,
                float(np.clip(1.2*heading_error, -bench.MAX_W, bench.MAX_W)),
            )
            return action, {
                "nodes": 1,
                "risk_radius": self.base_margin,
                "fallback": 1,
            }

        def terminal_score(node):
            distance = np.linalg.norm(node.state[:2] - planning_target)
            progress_reward = 0.30 * node.depth
            heading = math.atan2(
                planning_target[1]-node.state[1],
                planning_target[0]-node.state[0],
            )
            heading_error = abs(bench.wrap(heading-node.state[2]))
            return (
                distance + 0.10*node.cost + 0.25*heading_error
                - progress_reward
            )

        best_index = min(range(1, len(nodes)), key=lambda index: terminal_score(nodes[index]))
        path = []
        cursor = best_index
        while cursor >= 0:
            path.append(cursor)
            cursor = nodes[cursor].parent
        path.reverse()
        first = nodes[path[1]]
        max_variance = max(
            float(np.linalg.eigvalsh(cov).max()) for cov in first.covariance
        )
        self.last_tree, self.last_path = nodes, path
        return first.action, {
            "nodes": len(nodes),
            "risk_radius": self.base_margin + self.uncertainty_scale * math.sqrt(max(max_variance, 0.0)),
            "fallback": 0,
        }


def update_history(history, state, left, right):
    row = np.array([
        left, right, (right-left)*bench.THRUSTER_ARM, *state[3:6]
    ])
    return np.vstack([history, row])[-HISTORY_STEPS:]


def run_rrt_closed_loop(planner, scenario, seed, replan_steps=10):
    state = scenario.start.copy()
    plant = bench.perturbed_plant(seed)
    history = ParlEnsemble.empty_history()
    trajectory = [state.copy()]
    applied_action = (0.0, 0.0)
    target_action = (0.0, 0.0)
    planning_times, tree_sizes, risk_radii, energies = [], [], [], []
    fallback_count = 0
    collision = False
    success = False
    max_steps = int(bench.MAX_TIME / bench.DT)

    for step in range(max_steps):
        if step % replan_steps == 0:
            local_goal = bench.navigation_goal(scenario, state[:2])
            obstacle_clearance = bench.clearance(
                state[:2], scenario.obstacles, scenario.y_bounds
            )
            goal_heading = math.atan2(
                local_goal[1]-state[1], local_goal[0]-state[0]
            )
            heading_error = bench.wrap(goal_heading-state[2])
            # Tree search is only needed near constraints.  In open water the
            # same low-level controller follows the local goal directly.
            if obstacle_clearance > 6.0 and abs(heading_error) < 0.45:
                target_action = (
                    bench.MAX_V,
                    float(np.clip(0.9*heading_error, -bench.MAX_W, bench.MAX_W)),
                )
                diagnostics = {"nodes": 1, "risk_radius": planner.base_margin}
                planning_times.append(0.0)
            else:
                started = time.perf_counter()
                history_stats = planner.ensemble.thrust_domain_stats(history)
                history_ready = (
                    len(history) >= HISTORY_STEPS
                    and history_stats["ood_samples"] == 0
                )
                if planner.predictor == "parl" and not history_ready:
                    target_action = (
                        bench.CRUISE_V,
                        float(np.clip(
                            0.9 * heading_error, -bench.MAX_W, bench.MAX_W
                        )),
                    )
                    diagnostics = {
                        "nodes": 1,
                        "risk_radius": planner.base_margin,
                        "fallback": 1,
                    }
                else:
                    planner.domain_fallbacks = 0
                    target_action, diagnostics = planner.plan(
                        state, history, local_goal,
                        scenario.obstacles, scenario.y_bounds
                    )
                    diagnostics["fallback"] = (
                        diagnostics.get("fallback", 0)
                        + planner.domain_fallbacks
                    )
                planning_times.append((time.perf_counter()-started)*1000.0)
            tree_sizes.append(diagnostics["nodes"])
            risk_radii.append(diagnostics["risk_radius"])
            fallback_count += diagnostics.get("fallback", 0)
            if np.linalg.norm(state[:2]-scenario.goal) < bench.GOAL_APPROACH_DISTANCE:
                target_action = bench.terminal_guidance_action(
                    state, scenario.goal, scenario.current
                )
        applied_action = bench.limit_action(applied_action, target_action)
        left, right = bench.allocate_thrust(state, *applied_action)
        state = bench.dynamics_step(
            state, left, right, plant, bench.DT, scenario.current
        )
        history = update_history(history, state, left, right)
        trajectory.append(state.copy())
        energies.append((left*left + right*right)*bench.DT)
        if bench.clearance(state[:2], scenario.obstacles, scenario.y_bounds) < 0.0:
            collision = True
            break
        if bench.goal_reached(state, scenario.goal):
            success = True
            break

    trajectory = np.asarray(trajectory)
    path_length = float(np.linalg.norm(np.diff(trajectory[:, :2], axis=0), axis=1).sum())
    straight = float(np.linalg.norm(scenario.goal-scenario.start[:2]))
    remaining = float(np.linalg.norm(trajectory[-1, :2]-scenario.goal)) if success else 0.0
    adjusted = max(path_length+remaining, straight)
    clearances = np.array([
        bench.clearance(item[:2], scenario.obstacles, scenario.y_bounds)
        for item in trajectory
    ])
    metrics = {
        "algorithm": planner.name,
        "scenario": scenario.name,
        "seed": seed,
        "success": int(success),
        "collision": int(collision),
        "timeout": int(not success and not collision),
        "spl": straight/adjusted if success else 0.0,
        "min_clearance_m": float(clearances.min()),
        "mean_clearance_m": float(clearances.mean()),
        "path_length_m": path_length,
        "travel_time_s": (len(trajectory)-1)*bench.DT,
        "energy_per_m": float(np.sum(energies)/max(path_length, 1e-9)),
        "mean_planning_ms": float(np.mean(planning_times)),
        "p95_planning_ms": float(np.quantile(planning_times, 0.95)),
        "mean_tree_nodes": float(np.mean(tree_sizes)),
        "mean_risk_radius_m": float(np.mean(risk_radii)),
        "fallback_count": fallback_count,
    }
    return trajectory, metrics


def plot_scenario(output_dir, scenario, trajectories):
    fig, axis = plt.subplots(figsize=(9.0, 4.5))
    colors = {
        "U-PARL-MP-RRT": "#0072B2",
        "PARL-MP-RRT": "#E69F00",
        "Physics-MP-RRT": "#009E73",
        "DWA": "#D55E00",
    }
    for name, trajectory in trajectories.items():
        axis.plot(trajectory[:, 0], trajectory[:, 1], label=name,
                  color=colors.get(name), linewidth=2.0)
    for ox, oy, radius in scenario.obstacles:
        axis.add_patch(plt.Circle((ox, oy), radius, color="0.25", alpha=0.75))
        axis.add_patch(plt.Circle(
            (ox, oy), radius+bench.SHIP_RADIUS,
            fill=False, color="0.55", linestyle="--",
        ))
    if scenario.y_bounds is not None:
        axis.axhline(scenario.y_bounds[0], color="black", linewidth=1.2)
        axis.axhline(scenario.y_bounds[1], color="black", linewidth=1.2)
    axis.scatter(*scenario.start[:2], marker="o", color="#009E73", zorder=5)
    axis.scatter(*scenario.goal, marker="*", s=130, color="#D55E00", zorder=5)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir/f"trajectories_{scenario.name}.png", dpi=240)
    fig.savefig(output_dir/f"trajectories_{scenario.name}.pdf")
    plt.close(fig)


def selected_scenarios(name, seed):
    items = bench.scenarios(seed)
    return items if name == "all" else [item for item in items if item.name == name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument(
        "--scenario", choices=["all", "staggered", "narrow", "current", "gated"],
        default="staggered",
    )
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--ensemble-size", type=int, default=1)
    parser.add_argument(
        "--online-ensemble", action="store_true",
        help="compute covariance from online models instead of the Chapter 2 profile",
    )
    parser.add_argument("--edge-steps", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-dwa", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensemble = ParlEnsemble(
        args.ensemble_size, args.device, use_profile=not args.online_ensemble
    )
    rows = []
    example_runs = {}
    for seed in range(args.seeds):
        for scenario in selected_scenarios(args.scenario, seed):
            trajectories = {}
            planners = [
                MotionPrimitiveRRT(
                    ensemble, "parl", 1.0, args.iterations, args.edge_steps,
                    args.max_depth, seed*100+1,
                ),
                MotionPrimitiveRRT(
                    ensemble, "parl", 0.0, args.iterations, args.edge_steps,
                    args.max_depth, seed*100+2,
                ),
                MotionPrimitiveRRT(
                    ensemble, "physics", 0.0, args.iterations, args.edge_steps,
                    args.max_depth, seed*100+3,
                ),
            ]
            for planner in planners:
                trajectory, metrics = run_rrt_closed_loop(
                    planner, scenario, seed, args.replan_steps
                )
                trajectories[planner.name] = trajectory
                rows.append(metrics)
                print(metrics, flush=True)
            if not args.skip_dwa:
                controller = bench.DWAController(
                    alternating_passages=scenario.name in ("staggered", "gated")
                )
                trajectory, metrics = bench.simulate(controller, scenario, seed)
                trajectories["DWA"] = trajectory
                rows.append(metrics)
                print(metrics, flush=True)
            if seed == 0:
                example_runs[scenario.name] = (scenario, trajectories)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_DIR/"metrics_raw.csv", index=False)
    numeric = [
        "success", "collision", "timeout", "spl", "min_clearance_m",
        "path_length_m", "travel_time_s", "energy_per_m", "mean_planning_ms",
    ]
    summary = frame.groupby(["algorithm", "scenario"])[numeric].agg(["mean", "std"])
    summary.to_csv(OUTPUT_DIR/"metrics_summary.csv")
    for scenario, trajectories in example_runs.values():
        plot_scenario(OUTPUT_DIR, scenario, trajectories)
    print(f"results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
