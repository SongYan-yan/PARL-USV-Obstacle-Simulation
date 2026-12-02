#!/usr/bin/env python3
"""ICRA导向的USV闭环避障对比与关键消融实验。"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from project_paths import CONFIG_DIR, PARL_ROS_PACKAGE, RESULTS_ROOT


DT = 0.1
REPLAN_STEPS = 5
HORIZON_STEPS = 30
SHIP_RADIUS = 0.5
GOAL_TOLERANCE = 0.30
GOAL_SPEED_TOLERANCE = 0.30
GOAL_APPROACH_DISTANCE = 4.00
GOAL_APPROACH_GAIN = 0.25
GOAL_APPROACH_MAX_SPEED = 0.16
GOAL_ALIGN_SPEED = 0.18
GOAL_ALIGN_SPEED_HYSTERESIS = 0.22
GOAL_ALIGN_TOLERANCE = 0.12
# During final approach the forward-only vessel must keep steering while it
# moves. Re-enter alignment only when the goal is largely behind the beam;
# braking for a modest heading error makes the boat miss laterally.
GOAL_REALIGN_TOLERANCE = 1.20
GOAL_BRAKE_TARGET_RADIUS = 0.15
GOAL_MAX_YAW_RATE = 0.12
GOAL_BRAKING_DECEL = 0.18
GOAL_REACTION_TIME = 0.20
MAX_TIME = 90.0
THRUSTER_ARM = 0.19
ACTUATOR_THRUST_MIN_N = 0.0
ACTUATOR_THRUST_MAX_N = 12.0
SURGE_KP = 10.0
SURGE_KI = 1.50
YAW_RATE_KP = 4.0
YAW_RATE_KI = 0.50
SURGE_INTEGRAL_LIMIT = 2.0
YAW_RATE_INTEGRAL_LIMIT = 0.25
LINEAR_ACCEL_LIMIT = 0.50
LINEAR_DECEL_LIMIT = 1.00
# 实船的0.05/0.20作用于规划w与速度方向角；本仿真w直接进入偏航
# 动力学，采用等效船体偏航设定斜率，避免把执行层慢化重复计算两次。
ANGULAR_ACCEL_LIMIT = 0.20
ANGULAR_DECEL_LIMIT = 0.40
CRUISE_V = 0.60
MAX_V = 1.00
MAX_W = 0.30
NOMINAL = {
    'mass': np.array([9.82, 17.39, 2.93]),
    'linear': np.array([4.61, 7.39, 2.53]),
    'quadratic': np.array([11.00, 33.63, 5.68]),
}
DEFAULT_IDENTIFIED_PLANT_CONFIG = (
    CONFIG_DIR / "identified_plant.json"
)

ALGORITHM_STYLES = {
    'Proposed-PARL': {'color': '#0072B2', 'linewidth': 2.7, 'linestyle': '-'},
    'Adaptive-Physics': {'color': '#009E73', 'linewidth': 1.8, 'linestyle': '--'},
    'Fixed-PARL': {'color': '#E69F00', 'linewidth': 1.8, 'linestyle': '-.'},
    'DWA': {'color': '#D55E00', 'linewidth': 1.7, 'linestyle': ':'},
    'MPC-Physics': {'color': '#CC79A7', 'linewidth': 1.7, 'linestyle': '--'},
    'APF': {'color': '#666666', 'linewidth': 1.6, 'linestyle': ':'},
}


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def move_towards(current, target, max_delta):
    return current + np.clip(target - current, -max_delta, max_delta)


def limit_action(applied_action, target_action, dt=DT):
    """复现实物控制节点的线速度/角速度指令斜率限制。"""
    current_v, current_w = applied_action
    target_v = float(np.clip(target_action[0], 0.0, MAX_V))
    target_w = float(np.clip(target_action[1], -MAX_W, MAX_W))
    v_rate = (
        LINEAR_ACCEL_LIMIT if target_v >= current_v else LINEAR_DECEL_LIMIT
    )
    limited_v = move_towards(current_v, target_v, v_rate * dt)
    releasing_turn = (
        current_w * target_w < 0.0 or abs(target_w) < abs(current_w)
    )
    angular_rate = (
        ANGULAR_DECEL_LIMIT if releasing_turn else ANGULAR_ACCEL_LIMIT
    )
    limited_w = move_towards(current_w, target_w, angular_rate * dt)
    return float(limited_v), float(limited_w)


class TerminalApproachController:
    """Shared brake-align-approach controller for forward-only thrusters."""

    def __init__(self):
        self.phase = "cruise"

    @staticmethod
    def _ground_velocity(state, current_xy):
        cos_yaw, sin_yaw = math.cos(state[2]), math.sin(state[2])
        return np.array([
            cos_yaw*state[3] - sin_yaw*state[4],
            sin_yaw*state[3] + cos_yaw*state[4],
        ]) + np.asarray(current_xy, dtype=float)

    def command(self, state, goal, target_action, current_xy=(0.0, 0.0)):
        delta = np.asarray(goal, dtype=float)-state[:2]
        distance = float(np.linalg.norm(delta))
        requested_v, requested_w = map(float, target_action)
        if self.phase == "cruise" and distance >= GOAL_APPROACH_DISTANCE:
            return requested_v, requested_w
        if self.phase == "cruise":
            self.phase = "brake"
        if distance < 1e-9:
            self.phase = "brake"
            return 0.0, 0.0

        desired_heading = math.atan2(delta[1], delta[0])
        heading_error = wrap(desired_heading-state[2])
        # A large differential-yaw request on forward-only thrusters creates
        # substantial positive surge even when the requested speed is small.
        # Limit terminal yaw so the low-level allocator can actually keep the
        # vessel below the arrival-speed threshold.
        yaw_rate = float(np.clip(
            1.4*heading_error, -GOAL_MAX_YAW_RATE, GOAL_MAX_YAW_RATE
        ))
        velocity_world = self._ground_velocity(state, current_xy)
        horizontal_speed = float(np.linalg.norm(velocity_world))

        # First coast without turning. A differential turn with forward-only
        # thrusters necessarily produces positive surge and cannot brake.
        if self.phase == "brake":
            if horizontal_speed > GOAL_ALIGN_SPEED:
                return 0.0, 0.0
            self.phase = "align"

        # Pulse the yaw command only at low speed. Hysteresis prevents the
        # align/brake phases from switching on every controller update.
        if self.phase == "align":
            if horizontal_speed > GOAL_ALIGN_SPEED_HYSTERESIS:
                self.phase = "brake"
                return 0.0, 0.0
            if abs(heading_error) > GOAL_ALIGN_TOLERANCE:
                return 0.0, yaw_rate
            self.phase = "approach"

        if self.phase == "approach" and abs(heading_error) > GOAL_REALIGN_TOLERANCE:
            self.phase = "align"
            return 0.0, 0.0

        stopping_distance = (
            horizontal_speed*GOAL_REACTION_TIME
            + horizontal_speed**2/(2.0*GOAL_BRAKING_DECEL)
        )
        if horizontal_speed > 1e-9:
            predicted_stop = (
                state[:2]
                + velocity_world/horizontal_speed*stopping_distance
            )
        else:
            predicted_stop = state[:2]
        predicted_stop_error = float(
            np.linalg.norm(predicted_stop-np.asarray(goal, dtype=float))
        )
        # Aim well inside the acceptance circle. The stopping projection is
        # intentionally stricter than GOAL_TOLERANCE because the identified
        # plant still has lateral velocity and parameter-fit uncertainty.
        if (
            distance <= GOAL_TOLERANCE
            or predicted_stop_error <= GOAL_BRAKE_TARGET_RADIUS
        ):
            self.phase = "brake"
            return 0.0, 0.0

        terminal_speed = min(
            GOAL_APPROACH_MAX_SPEED,
            max(0.0, GOAL_APPROACH_GAIN*distance),
        )
        alignment = max(0.0, math.cos(heading_error))
        return min(requested_v, terminal_speed)*alignment, yaw_rate


def goal_approach_action(state, goal, target_action, current_xy=(0.0, 0.0)):
    """Stateless compatibility wrapper used by focused unit tests."""
    return TerminalApproachController().command(
        state, goal, target_action, current_xy
    )


def terminal_guidance_action(state, goal, current_xy=(0.0, 0.0)):
    """Track a decaying ground-velocity target while rejecting steady current."""
    delta = np.asarray(goal, dtype=float) - state[:2]
    distance = float(np.linalg.norm(delta))
    if distance < 1e-9:
        desired_ground_velocity = np.zeros(2)
    else:
        ground_speed = min(CRUISE_V, GOAL_APPROACH_GAIN * distance)
        desired_ground_velocity = ground_speed * delta / distance
    desired_water_velocity = (
        desired_ground_velocity - np.asarray(current_xy, dtype=float)
    )
    desired_heading = math.atan2(
        desired_water_velocity[1], desired_water_velocity[0]
    )
    heading_error = wrap(desired_heading - state[2])
    alignment = max(0.0, math.cos(heading_error))
    speed = min(MAX_V, float(np.linalg.norm(desired_water_velocity))) * alignment
    yaw_rate = float(np.clip(1.4 * heading_error, -MAX_W, MAX_W))
    return speed, yaw_rate


def goal_reached(state, goal):
    distance = float(np.linalg.norm(state[:2] - goal))
    horizontal_speed = float(np.linalg.norm(state[3:5]))
    return (
        distance <= GOAL_TOLERANCE
        and horizontal_speed <= GOAL_SPEED_TOLERANCE
    )


def dynamics_step(state, thrust_left, thrust_right, params, dt, current_xy=(0.0, 0.0)):
    x, y, psi, u, v, r = state
    nu = np.array([u, v, r])
    m11 = params['mass'][0]
    coriolis = np.array([
        [0.0, 0.0, -m11 * v],
        [0.0, 0.0, m11 * u],
        [m11 * v, -m11 * u, 0.0],
    ])
    damping = np.diag(params['linear'] + params['quadratic'] * np.abs(nu))
    tau = np.array([
        thrust_left + thrust_right,
        0.0,
        (thrust_right - thrust_left) * THRUSTER_ARM,
    ])
    nu_dot = np.linalg.solve(
        np.diag(params['mass']), tau - coriolis @ nu - damping @ nu
    )
    nu_new = nu + nu_dot * dt
    rotation = np.array([
        [np.cos(psi), -np.sin(psi), 0.0],
        [np.sin(psi), np.cos(psi), 0.0],
        [0.0, 0.0, 1.0],
    ])
    eta_dot = rotation @ nu_new
    eta_dot[:2] += np.asarray(current_xy)
    eta_new = np.array([x, y, psi]) + eta_dot * dt
    eta_new[2] = wrap(eta_new[2])
    return np.concatenate([eta_new, nu_new])


def create_execution_plant(seed, mode="nominal", config_path=None):
    """Create the hidden plant without exposing it to planner rollouts.

    The identified environment always uses the frozen center estimate.  The
    bootstrap fits quantify identification uncertainty, but are not alternate
    simulation environments selected by an avoidance random seed.
    """
    if mode == "nominal":
        return perturbed_plant(seed)
    if mode != "identified":
        raise ValueError(f"unsupported execution plant: {mode}")
    from data_driven_plant import IdentifiedUSVPlant
    path = Path(config_path or DEFAULT_IDENTIFIED_PLANT_CONFIG)
    if not path.is_file():
        raise FileNotFoundError(
            f"identified plant config not found: {path}; run "
            "plant_identification.py first"
        )
    return IdentifiedUSVPlant.from_json(
        path, seed=seed, sample_parameters=False
    )


def execution_dynamics_step(
    plant, state, thrust_left, thrust_right, dt, current_xy=(0.0, 0.0)
):
    if hasattr(plant, "step"):
        return plant.step(
            state, thrust_left, thrust_right, dt, current_xy=current_xy
        )
    return dynamics_step(
        state, thrust_left, thrust_right, plant, dt, current_xy=current_xy
    )


def allocate_wrench(target_x, target_n, total_thrust_cap=None):
    """Allocate surge force and yaw moment to forward-only thrusters."""
    left = 0.5 * (target_x - target_n / THRUSTER_ARM)
    right = 0.5 * (target_x + target_n / THRUSTER_ARM)
    thrust = np.clip(
        np.array([left, right], dtype=float),
        ACTUATOR_THRUST_MIN_N,
        ACTUATOR_THRUST_MAX_N,
    )
    if total_thrust_cap is not None:
        cap = float(total_thrust_cap)
        if not np.isfinite(cap) or cap < 0.0:
            raise ValueError("total_thrust_cap must be finite and non-negative")
        total = float(thrust.sum())
        if total > cap and total > 0.0:
            thrust *= cap / total
    return float(thrust[0]), float(thrust[1])


class VelocityPIController:
    """Shared surge/yaw-rate PI controller with conditional anti-windup."""

    def __init__(self, surge_integral=0.0, yaw_integral=0.0):
        self.surge_integral = float(surge_integral)
        self.yaw_integral = float(yaw_integral)

    def snapshot(self):
        return self.surge_integral, self.yaw_integral

    @classmethod
    def from_snapshot(cls, snapshot=None):
        return cls(*(snapshot or (0.0, 0.0)))

    @staticmethod
    def _wrench(state, v_cmd, w_cmd, params, surge_i, yaw_i):
        u, _, r = state[3:6]
        surge_error = v_cmd-u
        yaw_error = w_cmd-r
        target_x = (
            params['linear'][0]*v_cmd
            + params['quadratic'][0]*abs(v_cmd)*v_cmd
            + SURGE_KP*surge_error
            + SURGE_KI*surge_i
        )
        target_n = (
            params['linear'][2]*w_cmd
            + params['quadratic'][2]*abs(w_cmd)*w_cmd
            + YAW_RATE_KP*yaw_error
            + YAW_RATE_KI*yaw_i
        )
        return target_x, target_n, surge_error, yaw_error

    def command(
        self, state, v_cmd, w_cmd, params=NOMINAL, dt=DT,
        total_thrust_cap=None, update=True,
    ):
        target_x, target_n, surge_error, yaw_error = self._wrench(
            state, v_cmd, w_cmd, params,
            self.surge_integral, self.yaw_integral,
        )
        if not update:
            return allocate_wrench(target_x, target_n, total_thrust_cap)

        candidate_surge = float(np.clip(
            self.surge_integral+surge_error*dt,
            -SURGE_INTEGRAL_LIMIT, SURGE_INTEGRAL_LIMIT,
        ))
        candidate_yaw = float(np.clip(
            self.yaw_integral+yaw_error*dt,
            -YAW_RATE_INTEGRAL_LIMIT, YAW_RATE_INTEGRAL_LIMIT,
        ))
        candidate_x, candidate_n, _, _ = self._wrench(
            state, v_cmd, w_cmd, params, candidate_surge, candidate_yaw,
        )
        left, right = allocate_wrench(
            candidate_x, candidate_n, total_thrust_cap
        )
        achieved_x = left+right
        achieved_n = (right-left)*THRUSTER_ARM
        surge_saturated = not np.isclose(achieved_x, candidate_x, atol=1e-9)
        yaw_saturated = not np.isclose(achieved_n, candidate_n, atol=1e-9)
        if not surge_saturated:
            self.surge_integral = candidate_surge
        if not yaw_saturated:
            self.yaw_integral = candidate_yaw
        if surge_saturated or yaw_saturated:
            target_x, target_n, _, _ = self._wrench(
                state, v_cmd, w_cmd, params,
                self.surge_integral, self.yaw_integral,
            )
            left, right = allocate_wrench(
                target_x, target_n, total_thrust_cap
            )
        return left, right


def allocate_thrust(
    state, v_cmd, w_cmd, params=NOMINAL, total_thrust_cap=None
):
    """Stateless compatibility allocation; closed loops use VelocityPIController."""
    return VelocityPIController().command(
        state, v_cmd, w_cmd, params=params,
        total_thrust_cap=total_thrust_cap, update=False,
    )


def clearance(position, obstacles, y_bounds=None):
    values = [
        np.linalg.norm(position - np.array([ox, oy])) - radius - SHIP_RADIUS
        for ox, oy, radius in obstacles
    ]
    if y_bounds is not None:
        lower, upper = y_bounds
        values.extend([
            position[1] - lower - SHIP_RADIUS,
            upper - position[1] - SHIP_RADIUS,
        ])
    return min(values) if values else 100.0


def shared_pass_sign(state, goal, obstacles, alternating, default_sign):
    """返回所有算法共享的当前通行侧，避免比较不同同伦路径。"""
    if not alternating:
        return float(default_sign)
    cos_yaw, sin_yaw = math.cos(-state[2]), math.sin(-state[2])
    front = []
    for obstacle_id, (ox, oy, radius) in enumerate(obstacles):
        dx, dy = ox - state[0], oy - state[1]
        body_x = dx * cos_yaw - dy * sin_yaw
        body_y = dx * sin_yaw + dy * cos_yaw
        surface = math.hypot(dx, dy) - radius - SHIP_RADIUS
        if body_x > 0.0 and abs(body_y) < 4.5 and surface < 5.0:
            front.append((body_x, obstacle_id, oy))
    if not front:
        return float(default_sign)
    _, _, obstacle_y = min(front)
    offset = obstacle_y - goal[1]
    if offset > 0.15:
        return -1.0
    if offset < -0.15:
        return 1.0
    return float(default_sign)


def geometry_rollout(state, v_cmd, w_cmd, steps=HORIZON_STEPS):
    result = []
    pred = state.copy()
    for _ in range(steps):
        pred[2] = wrap(pred[2] + w_cmd * DT)
        pred[0] += v_cmd * math.cos(pred[2]) * DT
        pred[1] += v_cmd * math.sin(pred[2]) * DT
        pred[3] = v_cmd
        pred[4] = 0.0
        pred[5] = w_cmd
        result.append(pred.copy())
    return np.asarray(result)


def physics_rollout(state, v_cmd, w_cmd, steps=HORIZON_STEPS):
    result = []
    pred = state.copy()
    for _ in range(steps):
        left, right = allocate_thrust(pred, v_cmd, w_cmd)
        pred = dynamics_step(pred, left, right, NOMINAL, DT)
        result.append(pred.copy())
    return np.asarray(result)


def dwa_dynamic_rollout(
    state, target_action, initial_action=(0.0, 0.0),
    controller_snapshot=(0.0, 0.0), steps=HORIZON_STEPS,
):
    """Predict a DWA primitive through the same slew, PI and thrust chain."""
    result = []
    pred = np.asarray(state, dtype=float).copy()
    applied = tuple(map(float, initial_action))
    controller = VelocityPIController.from_snapshot(controller_snapshot)
    for _ in range(steps):
        applied = limit_action(applied, target_action)
        left, right = controller.command(pred, *applied)
        pred = dynamics_step(pred, left, right, NOMINAL, DT)
        result.append(pred.copy())
    return np.asarray(result)


def score_trajectory(
        traj, state, goal, obstacles, previous_w,
        encourage_route_recovery=False, y_bounds=None,
        prediction_clearance_margin=0.0):
    min_clearance = min(
        clearance(point[:2], obstacles, y_bounds) for point in traj
    )
    if min_clearance < prediction_clearance_margin:
        # Preserve ordering among infeasible candidates so DWA can still
        # select the safest braking/escape primitive when all are constrained.
        return -1e6 + 1000.0 * min_clearance
    initial_distance = np.linalg.norm(state[:2] - goal)
    final_distance = np.linalg.norm(traj[-1, :2] - goal)
    progress = np.clip((initial_distance - final_distance) / 2.0, -1.0, 1.0)
    goal_heading = math.atan2(goal[1] - traj[-1, 1], goal[0] - traj[-1, 0])
    heading = 1.0 - abs(wrap(goal_heading - traj[-1, 2])) / np.pi
    safety = np.clip(
        (min_clearance - prediction_clearance_margin) / 2.0, 0.0, 1.0
    )
    smooth = math.exp(-3.0 * abs(traj[0, 5] - previous_w))
    if encourage_route_recovery:
        # 交错场景中轻量鼓励轨迹在换边后回到中心航线。
        cross_track = np.mean(np.abs(traj[:, 1] - goal[1]))
        route = math.exp(-0.45 * cross_track)
        return (
            0.32 * safety
            + 0.28 * heading
            + 0.15 * progress
            + 0.15 * smooth
            + 0.10 * route
        )
    # 与实船params.yaml中的Safety/Goal/Progress/Smooth权重一致。
    return 0.35 * safety + 0.35 * heading + 0.15 * progress + 0.15 * smooth


class ParlBackend:
    def __init__(self):
        source = PARL_ROS_PACKAGE
        if not (source / 'scripts/parl_predictor.py').exists():
            raise FileNotFoundError(
                'PARL ROS package not found at '
                f'{source}. Set PARL_USV_ROS_PACKAGE to its usv_control path.'
            )
        sys.path.insert(0, str(source / 'scripts'))
        from parl_predictor import PARLShortPredictor
        from physics_model import PhysicsModel
        self.predictor = PARLShortPredictor(
            str(source / 'models/best_concat_model_10_60_seed42.pth'),
            str(source / 'models/baseline_normalizer_10_60.pkl'),
            pred_steps=HORIZON_STEPS,
            dt=DT,
        )
        # 训练残差标签由2.53/5.68物理先验生成；仿真中显式保持一致。
        self.predictor.physics = PhysicsModel(
            mass=[9.82, 17.39], inertia=2.93,
            linear_damping=[4.61, 7.39, 2.53],
            quadratic_damping=[11.00, 33.63, 5.68],
        )

    def update_history(self, state, left, right):
        self.predictor.update_history(state, left, right)

    def rollout(self, state, v_cmd, w_cmd):
        pred = state.copy()
        left_seq = np.zeros(HORIZON_STEPS)
        right_seq = np.zeros(HORIZON_STEPS)
        for index in range(HORIZON_STEPS):
            left, right = allocate_thrust(pred, v_cmd, w_cmd)
            left_seq[index], right_seq[index] = left, right
            pred = dynamics_step(pred, left, right, NOMINAL, DT)
        return self._paper_consistent_predict(state, left_seq, right_seq)

    def _paper_consistent_predict(self, state, left_seq, right_seq):
        """复现论文工程的融合顺序，避免把残差递归反馈进物理先验。"""
        import torch

        predictor = self.predictor
        if not predictor.history_initialized:
            first_moment = (right_seq[0] - left_seq[0]) * THRUSTER_ARM
            first_feature = np.array([
                left_seq[0], right_seq[0], first_moment,
                state[3], state[4], state[5],
            ])
            predictor.history = np.tile(first_feature, (predictor.seq_len, 1))
            predictor.history_initialized = True

        control_seq = np.column_stack([
            left_seq,
            right_seq,
            (right_seq - left_seq) * THRUSTER_ARM,
        ])
        hist_norm = predictor.normalizer.normalize_historical_features(
            predictor.history
        )
        ctrl_norm = predictor.normalizer.normalize_control_input(control_seq)
        hist_tensor = torch.as_tensor(
            hist_norm, dtype=torch.float32, device=predictor.device
        ).unsqueeze(0)
        ctrl_tensor = torch.as_tensor(
            ctrl_norm, dtype=torch.float32, device=predictor.device
        ).unsqueeze(0)
        with torch.no_grad():
            residual_norm = predictor.model(hist_tensor, ctrl_tensor)
        residuals = predictor.normalizer.denormalize_residuals_to_original(
            residual_norm.squeeze(0).cpu().numpy()
        )[:HORIZON_STEPS]

        # 论文工程先独立滚动纯物理轨迹，不把AI修正反馈到下一物理步。
        physics_states = []
        physics_state = state.copy()
        for left, right in zip(left_seq, right_seq):
            eta_new, nu_new = predictor.physics.update(
                physics_state[:3], physics_state[3:6],
                predictor.physics.propulsion_forces(left, right), DT,
            )
            physics_state = np.concatenate([eta_new, nu_new])
            physics_states.append(physics_state.copy())

        corrected_states = []
        corrected_eta = state[:3].copy()
        for index, physics_state in enumerate(physics_states):
            corrected_nu = physics_state[3:6] + residuals[index]
            psi = corrected_eta[2]
            rotation = np.array([
                [math.cos(psi), -math.sin(psi), 0.0],
                [math.sin(psi), math.cos(psi), 0.0],
                [0.0, 0.0, 1.0],
            ])
            corrected_eta = corrected_eta + rotation @ corrected_nu * DT
            corrected_eta[2] = wrap(corrected_eta[2])
            corrected_states.append(np.concatenate([
                corrected_eta.copy(), corrected_nu,
            ]))
        return np.asarray(corrected_states)


class CandidateController:
    def __init__(self, name, predictor='physics', parl_backend=None,
                 adaptive=True, alternating_passages=False,
                 preferred_pass_sign=1.0):
        self.name = name
        self.predictor = predictor
        self.parl_backend = parl_backend
        self.adaptive = adaptive
        self.alternating_passages = alternating_passages
        self.preferred_pass_sign = float(preferred_pass_sign)
        self.previous_action = (0.0, 0.0)
        self.avoid_sign = 0.0
        self.active_obstacle_id = None
        self.y_bounds = None
        self.passage_guided = False
        self.prediction_clearance_margin = 0.0
        self.enforce_preferred_turn = False
        self.guidance_bias_scale = 0.35
        self.reference = None

    def set_environment(self, scenario):
        self.y_bounds = scenario.y_bounds
        self.passage_guided = bool(scenario.waypoints)

    def update_history(self, state, left, right):
        if self.parl_backend is not None:
            self.parl_backend.update_history(state, left, right)

    def scoring_goal(
        self, state, goal, obstacles, preferred_sign, guidance_strength
    ):
        return np.asarray(goal, dtype=float)

    def trajectory_guidance_score(self, trajectory, state):
        return 0.0

    def set_applied_action(self, action):
        self.previous_action = action

    def set_reference(self, reference):
        self.reference = (
            None if reference is None else np.asarray(reference, dtype=float)
        )

    def candidate_actions(self, state, obstacles):
        if not self.adaptive:
            # 固定基元消融：候选集不随障碍物距离变化。
            return [
                (CRUISE_V, 0.0), (MAX_V, 0.0),
                (0.80, 0.15), (0.80, -0.15),
                (CRUISE_V, 0.30), (CRUISE_V, -0.30),
            ]

        nearest = clearance(state[:2], obstacles, self.y_bounds)
        if nearest <= 1.5:
            turn_scale = 0.30
            speed_factor = 0.85
        elif nearest >= 5.0:
            turn_scale = 0.08
            speed_factor = 1.00
        else:
            ratio = (nearest - 1.5) / (5.0 - 1.5)
            turn_scale = 0.08 + (0.30 - 0.08) * (1.0 - ratio) ** 1.5
            speed_factor = 0.85 + 0.15 * ratio

        base_speed = max(CRUISE_V, MAX_V * speed_factor)
        magnitudes = turn_scale * np.linspace(0.30, 1.00, 3)
        actions = [(base_speed, 0.0), (CRUISE_V, 0.0)]
        actions.extend((base_speed, float(value)) for value in magnitudes)
        actions.extend((base_speed, float(-value)) for value in magnitudes)
        return actions

    def plan(self, state, goal, obstacles):
        best_action = (0.0, 0.0)
        best_score = -np.inf
        preferred_sign = 0.0
        guidance_strength = 0.0
        cos_yaw, sin_yaw = math.cos(-state[2]), math.sin(-state[2])
        if self.passage_guided:
            # 狭窄门场景由所有算法共享的局部航路点确定通道，不再叠加
            # 单侧绕障偏置，否则会把轨迹从门中心推向一侧障碍物。
            self.avoid_sign = 0.0
            self.active_obstacle_id = None
        elif self.alternating_passages:
            front_obstacles = []
            for obstacle_id, (ox, oy, radius) in enumerate(obstacles):
                dx, dy = ox - state[0], oy - state[1]
                body_x = dx * cos_yaw - dy * sin_yaw
                body_y = dx * sin_yaw + dy * cos_yaw
                surface = math.hypot(dx, dy) - radius - SHIP_RADIUS
                if body_x > 0.0 and abs(body_y) < 4.5 and surface < 5.0:
                    front_obstacles.append(
                        (body_x, obstacle_id, body_y, surface, oy)
                    )

            if front_obstacles:
                # 通过当前障碍后为下一障碍重新选边，形成可实现的S形。
                body_x, obstacle_id, body_y, surface, obstacle_y = min(
                    front_obstacles
                )
                if obstacle_id != self.active_obstacle_id:
                    self.active_obstacle_id = obstacle_id
                    route_offset = obstacle_y - goal[1]
                    if route_offset > 0.15:
                        self.avoid_sign = -1.0
                    elif route_offset < -0.15:
                        self.avoid_sign = 1.0
                    else:
                        self.avoid_sign = 1.0
                preferred_sign = self.avoid_sign
                guidance_strength = (5.0 - surface) / 5.0
            else:
                self.avoid_sign = 0.0
                self.active_obstacle_id = None
        else:
            # 其余场景保留原始的持续绕行侧选择，避免密集障碍中频繁换边。
            for ox, oy, radius in obstacles:
                dx, dy = ox - state[0], oy - state[1]
                body_x = dx * cos_yaw - dy * sin_yaw
                body_y = dx * sin_yaw + dy * cos_yaw
                surface = math.hypot(dx, dy) - radius - SHIP_RADIUS
                if body_x > 0.0 and abs(body_y) < 3.0 and surface < 5.0:
                    if self.avoid_sign == 0.0:
                        # 所有算法使用同一公开的通行侧约束，避免轨迹差异
                        # 被不同同伦路径混淆。+1为图中上侧/左转。
                        self.avoid_sign = self.preferred_pass_sign
                    preferred_sign = self.avoid_sign
                    guidance_strength = max(
                        guidance_strength, (5.0 - surface) / 5.0
                    )
            if guidance_strength == 0.0:
                self.avoid_sign = 0.0
        score_goal = self.scoring_goal(
            state, goal, obstacles, preferred_sign, guidance_strength
        )
        for v_cmd, w_cmd in self.candidate_actions(state, obstacles):
            if (
                self.enforce_preferred_turn
                and preferred_sign != 0.0
                and guidance_strength > 0.05
                and preferred_sign * w_cmd < -1e-9
            ):
                continue
            if self.predictor == 'geometry':
                traj = geometry_rollout(state, v_cmd, w_cmd)
            elif self.predictor == 'dwa_dynamic':
                traj = self.rollout(state, (v_cmd, w_cmd))
            elif self.predictor == 'parl':
                traj = self.parl_backend.rollout(state, v_cmd, w_cmd)
            else:
                traj = physics_rollout(state, v_cmd, w_cmd)
            score = score_trajectory(
                traj, state, score_goal, obstacles, self.previous_action[1],
                encourage_route_recovery=self.alternating_passages,
                y_bounds=self.y_bounds,
                prediction_clearance_margin=self.prediction_clearance_margin,
            )
            score += self.trajectory_guidance_score(traj, state)
            if preferred_sign != 0.0:
                score += (
                    self.guidance_bias_scale * guidance_strength
                    * preferred_sign * w_cmd / 0.30
                )
                if abs(w_cmd) < 0.05:
                    score -= 0.20 * guidance_strength
            if score > best_score:
                best_score = score
                best_action = (v_cmd, w_cmd)
        return best_action


class DWAController(CandidateController):
    def __init__(self, alternating_passages=False, preferred_pass_sign=1.0):
        super().__init__(
            'DWA', predictor='dwa_dynamic', adaptive=False,
            alternating_passages=alternating_passages,
            preferred_pass_sign=preferred_pass_sign,
        )
        self.controller_snapshot = (0.0, 0.0)
        self.prediction_clearance_margin = 0.30
        # The global reference already fixes the homotopy class. Applying a
        # second obstacle-side bias can oppose that route in staggered scenes.
        self.guidance_bias_scale = 0.0

    def set_prediction_control_state(self, snapshot):
        self.controller_snapshot = tuple(map(float, snapshot))

    def candidate_actions(self, state, obstacles):
        current_v, current_w = self.previous_action
        control_period = REPLAN_STEPS * DT
        min_speed = max(0.0, current_v - LINEAR_DECEL_LIMIT * control_period)
        max_speed = min(MAX_V, current_v + LINEAR_ACCEL_LIMIT * control_period)
        min_turn = max(-MAX_W, current_w - ANGULAR_ACCEL_LIMIT * control_period)
        max_turn = min(MAX_W, current_w + ANGULAR_ACCEL_LIMIT * control_period)
        moving_min = min(max_speed, max(0.15, min_speed))
        speeds = np.linspace(moving_min, max_speed, 3)
        turns = np.linspace(min_turn, max_turn, 5)
        actions = [
            (float(speed), float(turn))
            for speed in np.unique(speeds)
            for turn in np.unique(np.append(turns, 0.0))
        ]
        # A forward-only twin-thruster vessel cannot execute an in-place turn:
        # clipping its negative thruster would still create surge. Keep only
        # the physically meaningful full-stop primitive at zero speed.
        actions.append((0.0, 0.0))
        return actions

    def rollout(self, state, action):
        return dwa_dynamic_rollout(
            state, action,
            initial_action=self.previous_action,
            controller_snapshot=self.controller_snapshot,
        )

    def plan(self, state, goal, obstacles):
        if self.reference is None or not len(self.reference):
            return super().plan(state, goal, obstacles)

        start = int(np.argmin(
            np.linalg.norm(self.reference-state[:2], axis=1)
        ))
        best = None
        for action in self.candidate_actions(state, obstacles):
            trajectory = self.rollout(state, action)
            cursor = start
            indices = []
            for point in trajectory[:, :2]:
                remaining = self.reference[cursor:]
                cursor += int(np.argmin(
                    np.linalg.norm(remaining-point, axis=1)
                ))
                indices.append(cursor)
            targets = self.reference[np.asarray(indices)]
            tracking = float(np.mean(np.sum(
                (trajectory[:, :2]-targets)**2, axis=1
            )))
            lookahead = min(start+20, len(self.reference)-1)
            terminal = float(np.linalg.norm(
                trajectory[-1, :2]-self.reference[lookahead]
            ))
            heading_index = min(cursor+5, len(self.reference)-1)
            heading = math.atan2(
                self.reference[heading_index, 1]-trajectory[-1, 1],
                self.reference[heading_index, 0]-trajectory[-1, 0],
            )
            heading_error = abs(wrap(heading-trajectory[-1, 2]))
            clearances = np.asarray([
                clearance(point[:2], obstacles, self.y_bounds)
                for point in trajectory
            ])
            risk_clearance = clearances-self.prediction_clearance_margin
            collision_cost = 1.0e4 if np.any(risk_clearance < 0.0) else 0.0
            safety_cost = 0.35/max(float(np.min(risk_clearance)), 0.04)
            if cursor > start:
                progress = float(np.linalg.norm(
                    np.diff(self.reference[start:cursor+1], axis=0), axis=1
                ).sum())
            else:
                progress = 0.0
            effort = (
                0.08*action[1]**2
                + 0.03*(CRUISE_V-action[0])**2
                + 0.10*(action[1]-self.previous_action[1])**2
            )
            cost = (
                tracking + 0.45*terminal + 0.65*heading_error
                + safety_cost + effort + collision_cost - 0.55*progress
            )
            if best is None or cost < best[0]:
                best = (cost, action)
        return best[1]

    def scoring_goal(
        self, state, goal, obstacles, preferred_sign, guidance_strength
    ):
        if self.reference is not None and len(self.reference):
            distances = np.linalg.norm(self.reference-state[:2], axis=1)
            nearest = int(np.argmin(distances))
            lookahead = nearest
            distance = 0.0
            while lookahead+1 < len(self.reference) and distance < 2.5:
                distance += float(np.linalg.norm(
                    self.reference[lookahead+1]-self.reference[lookahead]
                ))
                lookahead += 1
            return self.reference[lookahead].copy()
        if preferred_sign == 0.0 or guidance_strength <= 0.0:
            return np.asarray(goal, dtype=float)

        cos_yaw, sin_yaw = math.cos(-state[2]), math.sin(-state[2])
        front = []
        for ox, oy, radius in obstacles:
            dx, dy = ox-state[0], oy-state[1]
            body_x = dx*cos_yaw-dy*sin_yaw
            body_y = dx*sin_yaw+dy*cos_yaw
            surface = math.hypot(dx, dy)-radius-SHIP_RADIUS
            if body_x > 0.0 and abs(body_y) < 4.5 and surface < 5.0:
                front.append((body_x, ox, oy, radius))
        if not front:
            return np.asarray(goal, dtype=float)

        _, ox, oy, radius = min(front)
        lateral_offset = radius + SHIP_RADIUS + self.prediction_clearance_margin + 0.20
        tangent_y = oy + preferred_sign*lateral_offset
        if self.y_bounds is not None:
            lower, upper = self.y_bounds
            tangent_y = float(np.clip(
                tangent_y,
                lower + SHIP_RADIUS + self.prediction_clearance_margin,
                upper - SHIP_RADIUS - self.prediction_clearance_margin,
            ))
        return np.array([ox + radius + SHIP_RADIUS, tangent_y], dtype=float)

    def trajectory_guidance_score(self, trajectory, state):
        if self.reference is None or not len(self.reference):
            return 0.0
        start = int(np.argmin(
            np.linalg.norm(self.reference-state[:2], axis=1)
        ))
        cursor = start
        cross_track = []
        for point in trajectory[:, :2]:
            remaining = self.reference[cursor:]
            relative = int(np.argmin(np.linalg.norm(remaining-point, axis=1)))
            cursor += relative
            cross_track.append(float(np.linalg.norm(
                self.reference[cursor]-point
            )))
        if cursor > start:
            progress = float(np.linalg.norm(
                np.diff(self.reference[start:cursor+1], axis=0), axis=1
            ).sum())
        else:
            progress = 0.0
        progress_score = 1.00*np.clip(progress/2.0, 0.0, 1.0)
        tracking_penalty = 0.70*np.clip(np.mean(cross_track)/0.75, 0.0, 2.0)
        return float(progress_score-tracking_penalty)


class MPCController:
    """使用3-DOF物理模型和分段常值控制的滚动时域MPC。"""
    name = 'MPC-Physics'

    def __init__(self, alternating_passages=False, preferred_pass_sign=1.0):
        self.previous_action = (0.30, 0.0)
        self.alternating_passages = alternating_passages
        self.preferred_pass_sign = float(preferred_pass_sign)
        self.guidance_sign = self.preferred_pass_sign
        self.side_guidance_active = False
        self.y_bounds = None
        self.passage_guided = False
        # 3个控制结点、4.5秒预测时域：降低在线优化维度并保留船体转向时间。
        self.knots = 3
        self.steps_per_knot = 15
        self.solution = np.tile(np.array([0.45, 0.0]), self.knots)

    def update_history(self, state, left, right):
        return

    def set_environment(self, scenario):
        self.y_bounds = scenario.y_bounds
        self.passage_guided = bool(scenario.waypoints)

    def set_applied_action(self, action):
        self.previous_action = action

    def _rollout_controls(self, state, decision):
        controls = decision.reshape(self.knots, 2)
        pred = state.copy()
        trajectory = []
        for v_cmd, w_cmd in controls:
            for _ in range(self.steps_per_knot):
                left, right = allocate_thrust(pred, v_cmd, w_cmd)
                pred = dynamics_step(pred, left, right, NOMINAL, DT)
                trajectory.append(pred.copy())
        return np.asarray(trajectory), controls

    def _objective(self, decision, state, goal, obstacles):
        trajectory, controls = self._rollout_controls(state, decision)
        distances = np.linalg.norm(trajectory[:, :2] - goal, axis=1)
        cost = 0.025 * np.sum(distances ** 2) + 8.0 * distances[-1] ** 2

        goal_heading = math.atan2(
            goal[1] - trajectory[-1, 1], goal[0] - trajectory[-1, 0]
        )
        cost += 2.0 * wrap(goal_heading - trajectory[-1, 2]) ** 2

        for point in trajectory:
            local_clearance = clearance(
                point[:2], obstacles, self.y_bounds
            )
            if local_clearance < 0.0:
                cost += 10000.0 + 20000.0 * local_clearance ** 2
            elif local_clearance < 1.5:
                cost += 220.0 * (1.5 - local_clearance) ** 2

        if self.side_guidance_active:
            # 与其他算法使用相同通行侧；只惩罚穿到相反侧，不规定具体曲线。
            signed_offset = self.guidance_sign * (
                trajectory[:, 1] - goal[1]
            )
            side_violation = np.maximum(0.0, -signed_offset)
            cost += 35.0 * np.sum(side_violation ** 2)

        previous = np.asarray(self.previous_action)
        control_delta = np.vstack([controls[0] - previous, np.diff(controls, axis=0)])
        cost += 2.0 * np.sum(control_delta[:, 0] ** 2)
        cost += 8.0 * np.sum(control_delta[:, 1] ** 2)
        cost += 0.15 * np.sum((MAX_V - controls[:, 0]) ** 2)
        return float(cost)

    def plan(self, state, goal, obstacles):
        # 移动上一次解作为warm start。
        previous_knots = self.solution.reshape(self.knots, 2)
        initial = np.vstack([previous_knots[1:], previous_knots[-1]]).reshape(-1)

        # 障碍物接近时给优化器一个确定的绕行初值，避免对称局部极小。
        self.side_guidance_active = (
            not self.passage_guided
            and clearance(state[:2], obstacles, self.y_bounds) < 5.0
        )
        self.guidance_sign = shared_pass_sign(
            state, goal, obstacles, self.alternating_passages,
            self.preferred_pass_sign,
        )
        if self.side_guidance_active:
            cos_yaw, sin_yaw = math.cos(-state[2]), math.sin(-state[2])
            for ox, oy, radius in obstacles:
                dx, dy = ox - state[0], oy - state[1]
                body_x = dx * cos_yaw - dy * sin_yaw
                body_y = dx * sin_yaw + dy * cos_yaw
                surface = math.hypot(dx, dy) - radius - SHIP_RADIUS
                if body_x > 0.0 and abs(body_y) < 2.5 and surface < 5.0:
                    initial.reshape(self.knots, 2)[:2, 1] = (
                        0.24 * self.guidance_sign
                    )
                    break

        bounds = [(0.15, MAX_V), (-MAX_W, MAX_W)] * self.knots
        result = minimize(
            self._objective,
            initial,
            args=(state, goal, obstacles),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 10, 'ftol': 2e-4},
        )
        self.solution = result.x if np.all(np.isfinite(result.x)) else initial
        first = self.solution.reshape(self.knots, 2)[0]
        return float(first[0]), float(first[1])


class APFController:
    name = 'APF'

    def __init__(self, alternating_passages=False, preferred_pass_sign=1.0):
        self.previous_action = (0.0, 0.0)
        self.alternating_passages = alternating_passages
        self.preferred_pass_sign = float(preferred_pass_sign)
        self.y_bounds = None
        self.passage_guided = False

    def update_history(self, state, left, right):
        return

    def set_environment(self, scenario):
        self.y_bounds = scenario.y_bounds
        self.passage_guided = bool(scenario.waypoints)

    def set_applied_action(self, action):
        self.previous_action = action

    def plan(self, state, goal, obstacles):
        position = state[:2]
        attractive = goal - position
        attractive /= max(np.linalg.norm(attractive), 1e-9)
        force = attractive.copy()
        guidance_sign = shared_pass_sign(
            state, goal, obstacles, self.alternating_passages,
            self.preferred_pass_sign,
        )
        nearest = 100.0
        if self.y_bounds is not None:
            lower, upper = self.y_bounds
            lower_clearance = position[1] - lower - SHIP_RADIUS
            upper_clearance = upper - position[1] - SHIP_RADIUS
            nearest = min(nearest, lower_clearance, upper_clearance)
            wall_influence = 1.5
            if lower_clearance < wall_influence:
                force[1] += 1.2 * (
                    1.0 / max(lower_clearance, 0.2)
                    - 1.0 / wall_influence
                )
            if upper_clearance < wall_influence:
                force[1] -= 1.2 * (
                    1.0 / max(upper_clearance, 0.2)
                    - 1.0 / wall_influence
                )
        for ox, oy, radius in obstacles:
            delta = position - np.array([ox, oy])
            center_distance = max(np.linalg.norm(delta), 1e-6)
            surface_distance = center_distance - radius - SHIP_RADIUS
            nearest = min(nearest, surface_distance)
            influence_distance = 5.0
            if surface_distance < influence_distance:
                direction = delta / center_distance
                magnitude = 1.6 * (
                    1.0 / max(surface_distance, 0.2)
                    - 1.0 / influence_distance
                )
                force += max(0.0, magnitude) * direction
                # 统一的切向偏置既解决正中心局部极小，也使所有算法从
                # 相同通行侧比较；偏置小于径向排斥，不替代APF本身。
                if self.passage_guided:
                    tangential_gain = 0.0
                else:
                    tangential_gain = 0.85 if self.alternating_passages else 0.55
                force[1] += (
                    tangential_gain * guidance_sign * max(0.0, magnitude)
                )
        desired_heading = math.atan2(force[1], force[0])
        w_cmd = float(np.clip(1.2 * wrap(desired_heading - state[2]), -0.30, 0.30))
        v_cmd = 0.25 if nearest < 1.5 else 0.50
        self.previous_action = (v_cmd, w_cmd)
        return self.previous_action


@dataclass
class Scenario:
    name: str
    start: np.ndarray
    goal: np.ndarray
    obstacles: list
    current: tuple = (0.0, 0.0)
    y_bounds: tuple = None
    waypoints: tuple = ()
    known_obstacle_indices: tuple = ()


def navigation_goal(scenario, position):
    """所有算法共享的局部目标；越过航路点后自动切换到下一目标。"""
    for waypoint in scenario.waypoints:
        waypoint = np.asarray(waypoint, dtype=float)
        # 对主要沿+x航行的基准场景，越过门后立即切换，避免要求船只
        # 为命中一个数学点而折返。
        if position[0] < waypoint[0]:
            return waypoint
    return scenario.goal


def scenarios(seed):
    rng = np.random.default_rng(seed)
    gate_bounds = (-3.5, 3.5)
    gated_obstacles = []
    for index, x_value in enumerate([6.0, 13.0, 20.0]):
        radius = rng.uniform(1.40, 1.55)
        x_position = x_value + rng.uniform(-0.20, 0.20)
        if index % 2 == 0:
            y_position = gate_bounds[1] - radius
        else:
            y_position = gate_bounds[0] + radius
        gated_obstacles.append((x_position, y_position, radius))
    dense_obstacles = [
        (5.0, 1.65, 0.55), (8.4, -2.75, 0.55),
        (11.8, -1.35, 0.58), (15.2, 2.75, 0.55),
        (18.6, 1.35, 0.58), (22.0, -2.75, 0.55),
        (25.4, -1.35, 0.58), (28.8, 2.65, 0.55),
    ]
    return [
        Scenario('single', np.array([0., 0., 0., 0., 0., 0.]), np.array([18., 0.]),
                 [(9.0, 0.0, 0.70)], y_bounds=(-4.0, 4.0)),
        # 实船转向指令进入斜率仅0.05 rad/s^2；两个障碍保留8m换边距离，
        # 使S形轨迹满足真实执行层的慢转向约束，而不是依赖仿真瞬时打舵。
        Scenario('staggered', np.array([0., 0., 0., 0., 0., 0.]), np.array([23., 0.]),
                 [(7., 0.85, 0.65), (15., -0.85, 0.65)],
                 y_bounds=(-5.0, 5.0), known_obstacle_indices=(0,)),
        Scenario('narrow', np.array([0., 0., 0., 0., 0., 0.]), np.array([20., 0.]),
                 [(9.5, -2.10, 0.90), (9.5, 2.55, 0.45),
                  (13.0, -2.05, 0.95), (13.0, 2.60, 0.40)],
                 y_bounds=(-3.0, 3.0),
                 waypoints=((6.0, 0.65), (14.5, 0.65)),
                 known_obstacle_indices=(0, 1)),
        Scenario('current', np.array([0., 0., 0., 0., 0., 0.]), np.array([20., 0.]),
                 [(8., 0.2, 0.8), (14., -0.7, 0.8)],
                 current=(0.0, 0.08), y_bounds=(-5.5, 5.5)),
        Scenario('gated', np.array([0., 0., 0., 0., 0., 0.]), np.array([26., 0.]),
                 gated_obstacles, current=(0.0, rng.uniform(-0.04, 0.04)),
                 y_bounds=gate_bounds),
        Scenario('dense', np.array([0., 0., 0., 0., 0., 0.]), np.array([33., 0.]),
                 dense_obstacles, current=(0.0, rng.uniform(-0.025, 0.025)),
                 y_bounds=(-5.0, 5.0)),
    ]


def perturbed_plant(seed):
    rng = np.random.default_rng(seed)
    return {
        key: value * rng.uniform(0.90, 1.10, size=3)
        for key, value in NOMINAL.items()
    }


def simulate(controller, scenario, seed):
    state = scenario.start.copy()
    plant = perturbed_plant(seed)
    trajectory = [state.copy()]
    applied_actions = []
    planned_actions = []
    energies = []
    planning_times = []
    target_action = (0.0, 0.0)
    applied_action = (0.0, 0.0)
    terminal_controller = TerminalApproachController()
    if hasattr(controller, 'set_environment'):
        controller.set_environment(scenario)
    min_clearance = clearance(
        state[:2], scenario.obstacles, scenario.y_bounds
    )
    collision = False
    success = False
    max_steps = int(MAX_TIME / DT)

    for step in range(max_steps):
        if step % REPLAN_STEPS == 0:
            start_time = time.perf_counter()
            local_goal = navigation_goal(scenario, state[:2])
            target_action = controller.plan(
                state, local_goal, scenario.obstacles
            )
            planning_times.append((time.perf_counter() - start_time) * 1000.0)
            target_action = terminal_controller.command(
                state, scenario.goal, target_action, scenario.current
            )
        applied_action = limit_action(applied_action, target_action)
        if hasattr(controller, 'set_applied_action'):
            controller.set_applied_action(applied_action)
        left, right = allocate_thrust(
            state, applied_action[0], applied_action[1]
        )
        controller.update_history(state, left, right)
        state = dynamics_step(state, left, right, plant, DT, scenario.current)
        trajectory.append(state.copy())
        applied_actions.append(applied_action)
        planned_actions.append(target_action)
        energies.append((left ** 2 + right ** 2) * DT)
        local_clearance = clearance(
            state[:2], scenario.obstacles, scenario.y_bounds
        )
        min_clearance = min(min_clearance, local_clearance)
        if local_clearance < 0.0:
            collision = True
            break
        if goal_reached(state, scenario.goal):
            success = True
            break

    trajectory = np.asarray(trajectory)
    applied_actions = (
        np.asarray(applied_actions) if applied_actions else np.zeros((0, 2))
    )
    planned_actions = (
        np.asarray(planned_actions) if planned_actions else np.zeros((0, 2))
    )
    path_length = np.sum(np.linalg.norm(np.diff(trajectory[:, :2], axis=0), axis=1))
    yaw_total_variation = (
        np.sum(np.abs(np.diff(applied_actions[:, 1])))
        if len(applied_actions) > 1 else 0.0
    )
    planned_yaw_total_variation = (
        np.sum(np.abs(np.diff(planned_actions[:, 1])))
        if len(planned_actions) > 1 else 0.0
    )
    straight_distance = float(np.linalg.norm(scenario.goal - scenario.start[:2]))
    # 仿真在进入终点容差圆时结束。把尚未行驶的终点距离补回路径长度，
    # 避免实际轨迹略短于起终点直线时被错误地全部记为效率1.0。
    endpoint_adjusted_length = path_length + (
        float(np.linalg.norm(trajectory[-1, :2] - scenario.goal))
        if success else 0.0
    )
    path_efficiency = (
        straight_distance / max(endpoint_adjusted_length, straight_distance)
        if success else np.nan
    )
    spl = (
        straight_distance / max(endpoint_adjusted_length, straight_distance)
        if success else 0.0
    )
    clearance_series = np.asarray([
        clearance(point[:2], scenario.obstacles, scenario.y_bounds)
        for point in trajectory
    ])
    metrics = {
        'algorithm': controller.name,
        'scenario': scenario.name,
        'seed': seed,
        'success': int(success),
        'collision': int(collision),
        'timeout': int(not success and not collision),
        'min_clearance_m': min_clearance,
        'mean_clearance_m': float(np.mean(clearance_series)),
        'path_length_m': path_length,
        'path_efficiency': path_efficiency,
        'spl': spl,
        'travel_time_s': (len(trajectory) - 1) * DT,
        'yaw_total_variation': yaw_total_variation,
        'planned_yaw_total_variation': planned_yaw_total_variation,
        'energy_proxy': np.sum(energies),
        'energy_per_m': np.sum(energies) / max(path_length, 1e-9),
        'mean_planning_ms': np.mean(planning_times) if planning_times else 0.0,
        'p95_planning_ms': (
            np.quantile(planning_times, 0.95) if planning_times else 0.0
        ),
        'max_planning_ms': max(planning_times) if planning_times else 0.0,
    }
    return trajectory, metrics


def build_controllers(include_parl, scenario_name, include_mpc=True):
    alternating_passages = scenario_name in ('staggered', 'gated')
    preferred_pass_sign = 1.0
    result = [
        CandidateController(
            'Adaptive-Physics', predictor='physics', adaptive=True,
            alternating_passages=alternating_passages,
            preferred_pass_sign=preferred_pass_sign,
        ),
        DWAController(
            alternating_passages=alternating_passages,
            preferred_pass_sign=preferred_pass_sign,
        ),
        APFController(
            alternating_passages=alternating_passages,
            preferred_pass_sign=preferred_pass_sign,
        ),
    ]
    if include_mpc:
        result.insert(2, MPCController(
            alternating_passages=alternating_passages,
            preferred_pass_sign=preferred_pass_sign,
        ))
    if include_parl:
        result[0:0] = [
            CandidateController(
                'Proposed-PARL', predictor='parl',
                parl_backend=ParlBackend(), adaptive=True,
                alternating_passages=alternating_passages,
                preferred_pass_sign=preferred_pass_sign,
            ),
            CandidateController(
                'Fixed-PARL', predictor='parl',
                parl_backend=ParlBackend(), adaptive=False,
                alternating_passages=alternating_passages,
                preferred_pass_sign=preferred_pass_sign,
            ),
        ]
    return result


def draw_scene(axis, scenario, trajectories, show_title=True):
    route = np.vstack([
        scenario.start[:2],
        *[np.asarray(waypoint) for waypoint in scenario.waypoints],
        scenario.goal,
    ])
    axis.plot(
        route[:, 0], route[:, 1],
        color='0.70', linestyle=(0, (4, 3)), linewidth=1.1,
        label='Reference path', zorder=0,
    )
    for name, trajectory in trajectories.items():
        style = ALGORITHM_STYLES.get(name, {})
        axis.plot(
            trajectory[:, 0], trajectory[:, 1], label=name,
            zorder=3 if name == 'Proposed-PARL' else 2, **style,
        )
    for ox, oy, radius in scenario.obstacles:
        axis.add_patch(plt.Circle(
            (ox, oy), radius + SHIP_RADIUS, facecolor='#F3D6D0',
            edgecolor='#D55E00', linestyle='--', linewidth=0.9,
            alpha=0.55, zorder=0,
        ))
        axis.add_patch(plt.Circle(
            (ox, oy), radius, facecolor='#5F6368', edgecolor='#303030',
            linewidth=0.9, alpha=0.88, zorder=1,
        ))

    if scenario.y_bounds is not None:
        lower, upper = scenario.y_bounds
        axis.axhline(lower, color='#4C566A', linewidth=1.5, zorder=1)
        axis.axhline(upper, color='#4C566A', linewidth=1.5, zorder=1)
        axis.fill_between(
            [scenario.start[0] - 1.0, scenario.goal[0] + 1.0],
            [upper, upper], [upper + 0.35, upper + 0.35],
            color='#B8C2CC', alpha=0.45, hatch='///', zorder=0,
        )
        axis.fill_between(
            [scenario.start[0] - 1.0, scenario.goal[0] + 1.0],
            [lower - 0.35, lower - 0.35], [lower, lower],
            color='#B8C2CC', alpha=0.45, hatch='///', zorder=0,
        )
    proposed = trajectories.get('Proposed-PARL')
    if proposed is not None and len(proposed) > 10:
        indices = np.linspace(6, len(proposed) - 2, 7, dtype=int)
        axis.quiver(
            proposed[indices, 0], proposed[indices, 1],
            np.cos(proposed[indices, 2]), np.sin(proposed[indices, 2]),
            angles='xy', scale_units='xy', scale=1.8, width=0.0035,
            color=ALGORITHM_STYLES['Proposed-PARL']['color'], alpha=0.65,
            zorder=4,
        )

    axis.scatter(
        *scenario.start[:2], marker='o', color='#009E73', edgecolor='white',
        linewidth=0.8, s=62, label='Start', zorder=5,
    )
    axis.scatter(
        *scenario.goal, marker='*', color='#D55E00', edgecolor='white',
        linewidth=0.6, s=120, label='Goal', zorder=5,
    )
    if show_title:
        axis.set_title(scenario.name.capitalize(), fontsize=11)
    axis.set_xlabel('East [m]')
    axis.set_ylabel('North [m]')
    axis.axis('equal')
    axis.grid(True, color='0.88', linewidth=0.7)
    axis.set_facecolor('#FAFAFA')


def plot_run(output_dir, scenario, trajectories):
    fig, axis = plt.subplots(figsize=(8.6, 4.8))
    draw_scene(axis, scenario, trajectories)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles, labels, fontsize=7.5, ncol=3, loc='best', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(output_dir / f'trajectories_{scenario.name}.png', dpi=220)
    fig.savefig(output_dir / f'trajectories_{scenario.name}.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_paper_overview(output_dir, scenario_runs):
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)
    for label, axis, (scenario, trajectories) in zip(
            ['(a)', '(b)', '(c)', '(d)'], axes.flat, scenario_runs.values()):
        draw_scene(axis, scenario, trajectories)
        axis.text(
            0.02, 0.96, label, transform=axis.transAxes,
            ha='left', va='top', fontsize=11, fontweight='bold',
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='outside lower center', ncol=5,
        fontsize=8, frameon=False,
    )
    fig.savefig(output_dir / 'paper_trajectory_overview.png', dpi=300)
    fig.savefig(output_dir / 'paper_trajectory_overview.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_clearance_profiles(output_dir, scenario_runs):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), constrained_layout=True)
    for label, axis, (scenario, trajectories) in zip(
            ['(a)', '(b)', '(c)', '(d)'], axes.flat, scenario_runs.values()):
        for name, trajectory in trajectories.items():
            values = np.asarray([
                clearance(
                    point[:2], scenario.obstacles, scenario.y_bounds
                )
                for point in trajectory
            ])
            time_axis = np.arange(len(values)) * DT
            style = ALGORITHM_STYLES.get(name, {})
            axis.plot(time_axis, values, label=name, **style)
        axis.axhline(0.0, color='#D55E00', linewidth=1.0, linestyle='--')
        axis.axhspan(-0.25, 0.0, color='#D55E00', alpha=0.08)
        axis.set_title(scenario.name.capitalize(), fontsize=11)
        axis.set_xlabel('Time [s]')
        axis.set_ylabel('Net clearance [m]')
        axis.grid(True, color='0.88', linewidth=0.7)
        axis.set_facecolor('#FAFAFA')
        axis.text(
            0.02, 0.96, label, transform=axis.transAxes,
            ha='left', va='top', fontsize=11, fontweight='bold',
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='outside lower center', ncol=6,
        fontsize=8, frameon=False,
    )
    fig.savefig(output_dir / 'paper_clearance_profiles.png', dpi=300)
    fig.savefig(output_dir / 'paper_clearance_profiles.pdf', bbox_inches='tight')
    plt.close(fig)


def write_paper_tables(output_dir, frame):
    order = list(ALGORITHM_STYLES)
    aggregate = frame.groupby('algorithm', sort=False).agg(
        success_rate=('success', 'mean'),
        collision_rate=('collision', 'mean'),
        timeout_rate=('timeout', 'mean'),
        spl=('spl', 'mean'),
        path_efficiency=('path_efficiency', 'mean'),
        min_clearance_m=('min_clearance_m', 'mean'),
        travel_time_s=('travel_time_s', 'mean'),
        yaw_variation=('yaw_total_variation', 'mean'),
        energy_per_m=('energy_per_m', 'mean'),
        planning_mean_ms=('mean_planning_ms', 'mean'),
        planning_p95_ms=('p95_planning_ms', 'mean'),
    ).reindex(order).reset_index()
    aggregate.to_csv(output_dir / 'paper_metrics_table.csv', index=False)

    latex_table = aggregate.rename(columns={
        'algorithm': 'Method',
        'success_rate': r'Success [\%]',
        'collision_rate': r'Collision [\%]',
        'timeout_rate': r'Timeout [\%]',
        'spl': 'SPL',
        'path_efficiency': 'Path Eff.',
        'min_clearance_m': r'$d_{min}$ [m]',
        'travel_time_s': 'Time [s]',
        'yaw_variation': r'$TV_\omega$',
        'energy_per_m': 'Energy/m',
        'planning_mean_ms': 'Plan mean [ms]',
        'planning_p95_ms': 'Plan P95 [ms]',
    })
    for column in [r'Success [\%]', r'Collision [\%]', r'Timeout [\%]']:
        latex_table[column] *= 100.0
    latex = latex_table.to_latex(
        index=False, escape=False, float_format=lambda value: f'{value:.2f}',
        column_format='l' + 'r' * (len(latex_table.columns) - 1),
        caption='Closed-loop avoidance performance averaged across scenarios.',
        label='tab:avoidance_performance',
    )
    (output_dir / 'paper_metrics_table.tex').write_text(latex)

    detailed_columns = [
        'algorithm', 'scenario', 'seed', 'success', 'collision', 'timeout',
        'spl', 'min_clearance_m', 'path_length_m', 'path_efficiency',
        'travel_time_s', 'yaw_total_variation', 'energy_per_m',
        'mean_planning_ms', 'p95_planning_ms',
    ]
    frame[detailed_columns].to_csv(
        output_dir / 'paper_metrics_by_scenario.csv', index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument(
        '--skip-parl', action='store_true',
        help='快速调试时跳过Proposed-PARL与Fixed-PARL',
    )
    parser.add_argument(
        '--include-parl', action='store_true',
        help='兼容旧命令；PARL现在默认启用',
    )
    parser.add_argument(
        '--skip-mpc', action='store_true',
        help='skip the slow online MPC baseline during a smoke test',
    )
    parser.add_argument(
        '--scenario',
        choices=['all', 'staggered', 'narrow', 'current', 'gated'],
        default='all',
    )
    args = parser.parse_args()
    output_dir = RESULTS_ROOT / 'avoidance'
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    scenario_runs = {}

    for seed in range(args.seeds):
        for scenario in scenarios(seed):
            if args.scenario != 'all' and scenario.name != args.scenario:
                continue
            trajectories = {}
            for controller in build_controllers(
                    not args.skip_parl, scenario.name, not args.skip_mpc):
                trajectory, metrics = simulate(controller, scenario, seed)
                trajectories[controller.name] = trajectory
                all_metrics.append(metrics)
                print(metrics)
            if seed == 0:
                plot_run(output_dir, scenario, trajectories)
                scenario_runs[scenario.name] = (scenario, trajectories)

    frame = pd.DataFrame(all_metrics)
    frame.to_csv(output_dir / 'avoidance_metrics_raw.csv', index=False)
    summary = frame.groupby(['algorithm', 'scenario']).agg(
        success_rate=('success', 'mean'),
        collision_rate=('collision', 'mean'),
        timeout_rate=('timeout', 'mean'),
        spl_mean=('spl', 'mean'),
        path_efficiency_mean=('path_efficiency', 'mean'),
        min_clearance_mean=('min_clearance_m', 'mean'),
        min_clearance_std=('min_clearance_m', 'std'),
        path_length_mean=('path_length_m', 'mean'),
        path_length_std=('path_length_m', 'std'),
        travel_time_mean=('travel_time_s', 'mean'),
        travel_time_std=('travel_time_s', 'std'),
        yaw_variation_mean=('yaw_total_variation', 'mean'),
        yaw_variation_std=('yaw_total_variation', 'std'),
        planned_yaw_variation_mean=('planned_yaw_total_variation', 'mean'),
        energy_mean=('energy_proxy', 'mean'),
        energy_std=('energy_proxy', 'std'),
        energy_per_m_mean=('energy_per_m', 'mean'),
        planning_ms_mean=('mean_planning_ms', 'mean'),
        planning_ms_p95=('p95_planning_ms', 'mean'),
        planning_ms_max=('max_planning_ms', 'max'),
    ).reset_index()
    summary.to_csv(output_dir / 'avoidance_metrics_summary.csv', index=False)
    write_paper_tables(output_dir, frame)
    if len(scenario_runs) > 1:
        plot_paper_overview(output_dir, scenario_runs)
        plot_clearance_profiles(output_dir, scenario_runs)
    print(f'Results written to: {output_dir}')


if __name__ == '__main__':
    main()
