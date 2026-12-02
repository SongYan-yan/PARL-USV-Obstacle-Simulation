#!/usr/bin/env python3

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import avoidance_benchmark as bench
from data_driven_plant import IdentifiedUSVPlant
from uncertainty_mp_rrt import ParlEnsemble
from chapter3_pipeline import (
    RiskAwareRRTStar,
    GeometricRRTTracker,
    StaticObstacleMap,
    CONTROL_CRUISE_SPEEDS_MPS,
    CONTROL_UPDATE_STEPS,
    CONTROL_MANEUVER_SPEEDS_MPS,
    CONTROL_TRANSITION_SPEEDS_MPS,
    LIDAR_UPDATE_STEPS,
    PERCEPTION_BUFFER_M,
    REPLAN_RECOVERY_SPEED_MPS,
    SAFETY_UPDATE_STEPS,
    apply_safety_supervisor,
    control_candidate_speeds,
    deadline_statistics,
    failure_label,
    guard_target_while_replanning,
    planning_delay_steps,
    primary_acceptance_report,
    reference_tracking_error,
    safety_episode_increment,
    safety_braking_distance,
)


CONFIG = Path(__file__).resolve().parent / "configs" / "identified_plant.json"


class IdentifiedPlantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_same_seed_is_deterministic(self):
        state = np.zeros(6)
        first = IdentifiedUSVPlant(self.config, seed=3)
        second = IdentifiedUSVPlant(self.config, seed=3)
        for _ in range(100):
            a = first.step(state, 6.0, 7.0, 0.1)
            b = second.step(state, 6.0, 7.0, 0.1)
            np.testing.assert_allclose(a, b)
            state = a

    def test_terminal_failure_labels_are_explicit(self):
        self.assertEqual(failure_label(False, True), "collision")
        self.assertEqual(failure_label(False, False), "timeout")
        self.assertEqual(
            failure_label(False, False, "global_plan_unavailable"),
            "global_plan_unavailable",
        )
        self.assertEqual(failure_label(True, False, "ignored"), "")

    def test_online_control_periods_match_experiment_design(self):
        self.assertAlmostEqual(LIDAR_UPDATE_STEPS * bench.DT, 0.5)
        self.assertAlmostEqual(CONTROL_UPDATE_STEPS * bench.DT, 0.5)
        self.assertAlmostEqual(SAFETY_UPDATE_STEPS * bench.DT, 0.1)

    @staticmethod
    def _acceptance_frame(rows):
        return pd.DataFrame([
            {
                "algorithm": algorithm,
                "scenario": scenario,
                "seed": seed,
                "lidar_period_s": 0.5,
                "decision_period_s": 0.5,
                "safety_period_s": 0.1,
                "mapped_obstacles": mapped_obstacles,
                "success": 1,
                "collision": 0,
                "timeout": 0,
            }
            for algorithm, scenario, seed, mapped_obstacles in rows
        ])

    def test_primary_acceptance_accepts_complete_lidar_matrix(self):
        keys = [("U-PARL", "single", 0), ("RRT", "single", 0)]
        frame = self._acceptance_frame([
            ("U-PARL", "single", 0, 1),
            ("RRT", "single", 0, 1),
        ])
        report = primary_acceptance_report(
            frame, keys, {"single": 1},
            SimpleNamespace(map_mode="lidar", formal_lidar=True),
        )
        self.assertEqual(report["status"], "accepted")

    def test_primary_acceptance_rejects_missing_row(self):
        keys = [("U-PARL", "single", 0), ("RRT", "single", 0)]
        frame = self._acceptance_frame([("U-PARL", "single", 0, 1)])
        report = primary_acceptance_report(
            frame, keys, {"single": 1},
            SimpleNamespace(map_mode="lidar", formal_lidar=True),
        )
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["missing_primary_keys"], [["RRT", "single", 0]])

    def test_primary_acceptance_rejects_duplicate_row(self):
        keys = [("U-PARL", "single", 0)]
        frame = self._acceptance_frame([
            ("U-PARL", "single", 0, 1),
            ("U-PARL", "single", 0, 1),
        ])
        report = primary_acceptance_report(
            frame, keys, {"single": 1},
            SimpleNamespace(map_mode="lidar", formal_lidar=True),
        )
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(
            report["duplicate_primary_keys"], [["U-PARL", "single", 0]]
        )

    def test_primary_acceptance_rejects_incomplete_lidar_map(self):
        keys = [("U-PARL", "staggered", 0)]
        frame = self._acceptance_frame([("U-PARL", "staggered", 0, 1)])
        report = primary_acceptance_report(
            frame, keys, {"staggered": 2},
            SimpleNamespace(map_mode="lidar", formal_lidar=True),
        )
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(len(report["mapped_obstacle_mismatches"]), 1)

    def test_online_planning_latency_never_activates_immediately(self):
        self.assertEqual(planning_delay_steps(0.0, "lidar"), 1)
        self.assertEqual(planning_delay_steps(0.21, "mixed"), 3)
        self.assertEqual(planning_delay_steps(0.21, "known"), 0)

    def test_replan_guard_reuses_only_a_safe_old_path(self):
        safe_target, safe_mode = guard_target_while_replanning(
            (0.6, 0.3), True, True
        )
        self.assertEqual(safe_mode, "reuse")
        self.assertEqual(safe_target, (REPLAN_RECOVERY_SPEED_MPS, 0.3))
        unsafe_target, unsafe_mode = guard_target_while_replanning(
            (0.6, 0.3), True, False
        )
        self.assertEqual(unsafe_mode, "hold")
        self.assertEqual(unsafe_target, (0.0, 0.0))

    def test_deadline_statistics_use_strict_period_boundary(self):
        misses, fraction = deadline_statistics(
            [499.0, 500.0, 501.0, 750.0], 0.5
        )
        self.assertEqual(misses, 2)
        self.assertEqual(fraction, 0.5)
        empty_misses, empty_fraction = deadline_statistics([], 0.5)
        self.assertEqual(empty_misses, 0)
        self.assertTrue(np.isnan(empty_fraction))

    def test_safety_episode_count_ignores_repeated_control_steps(self):
        events = ["pass", "slow", "slow", "stop", "stop", "pass", "stop"]
        previous = "pass"
        episodes = {"slow": 0, "stop": 0}
        for event in events:
            if event in episodes:
                episodes[event] += safety_episode_increment(previous, event)
            previous = event
        self.assertEqual(episodes, {"slow": 1, "stop": 2})

    def test_safety_braking_distance_increases_with_speed(self):
        slow = np.zeros(6)
        fast = np.zeros(6)
        slow[3] = 0.2
        fast[3] = 0.8
        self.assertGreater(safety_braking_distance(fast), safety_braking_distance(slow))

    def test_goal_approach_brakes_before_overshoot(self):
        state = np.zeros(6)
        state[0] = 17.0
        state[3] = 0.8
        stopping_distance = (
            state[3] * bench.GOAL_REACTION_TIME
            + state[3]**2 / (2.0 * bench.GOAL_BRAKING_DECEL)
        )
        command = bench.goal_approach_action(
            state, np.array([17.0 + stopping_distance, 0.0]), (0.6, 0.2)
        )
        self.assertEqual(command[0], 0.0)
        self.assertEqual(command[1], 0.0)

    def test_goal_approach_caps_terminal_speed(self):
        state = np.zeros(6)
        command = bench.goal_approach_action(
            state, np.array([2.5, 0.0]), (0.6, 0.0)
        )
        self.assertEqual(command[0], bench.GOAL_APPROACH_MAX_SPEED)

    def test_terminal_braking_aims_inside_goal_tolerance(self):
        state = np.zeros(6)
        state[3] = 0.2
        stopping_distance = (
            state[3] * bench.GOAL_REACTION_TIME
            + state[3]**2 / (2.0 * bench.GOAL_BRAKING_DECEL)
        )
        projection_error = 0.5 * (
            bench.GOAL_TOLERANCE + bench.GOAL_BRAKE_TARGET_RADIUS
        )
        goal = np.array([stopping_distance + projection_error, 0.0])
        controller = bench.TerminalApproachController()
        controller.phase = "approach"
        command = controller.command(state, goal, (0.6, 0.0))
        self.assertGreater(command[0], 0.0)

    def test_terminal_yaw_is_allocator_compatible(self):
        controller = bench.TerminalApproachController()
        controller.phase = "approach"
        state = np.zeros(6)
        command = controller.command(
            state, np.array([1.0, 1.0]), (0.6, bench.MAX_W)
        )
        self.assertLessEqual(abs(command[1]), bench.GOAL_MAX_YAW_RATE)

    def test_all_bootstrap_plants_remain_finite(self):
        for seed in range(len(self.config["bootstrap_samples"])):
            plant = IdentifiedUSVPlant(self.config, seed=seed)
            state = np.zeros(6)
            for _ in range(300):
                state = plant.step(state, 6.0, 7.0, 0.1)
            self.assertTrue(np.isfinite(state).all())

    def test_factory_keeps_nominal_and_identified_separate(self):
        nominal = bench.create_execution_plant(0, mode="nominal")
        identified = bench.create_execution_plant(0, mode="identified")
        self.assertIsInstance(nominal, dict)
        self.assertIsInstance(identified, IdentifiedUSVPlant)

    def test_factory_uses_one_frozen_identified_environment(self):
        first = bench.create_execution_plant(0, mode="identified")
        second = bench.create_execution_plant(9, mode="identified")
        np.testing.assert_allclose(first.linear, second.linear)
        np.testing.assert_allclose(first.quadratic, second.quadratic)
        self.assertEqual(first.gain_left, second.gain_left)
        self.assertEqual(first.gain_right, second.gain_right)
        self.assertEqual(first.tau_left, second.tau_left)
        self.assertEqual(first.tau_right, second.tau_right)

    def test_shared_allocator_enforces_zero_to_twelve_newtons(self):
        state = np.zeros(6)
        stopped = bench.allocate_thrust(state, 0.0, 0.0)
        saturated = bench.allocate_thrust(state, 20.0, 5.0)
        self.assertEqual(stopped, (0.0, 0.0))
        for value in saturated:
            self.assertGreaterEqual(value, bench.ACTUATOR_THRUST_MIN_N)
            self.assertLessEqual(value, bench.ACTUATOR_THRUST_MAX_N)

    def test_shared_allocator_enforces_total_thrust_cap(self):
        state = np.zeros(6)
        uncapped = bench.allocate_thrust(state, 1.0, 0.2)
        capped = bench.allocate_thrust(
            state, 1.0, 0.2, total_thrust_cap=1.5
        )
        self.assertGreater(sum(uncapped), 1.5)
        self.assertAlmostEqual(sum(capped), 1.5)
        self.assertGreaterEqual(min(capped), 0.0)

    def test_velocity_pi_integrates_trackable_error(self):
        controller = bench.VelocityPIController()
        state = np.zeros(6)
        controller.command(state, 0.4, 0.0)
        first_integral = controller.surge_integral
        controller.command(state, 0.4, 0.0)
        self.assertGreater(controller.surge_integral, first_integral)

    def test_velocity_pi_does_not_wind_up_when_thrust_is_capped(self):
        controller = bench.VelocityPIController()
        state = np.zeros(6)
        for _ in range(100):
            left, right = controller.command(
                state, 1.0, 0.3, total_thrust_cap=1.25
            )
        self.assertLessEqual(left+right, 1.25+1e-9)
        self.assertEqual(controller.snapshot(), (0.0, 0.0))

    def test_velocity_pi_snapshot_reproduces_prediction_state(self):
        controller = bench.VelocityPIController(0.4, -0.1)
        clone = bench.VelocityPIController.from_snapshot(controller.snapshot())
        state = np.array([0.0, 0.0, 0.0, 0.2, 0.0, 0.05])
        self.assertEqual(
            controller.command(state, 0.5, 0.1),
            clone.command(state, 0.5, 0.1),
        )

    def test_reference_tracking_error_detects_path_deviation(self):
        reference = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        near = np.array([1.0, 0.2, 0.0, 0.0, 0.0, 0.0])
        far = np.array([1.0, 0.8, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(reference_tracking_error(reference, near), 0.2)
        self.assertAlmostEqual(reference_tracking_error(reference, far), 0.8)

    def test_control_speed_lattice_adapts_to_risk_and_turning(self):
        self.assertEqual(control_candidate_speeds(3.0, 0.0), CONTROL_CRUISE_SPEEDS_MPS)
        self.assertEqual(control_candidate_speeds(1.5, 0.0), CONTROL_TRANSITION_SPEEDS_MPS)
        self.assertEqual(control_candidate_speeds(0.8, 0.0), CONTROL_MANEUVER_SPEEDS_MPS)
        self.assertEqual(control_candidate_speeds(3.0, 0.8), CONTROL_MANEUVER_SPEEDS_MPS)

    def test_geometric_rrt_tracker_uses_reference_without_rollout(self):
        tracker = GeometricRRTTracker()
        tracker._rollout = lambda *args, **kwargs: self.fail(
            "geometric RRT* must not call a prediction rollout"
        )
        reference = np.column_stack([
            np.linspace(0.0, 5.0, 51), np.zeros(51)
        ])
        scenario = SimpleNamespace(obstacles=[], y_bounds=(-5.0, 5.0))
        command, progress = tracker.command(
            np.zeros(6), np.empty((0, 9)), reference, 0, scenario,
            np.zeros(30), (0.0, 0.0), (0.0, 0.0),
        )
        self.assertEqual(progress, 0)
        self.assertEqual(command, (max(CONTROL_CRUISE_SPEEDS_MPS), 0.0))

    def test_parl_domain_remains_stricter_than_actuator_domain(self):
        ensemble = ParlEnsemble.__new__(ParlEnsemble)
        ensemble.thrust_min = 2.0
        ensemble.thrust_max = 12.0
        controls = np.array([
            [[0.0, 5.0, 0.0], [2.0, 5.0, 0.0]],
            [[2.0, 2.0, 0.0], [12.0, 12.0, 0.0]],
            [[2.0, 13.0, 0.0], [5.0, 5.0, 0.0]],
        ])
        np.testing.assert_array_equal(
            ensemble.actions_in_thrust_domain(controls),
            np.array([False, True, False]),
        )

    def test_parl_rollout_reproduces_action_slew_limit(self):
        ensemble = ParlEnsemble.__new__(ParlEnsemble)
        state = np.zeros(6)
        target = (1.0, 0.4)
        immediate, _ = ensemble._controls_and_physics(state, target)
        limited, _ = ensemble._controls_and_physics(
            state, target, initial_action=(0.0, 0.0)
        )
        expected_action = bench.limit_action((0.0, 0.0), target)
        expected_thrust = bench.VelocityPIController().command(
            state, *expected_action
        )
        np.testing.assert_allclose(limited[0, :2], expected_thrust)
        self.assertFalse(np.allclose(limited[0, :2], immediate[0, :2]))

    def test_dwa_rollout_reproduces_execution_chain(self):
        state = np.zeros(6)
        controller = bench.DWAController()
        controller.set_applied_action((0.0, 0.0))
        controller.set_prediction_control_state((0.0, 0.0))
        trajectory = controller.rollout(state, (1.0, bench.MAX_W))

        first_action = bench.limit_action((0.0, 0.0), (1.0, bench.MAX_W))
        low_level = bench.VelocityPIController()
        left, right = low_level.command(state, *first_action)
        expected = bench.dynamics_step(
            state, left, right, bench.NOMINAL, bench.DT
        )
        np.testing.assert_allclose(trajectory[0], expected)

    def test_dwa_window_respects_reachable_command_range(self):
        controller = bench.DWAController()
        controller.set_applied_action((0.4, 0.1))
        actions = controller.candidate_actions(np.zeros(6), [])
        speeds = np.asarray([item[0] for item in actions])
        turns = np.asarray([item[1] for item in actions])
        period = bench.REPLAN_STEPS * bench.DT
        self.assertLessEqual(speeds.max(), 0.4 + bench.LINEAR_ACCEL_LIMIT * period)
        self.assertGreaterEqual(speeds.min(), 0.0)
        self.assertLessEqual(turns.max(), 0.1 + bench.ANGULAR_ACCEL_LIMIT * period)
        self.assertGreaterEqual(turns.min(), 0.1 - bench.ANGULAR_ACCEL_LIMIT * period)
        self.assertNotIn(
            True,
            [speed == 0.0 and turn != 0.0 for speed, turn in actions],
        )

    def test_dwa_rejects_trajectories_inside_prediction_margin(self):
        trajectory = np.zeros((bench.HORIZON_STEPS, 6))
        obstacle = [(0.0, 0.0, -bench.SHIP_RADIUS + 0.1)]
        score = bench.score_trajectory(
            trajectory, np.zeros(6), np.array([1.0, 0.0]), obstacle, 0.0,
            prediction_clearance_margin=0.2,
        )
        self.assertLess(score, -999000.0)

    def test_dwa_tangent_goal_stays_inside_channel(self):
        controller = bench.DWAController()
        controller.y_bounds = (-2.0, 2.0)
        goal = controller.scoring_goal(
            np.zeros(6), np.array([10.0, 0.0]),
            [(3.0, 1.5, 0.8)], preferred_sign=1.0,
            guidance_strength=1.0,
        )
        self.assertLessEqual(
            goal[1], 2.0-bench.SHIP_RADIUS-controller.prediction_clearance_margin
        )

    def test_dwa_reference_goal_uses_forward_lookahead(self):
        controller = bench.DWAController()
        controller.set_reference(np.column_stack([
            np.linspace(0.0, 5.0, 51), np.zeros(51)
        ]))
        goal = controller.scoring_goal(
            np.zeros(6), np.array([10.0, 0.0]), [], 0.0, 0.0
        )
        self.assertGreaterEqual(goal[0], 2.5)
        self.assertLess(goal[0], 2.7)

    def test_dwa_reference_score_rewards_forward_progress(self):
        controller = bench.DWAController()
        controller.set_reference(np.column_stack([
            np.linspace(0.0, 5.0, 51), np.zeros(51)
        ]))
        stopped = np.zeros((bench.HORIZON_STEPS, 6))
        moving = stopped.copy()
        moving[:, 0] = np.linspace(0.1, 2.0, bench.HORIZON_STEPS)
        self.assertGreater(
            controller.trajectory_guidance_score(moving, np.zeros(6)),
            controller.trajectory_guidance_score(stopped, np.zeros(6)),
        )

    def test_dwa_reference_plan_returns_reachable_action(self):
        controller = bench.DWAController()
        controller.set_reference(np.column_stack([
            np.linspace(0.0, 5.0, 51), np.zeros(51)
        ]))
        controller.set_prediction_control_state((0.0, 0.0))
        action = controller.plan(np.zeros(6), np.array([5.0, 0.0]), [])
        self.assertIn(action, controller.candidate_actions(np.zeros(6), []))

    def test_rrt_allows_only_monotonic_escape_from_inflated_margin(self):
        scene = SimpleNamespace(
            obstacles=[(0.0, 0.0, 0.5)],
            y_bounds=None,
        )
        planner = RiskAwareRRTStar(risk_margin=0.42)
        self.assertTrue(planner._edge_free(
            np.array([1.2, 0.0]), np.array([2.0, 0.0]), scene
        ))
        self.assertFalse(planner._edge_free(
            np.array([1.2, 0.0]), np.array([1.1, 0.0]), scene
        ))
        self.assertFalse(planner._edge_free(
            np.array([2.0, 0.0]), np.array([1.2, 0.0]), scene
        ))
        self.assertFalse(planner._edge_free(
            np.array([0.9, 0.0]), np.array([2.0, 0.0]), scene
        ))

    def test_static_obstacle_map_never_shrinks_observed_radius(self):
        obstacle_map = StaticObstacleMap([(5.0, 0.0, 0.70)])
        obstacle_map.update([(5.02, 0.01, 0.62)])
        self.assertAlmostEqual(obstacle_map.obstacles[0][2], 0.70)
        self.assertTrue(obstacle_map.update([(5.04, 0.01, 0.76)]))
        self.assertAlmostEqual(obstacle_map.obstacles[0][2], 0.76)

    def test_mapped_safety_buffer_triggers_conservative_slowdown(self):
        state = np.zeros(6)
        state[3] = 0.2
        obstacle = [(1.68, 0.0, 0.5)]
        unbuffered = apply_safety_supervisor(
            (0.6, 0.3), state, obstacle, None,
        )
        buffered = apply_safety_supervisor(
            (0.6, 0.3), state, obstacle, None,
            clearance_buffer_m=PERCEPTION_BUFFER_M,
            slow_max_yaw_rate_rps=bench.MAX_W,
        )
        self.assertEqual(unbuffered[2], "pass")
        self.assertEqual(buffered[2], "slow")
        self.assertEqual(buffered[0][1], bench.MAX_W)


if __name__ == "__main__":
    unittest.main()
