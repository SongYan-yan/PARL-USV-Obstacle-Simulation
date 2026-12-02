#!/usr/bin/env python3
"""Data-identified hidden USV plant used only as the simulation environment."""

from collections import deque
import json
from pathlib import Path

import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class IdentifiedUSVPlant:
    """Three-DOF grey-box plant with asymmetric first-order actuators.

    The avoidance algorithms do not receive these parameters. Their rollouts
    continue to use the nominal model, while this object advances the hidden
    simulation state.
    """

    def __init__(self, config, seed=0, sample_parameters=True):
        self.config = dict(config)
        center = self.config["parameters"]
        bootstrap_samples = self.config.get("bootstrap_samples", [])
        if sample_parameters and bootstrap_samples:
            center = bootstrap_samples[int(seed) % len(bootstrap_samples)]
        spread = self.config.get("bootstrap_std", {})
        rng = np.random.default_rng(seed + 29071)

        def sampled(name, positive=True):
            value = float(center[name])
            # Complete bootstrap vectors preserve parameter correlations. The
            # independent-normal fallback is retained for legacy configs.
            sigma = (
                float(spread.get(name, 0.0))
                if sample_parameters and not bootstrap_samples else 0.0
            )
            result = value + rng.normal(0.0, sigma)
            return max(result, 1e-6) if positive else result

        self.mass = np.asarray(self.config["fixed_parameters"]["mass"], dtype=float)
        self.arm = float(self.config["fixed_parameters"]["thruster_arm_m"])
        self.linear = np.array([sampled("Xu"), sampled("Yv"), sampled("Nr")])
        self.quadratic = np.array([sampled("Xuu"), sampled("Yvv"), sampled("Nrr")])
        self.gain_left = sampled("gain_left")
        self.gain_right = sampled("gain_right")
        self.tau_left = sampled("tau_left_s")
        self.tau_right = sampled("tau_right_s")
        self.delay_steps = int(center.get(
            "delay_steps", self.config["parameters"]["delay_steps"]
        ))
        self.delay = deque(maxlen=self.delay_steps + 1)
        self.actual_left = 0.0
        self.actual_right = 0.0

    @classmethod
    def from_json(cls, path, seed=0, sample_parameters=True):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload, seed=seed, sample_parameters=sample_parameters)

    def reset(self, command=(0.0, 0.0)):
        left, right = map(float, command)
        self.delay.clear()
        for _ in range(self.delay_steps + 1):
            self.delay.append((left, right))
        self.actual_left = self.gain_left * left
        self.actual_right = self.gain_right * right

    def step(self, state, command_left, command_right, dt, current_xy=(0.0, 0.0)):
        if not self.delay:
            self.reset((command_left, command_right))
        self.delay.append((float(command_left), float(command_right)))
        delayed_left, delayed_right = self.delay[0]
        target_left = self.gain_left * delayed_left
        target_right = self.gain_right * delayed_right
        alpha_left = 1.0 - np.exp(-dt / self.tau_left)
        alpha_right = 1.0 - np.exp(-dt / self.tau_right)
        self.actual_left += alpha_left * (target_left - self.actual_left)
        self.actual_right += alpha_right * (target_right - self.actual_right)

        x, y, psi, u, v, r = np.asarray(state, dtype=float)
        nu = np.array([u, v, r])
        m11 = self.mass[0]
        coriolis = np.array([
            [0.0, 0.0, -m11 * v],
            [0.0, 0.0, m11 * u],
            [m11 * v, -m11 * u, 0.0],
        ])
        damping = np.diag(self.linear + self.quadratic * np.abs(nu))
        tau = np.array([
            self.actual_left + self.actual_right,
            0.0,
            (self.actual_right - self.actual_left) * self.arm,
        ])
        nu_dot = np.linalg.solve(
            np.diag(self.mass), tau - coriolis @ nu - damping @ nu
        )
        nu_new = nu + nu_dot * dt
        rotation = np.array([
            [np.cos(psi), -np.sin(psi), 0.0],
            [np.sin(psi), np.cos(psi), 0.0],
            [0.0, 0.0, 1.0],
        ])
        eta_dot = rotation @ nu_new
        eta_dot[:2] += np.asarray(current_xy, dtype=float)
        eta_new = np.array([x, y, psi]) + eta_dot * dt
        eta_new[2] = wrap(eta_new[2])
        return np.concatenate([eta_new, nu_new])
