#!/usr/bin/env python3
"""只读复现两套Fossen参数的阶跃响应，帮助统一论文与部署模型。"""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DT = 0.1
DURATION = 15.0
THRUSTER_ARM = 0.19
MASS_MATRIX = np.diag([9.82, 17.39, 2.93])

PARAMETER_SETS = {
    'preprocessing_2.53_5.68': {
        'linear': np.array([4.61, 7.39, 2.53]),
        'quadratic': np.array([11.00, 33.63, 5.68]),
    },
    'deployed_parl_9.83_16.05': {
        'linear': np.array([4.61, 7.39, 9.83]),
        'quadratic': np.array([11.00, 33.63, 16.05]),
    },
}


def dynamics_step(state, thrust_left, thrust_right, params, dt):
    x, y, psi, u, v, r = state
    nu = np.array([u, v, r], dtype=float)
    m11 = MASS_MATRIX[0, 0]
    coriolis = np.array([
        [0.0, 0.0, -m11 * v],
        [0.0, 0.0, m11 * u],
        [m11 * v, -m11 * u, 0.0],
    ])
    damping = np.diag(
        params['linear'] + params['quadratic'] * np.abs(nu)
    )
    tau = np.array([
        thrust_left + thrust_right,
        0.0,
        (thrust_right - thrust_left) * THRUSTER_ARM,
    ])
    nu_dot = np.linalg.solve(
        MASS_MATRIX, tau - coriolis @ nu - damping @ nu
    )
    nu_new = nu + nu_dot * dt
    rotation = np.array([
        [np.cos(psi), -np.sin(psi), 0.0],
        [np.sin(psi), np.cos(psi), 0.0],
        [0.0, 0.0, 1.0],
    ])
    eta_new = np.array([x, y, psi]) + rotation @ nu_new * dt
    eta_new[2] = (eta_new[2] + np.pi) % (2.0 * np.pi) - np.pi
    return np.concatenate([eta_new, nu_new])


def thrust_profile(time_value):
    """0-3 s静止，3-7 s直行，7-12 s差速转向，随后恢复直行。"""
    if time_value < 3.0:
        return 2.0, 2.0
    if time_value < 7.0:
        return 6.0, 6.0
    if time_value < 12.0:
        return 4.0, 8.0
    return 6.0, 6.0


def simulate(params):
    steps = int(DURATION / DT) + 1
    times = np.arange(steps) * DT
    states = np.zeros((steps, 6), dtype=float)
    thrusts = np.zeros((steps, 2), dtype=float)
    for index in range(steps - 1):
        left, right = thrust_profile(times[index])
        thrusts[index] = [left, right]
        states[index + 1] = dynamics_step(
            states[index], left, right, params, DT
        )
    thrusts[-1] = thrusts[-2]
    return times, states, thrusts


def save_results(all_results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (times, states, thrusts) in all_results.items():
        for index, time_value in enumerate(times):
            rows.append({
                'model': name,
                'time': time_value,
                'x': states[index, 0],
                'y': states[index, 1],
                'psi': states[index, 2],
                'u': states[index, 3],
                'v': states[index, 4],
                'r': states[index, 5],
                'T_left': thrusts[index, 0],
                'T_right': thrusts[index, 1],
            })
    pd.DataFrame(rows).to_csv(
        output_dir / 'physics_parameter_comparison.csv', index=False
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for name, (times, states, _) in all_results.items():
        axes[0, 0].plot(states[:, 0], states[:, 1], label=name)
        axes[0, 1].plot(times, states[:, 3], label=name)
        axes[1, 0].plot(times, states[:, 5], label=name)
        axes[1, 1].plot(times, np.degrees(states[:, 2]), label=name)
    axes[0, 0].set(xlabel='x [m]', ylabel='y [m]', title='Planar trajectory')
    axes[0, 0].axis('equal')
    axes[0, 1].set(xlabel='Time [s]', ylabel='u [m/s]', title='Surge velocity')
    axes[1, 0].set(xlabel='Time [s]', ylabel='r [rad/s]', title='Yaw rate')
    axes[1, 1].set(xlabel='Time [s]', ylabel='Heading [deg]', title='Heading')
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / 'physics_parameter_comparison.png', dpi=220)
    fig.savefig(output_dir / 'physics_parameter_comparison.pdf')
    plt.close(fig)


def main():
    results = {
        name: simulate(params) for name, params in PARAMETER_SETS.items()
    }
    output_dir = Path(__file__).resolve().parent / 'results'
    save_results(results, output_dir)
    print(f'Results written to: {output_dir}')
    for name, (_, states, _) in results.items():
        print(
            f'{name}: final=(x={states[-1, 0]:.3f}, '
            f'y={states[-1, 1]:.3f}, psi={np.degrees(states[-1, 2]):.2f} deg), '
            f'peak|r|={np.max(np.abs(states[:, 5])):.4f} rad/s'
        )


if __name__ == '__main__':
    main()
