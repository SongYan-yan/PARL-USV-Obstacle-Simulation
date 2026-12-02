"""Portable paths shared by the simulation scripts.

Environment variables override every external dependency so the repository
does not depend on a particular user name or home directory.
"""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"


def env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else Path(default).resolve()


RESULTS_ROOT = env_path("USV_SIM_RESULTS_DIR", ROOT / "results")
PARL_ROS_PACKAGE = env_path(
    "PARL_USV_ROS_PACKAGE", ROOT.parent / "bz" / "src" / "usv_control"
)
PARL_PROJECT_ROOT = env_path("PARL_PROJECT_ROOT", ROOT.parent / "PARL")
USV_DATA_ROOT = env_path("USV_DATA_ROOT", ROOT / "data")
FORMAL_RESULTS_ROOT = env_path(
    "USV_FORMAL_RESULTS_ROOT", RESULTS_ROOT / "chapter3_pipeline"
)
THESIS_FIGURES_DIR = env_path(
    "USV_THESIS_FIGURES_DIR", ROOT / "generated_figures"
)
UNCERTAINTY_PROFILE = CONFIG_DIR / "parl_uncertainty_profile.csv"
UNCERTAINTY_SUMMARY = CONFIG_DIR / "parl_uncertainty_summary.csv"

