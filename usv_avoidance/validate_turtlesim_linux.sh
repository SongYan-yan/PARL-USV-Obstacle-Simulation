#!/usr/bin/env bash
set -euo pipefail

# Source ROS when this script is run from a plain shell.
if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/turtlesim_linux_validation.py" "$@"
