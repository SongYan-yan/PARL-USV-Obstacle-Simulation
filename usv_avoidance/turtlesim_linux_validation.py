#!/usr/bin/env python3
"""Minimal Linux/ROS Noetic validation for the turtlesim demo.

By default this performs installation/import checks only.  Pass --runtime on a
desktop with a DISPLAY to start turtlesim, command the turtle, and verify that
its pose changes.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time


def check_installation():
    required = ["roscore", "rosrun"]
    missing = [cmd for cmd in required if shutil.which(cmd) is None]
    if missing:
        print("FAIL: missing ROS commands: " + ", ".join(missing))
        return False
    try:
        import rospy  # noqa: F401
        import turtlesim  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on host ROS setup
        print(f"FAIL: Python ROS/turtlesim import: {exc}")
        return False
    print("PASS: ROS commands and turtlesim Python modules are available")
    return True


def runtime_check():
    if not os.environ.get("DISPLAY"):
        print("SKIP: --runtime needs a graphical Linux session (DISPLAY is unset)")
        return True
    import rospy
    from geometry_msgs.msg import Twist
    from turtlesim.msg import Pose

    roscore = subprocess.Popen(["roscore"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    turtle = None
    try:
        time.sleep(2)
        turtle = subprocess.Popen(["rosrun", "turtlesim", "turtlesim_node"],
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        rospy.init_node("turtlesim_linux_validation", anonymous=True)
        pose = rospy.wait_for_message("/turtle1/pose", Pose, timeout=10)
        publisher = rospy.Publisher("/turtle1/cmd_vel", Twist, queue_size=1)
        rospy.sleep(0.5)
        start_x = pose.x
        command = Twist()
        command.linear.x = 1.0
        deadline = time.time() + 2.0
        while time.time() < deadline and not rospy.is_shutdown():
            publisher.publish(command)
            rospy.sleep(0.1)
        publisher.publish(Twist())
        end = rospy.wait_for_message("/turtle1/pose", Pose, timeout=3)
        moved = abs(end.x - start_x) > 0.05
        print("PASS: turtlesim runtime and motion" if moved else
              "FAIL: turtle pose did not change")
        return moved
    except Exception as exc:
        print(f"FAIL: turtlesim runtime: {exc}")
        return False
    finally:
        if turtle:
            turtle.terminate()
        roscore.terminate()
        for process in (turtle, roscore):
            if process:
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true",
                        help="also launch turtlesim and verify turtle motion")
    args = parser.parse_args()
    ok = check_installation()
    if ok and args.runtime:
        ok = runtime_check()
    print("Linux turtlesim validation: PASS" if ok else
          "Linux turtlesim validation: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
