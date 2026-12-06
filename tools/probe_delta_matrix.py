"""打印 robot.delta_matrix / inv_delta_matrix，确认 TCP→endlink 修正是否有实际内容。"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE) if os.path.basename(_HERE) == "tools" else _HERE
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", default="store_tools_in_toolbox")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ.get("ROBODOJO_ROOT")
    for path in (os.path.join(dojo_root, "XPolicyLab"), dojo_root, _REPO):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(dojo_root)

    import argparse as _ap

    from isaaclab.app import AppLauncher

    ap = _ap.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    app_args = ap.parse_args([])
    app_args.headless = True
    app_args.device = args.device
    app_args.enable_cameras = True
    app_args.kit_args = "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
    app = AppLauncher(app_args).app

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: None)
    env.reset_episode(args.suite, 0)
    manager = env._env.robot_manager

    for robot in manager.robot_list:
        if getattr(robot, "type", None) != "target":
            continue
        print(f"[delta] {robot.arm_name} ee_link={getattr(robot,'ee_link_name',None)} "
              f"gripper={getattr(robot,'gripper_name',None)} "
              f"bias={getattr(robot,'gripper_bias',None)}", flush=True)
        print(f"  delta_matrix     = {np.round(np.asarray(robot.delta_matrix, dtype=float), 4).tolist()}",
              flush=True)
        print(f"  inv_delta_matrix = {np.round(np.asarray(robot.inv_delta_matrix, dtype=float), 4).tolist()}",
              flush=True)
        ident = np.allclose(np.asarray(robot.delta_matrix, dtype=float), np.eye(3))
        print(f"  delta 是否单位阵: {ident}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
