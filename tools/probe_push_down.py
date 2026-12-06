"""检查"朝下姿态"下推动路径的可达性（指尖比末端 link 低约 10 cm）。"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE) if os.path.basename(_HERE) == "tools" else _HERE
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np

DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)
POINTS = {
    "behind_hammer": (-0.437, -0.107),
    "hammer": (-0.358, -0.117),
    "toolbox": (0.046, -0.019),
}
Z_LEVELS = (0.92, 0.88, 0.86, 0.85, 0.84, 0.82)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", default="store_tools_in_toolbox")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ["ROBODOJO_ROOT"]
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
    robot = next(
        r for r in manager.robot_list
        if getattr(r, "type", None) == "target" and str(r.arm_name).startswith("left")
    )

    for label, xy in POINTS.items():
        for z in Z_LEVELS:
            pose = np.array([xy[0], xy[1], z, *DOWN_WXYZ])
            try:
                result = manager.solve_ik(
                    target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
                )
                status = str((result or {}).get("status"))
            except Exception as exc:  # noqa: BLE001
                status = f"error:{type(exc).__name__}"
            print(f"  {label:14s} down z={z:.2f} {status}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
