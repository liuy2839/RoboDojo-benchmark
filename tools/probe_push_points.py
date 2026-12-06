"""检查"推动计划"的两个关键点是否可达（不用跑整集）。"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE) if os.path.basename(_HERE) == "tools" else _HERE
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np

QUAT_CURRENT = (0.707, 0.0, 0.0, 0.707)
Z_LEVELS = (0.80, 0.79, 0.78)
# 推工具的两个关键点（工具不同，起点不同）
# 关键结论：手臂横向可达大致 x ≲ 0.1，所以 x=0.24 的 tape 推不了；
# hammer(-0.358) / wrench(-0.223) 在可达区内，且从 -x 侧推是往 +x 走。
POINTS = {
    "behind_hammer": (-0.437, -0.107),
    "hammer": (-0.358, -0.117),
    "behind_wrench": (-0.302, -0.046),
    "wrench": (-0.223, -0.036),
    "toolbox": (0.046, -0.019),
}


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
            pose = np.array([xy[0], xy[1], z, *QUAT_CURRENT])
            try:
                result = manager.solve_ik(
                    target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
                )
                status = str((result or {}).get("status"))
                joints = np.asarray((result or {}).get("joint_value", []), dtype=float).reshape(-1)
                jtxt = np.round(joints, 2).tolist() if joints.size else None
            except Exception as exc:  # noqa: BLE001
                status, jtxt = f"error:{type(exc).__name__}", None
            print(f"  {label:12s} z={z:.2f} status={status} joints={jtxt}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
