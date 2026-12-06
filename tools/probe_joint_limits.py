"""判定"够不到"是硬件限位还是 IK 越界。

做法：对同一 xy 的不同 z 求 IK，把返回的关节角和 robot 的关节限位比对。
* 关节角贴着限位 → 硬件到极限（真的够不到）；
* 关节角远在限位内但 IK 失败 → 求解器配置问题；
* 关节角超限位 → 官方 IK 越界，控制器会截断（这是我们看到的"停在 4.9cm"）。
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE) if os.path.basename(_HERE) == "tools" else _HERE
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np

Z_LEVELS = (0.92, 0.86, 0.82, 0.80, 0.78, 0.76)
XY = (-0.358, -0.117)
QUAT_CURRENT = (0.707, 0.0, 0.0, 0.707)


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
    robot = next(
        r for r in manager.robot_list
        if getattr(r, "type", None) == "target" and str(r.arm_name).startswith("left")
    )

    print("=== robot 上与 limit 相关的属性 ===", flush=True)
    for attr in dir(robot):
        if "limit" in attr.lower():
            try:
                value = getattr(robot, attr)
            except Exception:  # noqa: BLE001
                continue
            if not callable(value) and not attr.startswith("__"):
                print(f"  {attr} = {value}", flush=True)

    planner = manager.ik_solver[robot.robot_name]
    print("\n=== planner 上的限位 ===", flush=True)
    for attr in dir(planner):
        if "limit" in attr.lower() or "bound" in attr.lower():
            try:
                value = getattr(planner, attr)
            except Exception:  # noqa: BLE001
                continue
            if not callable(value) and not isinstance(value, type):
                arr = np.asarray(value) if not isinstance(value, (str, int, float)) else value
                print(f"  {attr} = {arr}", flush=True)

    print("\n=== 各 z 的 IK 解与限位比对 ===", flush=True)
    for z in Z_LEVELS:
        pose = np.array([XY[0], XY[1], z, *QUAT_CURRENT])
        try:
            result = manager.solve_ik(
                target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  z={z:.2f} error {type(exc).__name__}: {exc}", flush=True)
            continue
        status = str((result or {}).get("status"))
        joints = np.asarray((result or {}).get("joint_value", []), dtype=float).reshape(-1)
        print(f"  z={z:.2f} status={status} joints={np.round(joints, 3).tolist()}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
