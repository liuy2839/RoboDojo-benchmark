"""在物体正上方沿 z 扫，测"朝下姿态"的最低可达高度。

结论怎么读：
* 能在 z≈0.78 附近 Success → 手臂够得着，问题在执行/闭合时机；
* 只能到 0.85 以上 → 物理上够不到桌面，需要改基座高度/姿态或换抓取策略。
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

HAMMER_XY = (-0.358, -0.117)
Z_LEVELS = (0.92, 0.88, 0.85, 0.82, 0.80, 0.78, 0.76, 0.74, 0.72)
# wxyz：绕 x 转 180° = 夹爪朝下
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)
# wxyz：当前初始姿态（水平）
CURRENT_QUAT = (0.707, 0.0, 0.0, 0.707)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", default="store_tools_in_toolbox")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ.get("ROBODOJO_ROOT")
    if not dojo_root:
        raise SystemExit("必须设置 ROBODOJO_ROOT")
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
    print("[reach] Isaac 就绪", flush=True)

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: print(f"[reach] {m}", flush=True))
    env.reset_episode(args.suite, 0)

    manager = env._env.robot_manager
    robot = next(
        r for r in manager.robot_list
        if getattr(r, "type", None) == "target" and str(r.arm_name).startswith("left")
    )

    def solve(pose: np.ndarray) -> str:
        try:
            result = manager.solve_ik(
                target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
            )
            status = str((result or {}).get("status"))
            joints = np.asarray((result or {}).get("joint_value", []), dtype=float).reshape(-1)
            if joints.size:
                status += f" joints={np.round(joints, 2).tolist()}"
            return status
        except Exception as exc:  # noqa: BLE001
            return f"error:{type(exc).__name__}"

    print("\n=== 朝下姿态（绕 x 180°）沿 z 扫描 ===", flush=True)
    for z in Z_LEVELS:
        pose = np.array([HAMMER_XY[0], HAMMER_XY[1], z, *DOWN_QUAT])
        print(f"  down  z={z:.2f}  {solve(pose)}", flush=True)

    print("\n=== 当前水平姿态沿 z 扫描（对照）===", flush=True)
    for z in Z_LEVELS:
        pose = np.array([HAMMER_XY[0], HAMMER_XY[1], z, *CURRENT_QUAT])
        print(f"  horiz z={z:.2f}  {solve(pose)}", flush=True)

    env.close()
    print("[reach] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
