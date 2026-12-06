"""量出夹爪指的相对位置：`left_ee_pose` 到底在夹爪的哪个点上。

抓取失败的直接原因是"手指够不到物体"。要修就得知道两指相对 EE 坐标系的偏移，
而不是猜。这个探针打印：

* 观测 `left_ee_pose`；
* robot 对象上与 link/finger 相关的属性；
* 用 ``get_link_pose`` 拿到的各 finger link 世界位姿（能拿到几个算几个）。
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
    print("[finger] Isaac 就绪", flush=True)

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: print(f"[finger] {m}", flush=True))
    obs = env.reset_episode(args.suite, 0)

    manager = env._env.robot_manager
    robot = next(
        r for r in manager.robot_list
        if getattr(r, "type", None) == "target" and str(r.arm_name).startswith("left")
    )

    state = env.to_state(obs)
    names = list(env.state_joint_names())
    by_name = dict(zip(names, np.asarray(state, dtype=float).tolist(), strict=False))
    ee = np.array([by_name[f"left_ee_pose.{i}"] for i in range(7)], dtype=float)
    print(f"[finger] left_ee_pose = {np.round(ee, 4).tolist()}", flush=True)

    print("\n=== robot 上与 link/finger/gripper 相关的属性 ===", flush=True)
    for attr in dir(robot):
        if any(key in attr.lower() for key in ("link", "finger", "gripper", "tool", "tcp")):
            try:
                value = getattr(robot, attr)
            except Exception:  # noqa: BLE001
                continue
            if callable(value) or attr.startswith("__"):
                continue
            if isinstance(value, (str, int, float, list, tuple)):
                print(f"  {attr} = {value}", flush=True)
            elif isinstance(value, dict):
                print(f"  {attr} = dict(keys={list(value)[:6]})", flush=True)

    print("\n=== 尝试用 get_link_pose 取指/夹爪 link 的位姿 ===", flush=True)
    candidates = [
        "left_finger", "left_finger1", "left_finger2", "finger1", "finger2",
        "left_gripper", "gripper", "left_tool", "tool", "left_tcp", "tcp",
        "joint7", "joint8", "left_ee", "end_effector",
    ]
    for name in candidates:
        try:
            pose = manager.get_link_pose(robot, name, env_idx_list=[0], is_relative=False)
            item = pose[0] if isinstance(pose, (list, tuple)) else pose
            if isinstance(item, dict):
                key = 0 if 0 in item else next(iter(item), None)
                item = item.get(key, item) if key is not None else item
            arr = np.asarray(item, dtype=float).reshape(-1)[:7]
            if arr.size >= 3:
                offset = arr[:3] - ee[:3]
                print(f"  {name:14s} pos={np.round(arr[:3], 4).tolist()} "
                      f"offset_from_ee={np.round(offset, 4).tolist()} "
                      f"|d|={float(np.linalg.norm(offset)):.4f}", flush=True)
        except Exception:  # noqa: BLE001
            continue

    env.close()
    print("[finger] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
