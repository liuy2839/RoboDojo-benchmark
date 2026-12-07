"""扫多个任务的首帧场景，打印各物体高度 —— 找出物体本身够高的任务。

背景：ARX X5 底座在 z=0.765，末端最低只能到 z≈0.78，桌面物体（z≈0.776）抓不到。
如果某个任务的物体本身就在 z≥0.82（挂在架子上、插在筒里），就有机会。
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

DEFAULT_TASKS = [
    "fill_pen_holder",
    "insert_tubes",
    "hang_mugs",
    "insert_key",
    "classify_objects",
    "general_pickup",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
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
    print("[heights] Isaac 就绪", flush=True)

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: None)

    for task in tasks:
        try:
            obs = env.reset_episode(task, 0)
            objects = env.to_scene_objects(obs) or []
            print(f"\n[heights] === {task} === step_lim={getattr(env, 'episode_step_lim', '?')}",
                  flush=True)
            for item in objects:
                name = item.get("name") if isinstance(item, dict) else None
                pos = item.get("position") if isinstance(item, dict) else None
                if not name or not pos:
                    continue
                print(f"    {name:24s} z={float(pos[2]):.3f} xy=({float(pos[0]):.3f},{float(pos[1]):.3f})",
                      flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[heights] === {task} === 失败: {type(exc).__name__}: {exc}", flush=True)

    env.close()
    print("[heights] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
