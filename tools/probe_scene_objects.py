"""一次性探查：多个 RoboDojo 任务的 scene_objects（找带 region 的任务）。

跑在 py3.11 的 RoboDojo 环境里（需要 ROBODOJO_ROOT / VK_ICD / LD_LIBRARY_PATH）。
复用节点自己的 RoboDojoEpisodeEnv，保证与评测时完全同一条路径。
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# 仓库根按本文件位置推导，不要写死机器路径（换机器即失效）
_REPO = os.path.dirname(_HERE)
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REGION_TYPES = ("geometry", "articulation")
REGION_KEYWORDS = ("dustbin", "bin", "zone", "region", "container", "box", "holder", "vase", "cup")


def _is_region(obj: dict) -> bool:
    name = str(obj.get("name", "")).lower()
    if obj.get("type") not in REGION_TYPES:
        return False
    return any(k in name for k in REGION_KEYWORDS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ.get("ROBODOJO_ROOT")
    if not dojo_root:
        raise SystemExit("必须设置 ROBODOJO_ROOT")
    policylab = os.path.join(dojo_root, "XPolicyLab")
    for path in (policylab, dojo_root, _REPO):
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
    print(f"[probe] Isaac 起来了（device={args.device}）", flush=True)

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: print(f"[probe] {m}", flush=True))

    for task in args.tasks:
        try:
            obs = env.reset_episode(task, 0)
            # scene_objects 由 env.to_scene_objects() 组装（adapter.to_extras 也走这里）
            objects = env.to_scene_objects(obs) or []
            regions = [o for o in objects if _is_region(o)]
            types = sorted({str(o.get("type")) for o in objects})
            print(f"\n[probe] === {task} ===", flush=True)
            print(f"[probe]   objects={len(objects)} types={types} regions={len(regions)}", flush=True)
            for o in objects[:10]:
                mark = "R" if _is_region(o) else " "
                print(f"[probe]   [{mark}] {o.get('name')} ({o.get('type')})", flush=True)
            if regions:
                print(f"[probe]   ✅ 有 region：{[o.get('name') for o in regions]}", flush=True)
        except Exception as exc:  # noqa: BLE001 - 单个任务失败不影响其它
            print(f"[probe] {task} 失败：{type(exc).__name__}: {exc}", flush=True)

    env.close()
    print("[probe] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
