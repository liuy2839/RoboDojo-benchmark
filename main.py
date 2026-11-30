#!/usr/bin/env python3
"""RoboDojo benchmark 节点入口（Dora）。

**启动顺序有硬约束**：Isaac Sim 的 ``AppLauncher`` 必须在 import 任何
isaaclab/omni 相关模块之前跑完，否则 Kit 起不来。所以本文件的 import 是分段的，
不要为了"整洁"把下半段的 import 提到顶上。

两种运行方式（同一个入口）：

- ``serve: false``（默认）autorun：起来 → 握手 → 跑完配置里的批次 → 退出
- ``serve: true``：常驻，注册 ``benchmark.controller``（describe Query + run Session）
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _log(msg: str) -> None:
    print(f"[robodojo_bench] {msg}", flush=True)


def main() -> int:
    # **先把配置路径定死成绝对路径**：下面会 os.chdir 到 RoboDojo 仓库根，
    # 之后任何相对路径都会解析到那边去。
    config_path = os.environ.get("BENCHMARK_CONFIG", os.path.join(_HERE, "config.yaml"))
    if not os.path.isabs(config_path):
        config_path = os.path.join(_HERE, config_path)

    dojo_root = os.environ.get("ROBODOJO_ROOT")
    if not dojo_root or not os.path.isdir(dojo_root):
        raise RuntimeError("必须设置 ROBODOJO_ROOT 指向 RoboDojo 仓库根目录")
    for path in (dojo_root, _HERE):
        if path not in sys.path:
            sys.path.insert(0, path)
    # 官方代码里到处用相对路径（eval_result/ 等），CWD 必须是仓库根。
    os.chdir(dojo_root)

    from config import load_config  # noqa: E402  (本目录的 config.py)

    cfg = load_config(config_path)
    _log(
        f"配置：env_cfg={cfg.env_cfg_type} action_type={cfg.action_type} "
        f"policy_id={cfg.policy_id} serve={cfg.serve} → {cfg.result_dir}"
    )

    # ---- 第一段结束：下面开始碰 Isaac Sim ----
    from isaaclab.app import AppLauncher  # noqa: E402

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    app_args = parser.parse_args([])
    app_args.headless = True
    app_args.device = f"cuda:{cfg.device_id}"
    # 与官方 scripts/eval_policy.sh 的启动参数对齐（2026-11-18 联调实锤）：
    #   enable_cameras=True → 选带渲染的 headless experience（否则相机传感器不渲染，
    #     策略侧拿到的全是空帧）；
    #   sensors.camera / replicator.behavior 不显式 --enable，RoboDojo env 里
    #     `from isaacsim.sensors.camera import Camera` 直接 ModuleNotFound。
    app_args.enable_cameras = True
    app_args.kit_args = "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    simulation_app = AppLauncher(app_args).app
    _log(f"Isaac Sim 已启动 (device=cuda:{cfg.device_id}, headless, cameras enabled)")

    # ---- 第二段：Kit 起来了，现在才能 import 依赖它的东西 ----
    from adapters.robodojo_adapter import RoboDojoAdapter  # noqa: E402

    adapter = RoboDojoAdapter(cfg, simulation_app, log=_log)

    if cfg.serve:
        from bench_tool.node import run_serve_tool  # noqa: E402

        return run_serve_tool(cfg, adapter, log=_log)

    from _core.node import run_node  # noqa: E402

    return run_node(cfg, adapter, log=_log)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
