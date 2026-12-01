#!/usr/bin/env python3
"""RoboDojo benchmark 节点入口（Dora）。

两种部署形态：

1. **本地（默认）**：本进程内建 Isaac（要求本进程跑在 RoboDojo conda env，py3.11）。
   ``serve: true`` 时还需要 ``forge_tool``——而它只有 py3.12 能 import，所以
   本地形态只能 autorun。
2. **远程（``remote_isaac: true``）**：本进程跑在 py3.12（能装 ``forge_tool``），
   Isaac 交给 ``isaac_worker_python`` 指的子进程。此时 ``serve`` 可用。

**启动顺序有硬约束**（本地形态）：Isaac Sim 的 ``AppLauncher`` 必须在 import 任何
isaaclab/omni 模块之前跑完，否则 Kit 起不来。所以 import 是分段的。
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# 子进程要继承的宿主环境（Isaac 相关）
_WORKER_ENV_KEYS = (
    "ROBODOJO_ROOT",
    "VK_ICD_FILENAMES",
    "LD_LIBRARY_PATH",
    "OMNI_KIT_ACCEPT_EULA",
    "ACCEPT_EULA",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "PYTHONPATH",
    "PATH",
    "HOME",
)


def _log(msg: str) -> None:
    print(f"[robodojo_bench] {msg}", flush=True)


def _build_remote_adapter(cfg, config_path: str):
    """py3.12 父进程：不碰 isaaclab，只拉起 py3.11 worker。"""
    from adapters.remote_adapter import RemoteAdapter, WorkerTransport

    env = {k: v for k, v in os.environ.items() if k in _WORKER_ENV_KEYS}
    transport = WorkerTransport(
        python=cfg.isaac_worker_python,
        config=config_path,
        env=env,
        log=_log,
    )
    return RemoteAdapter(transport, log=_log)


def _build_local_adapter(cfg):
    """py3.11 本进程：AppLauncher 必须先于任何 isaaclab import。"""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    app_args = parser.parse_args([])
    app_args.headless = True
    app_args.device = f"cuda:{cfg.device_id}"
    # 与官方 scripts/eval_policy.sh 对齐：enable_cameras 否则相机不渲染；
    # 两个扩展不显式 --enable 时 `from isaacsim.sensors.camera import Camera` 直接炸。
    app_args.enable_cameras = True
    app_args.kit_args = "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    simulation_app = AppLauncher(app_args).app
    _log(f"Isaac Sim 已启动 (device=cuda:{cfg.device_id}, headless, cameras enabled)")

    from adapters.robodojo_adapter import RoboDojoAdapter

    return RoboDojoAdapter(cfg, simulation_app, log=_log)


def main() -> int:
    # **先把配置路径定死成绝对路径**：后面可能 os.chdir 到 RoboDojo 仓库根。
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
        f"policy_id={cfg.policy_id} serve={cfg.serve} remote_isaac={cfg.remote_isaac} "
        f"→ {cfg.result_dir}"
    )

    if cfg.remote_isaac:
        adapter = _build_remote_adapter(cfg, config_path)
    else:
        adapter = _build_local_adapter(cfg)

    if cfg.serve:
        try:
            from bench_tool.node import run_serve_tool  # noqa: E402
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "serve 模式需要 forge_tool（仅 py3.12 可导入）。"
                "请设 remote_isaac: true 并用 py3.12 解释器启动本节点。"
            ) from exc
        return run_serve_tool(cfg, adapter, log=_log)

    from _core.node import run_node  # noqa: E402

    return run_node(cfg, adapter, log=_log)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
