"""RoboDojo 节点配置：共有字段来自 ``_core``，这里只加 RoboDojo 特有的。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from _core.config import BaseBenchmarkConfig, fill_base, read_yaml


@dataclass
class RoboDojoConfig(BaseBenchmarkConfig):
    benchmark: str = "robodojo"

    # ---- 环境口径（决定动作/观测的维度与语义）----
    env_cfg_type: str = "arx_x5"
    action_type: str = "joint"          # joint | ee；必须与策略侧一致
    device_id: int = 0                  # 进程内 cuda:N（外面用 CUDA_VISIBLE_DEVICES 选卡）
    # 官方 env_cfg 组装要用的标签（robodojo_env._build_env_cfg 会读；旧仓默认 "forge"）
    additional_info: str = "forge"

    # ---- 任务清单 ----
    # 空 = 单任务模式：suite 就是要跑的任务名（与旧仓"空清单按单任务处理"一致）。
    # 非空 = 多任务模式：task_ids 索引这个列表。
    tasks: list[str] = field(default_factory=list)
    init_states_per_task: int = 50      # 布局数**预估**；真实值以 Eval_Layout 清单为准

    # ---- 观测通道 ----
    camera_map: dict[str, str] = field(
        default_factory=lambda: {
            "image/head": "cam_head",
            "image/left_wrist": "cam_left_wrist",
            "image/right_wrist": "cam_right_wrist",
        }
    )
    publish_scene_objects: bool = False  # ReKep 等 scene_objects 感知策略要开
    publish_camera_info: bool = False    # 相机内/外参（JSON）
    publish_depth: bool = False          # depth/<cam>（Image 32FC1）

    # ---- 协议 / 稳健性 ----
    # 握手模式：
    #   required（默认）——评测端主动拉 describe，校验策略自报契约；对端无 describe 会超时失败
    #   optional        ——不等 describe，只靠"首帧动作分量名"校验（对端是标准 policy 节点、
    #                      例如 operator-lerobot-runner 时用这个）。此时拿不到 weight_id。
    handshake_mode: str = "required"
    # ---- 远程 Isaac（serve 在 py3.12 跑、Isaac 在 py3.11 子进程跑）----
    # forge_tool 1.0.0 用了 PEP 695 的 `type X = ...`，只有 py3.12 能 import；
    # Isaac Sim 5.1 只有 py3.11 的 wheel。把进程边界放在 adapter 上解决。
    # 打开后本进程不建 Isaac，改为拉起 isaac_worker_python 指的子进程。
    remote_isaac: bool = False
    isaac_worker_python: str = ""        # RoboDojo conda env 的 python（py3.11）
    # chunk 末补查口径（RoboDojo 的 is_episode_end() 每 chunk 多查一次，影响分数）：
    #   >1  按配置数：每 N 个动作算一次 chunk 末（对不发哨兵的第三方 chunk 策略用）
    #   1   每个动作都是 chunk 末（每帧制策略，等价 N=1 chunk）
    #   0   不补（只认策略自己发的 effort 哨兵；不发就少查，分数偏低）
    # 优先级：策略哨兵 > chunk_size。两者都记进结果的 protocol 字段，便于对分。
    chunk_size: int = 0
    reset_ack_timeout_s: float = 5.0     # 等 policy_command_status(reset_scene done) 的兜底
    watchdog_s: float = 20.0             # 等 action 多久算"卡住"，触发重发（0=不重发）
    give_up_after_s: float = 900.0       # 累计等待上限 → 回合 failed（0=不限）
    max_republishes: int = 30            # 重发上限 → 回合 failed（0=不限）
    max_steps_default: int = 1050        # 步数预算兜底；实际以环境 step_lim 为准
    handshake_timeout_s: float = 900.0   # 等 describe 应答上限（模型冷加载可能几分钟）
    raw_path: str = ""                   # 本配置的来源路径（写进日志/结果，便于追溯）


def load_config(path: str | Path) -> RoboDojoConfig:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"评测配置不存在：{path}（用 BENCHMARK_CONFIG 指定绝对路径）"
        )
    data = read_yaml(path)

    cfg = RoboDojoConfig()
    fill_base(cfg, data)

    cfg.env_cfg_type = str(data.get("env_cfg_type", cfg.env_cfg_type))
    cfg.action_type = str(data.get("action_type", cfg.action_type)).strip().lower()
    if cfg.action_type not in ("joint", "ee"):
        raise ValueError(f'action_type 必须是 "joint" 或 "ee"，收到 {cfg.action_type!r}')
    cfg.device_id = int(data.get("device_id", cfg.device_id))
    cfg.additional_info = str(data.get("additional_info", cfg.additional_info))

    tasks = data.get("tasks") or []
    if not isinstance(tasks, list):
        raise ValueError("tasks 必须是任务名列表（空列表 = 单任务模式）")
    cfg.tasks = [str(t) for t in tasks]
    cfg.init_states_per_task = int(data.get("init_states_per_task", cfg.init_states_per_task))
    if cfg.init_states_per_task < 1:
        raise ValueError("init_states_per_task 必须 ≥1")

    camera_map = data.get("camera_map", cfg.camera_map)
    if not isinstance(camera_map, dict) or not camera_map:
        raise ValueError("camera_map 必须是非空 mapping（dora 通道名 → 相机名）")
    cfg.camera_map = {str(k): str(v) for k, v in camera_map.items()}

    cfg.publish_scene_objects = bool(
        data.get("publish_scene_objects", cfg.publish_scene_objects)
    )
    cfg.publish_camera_info = bool(data.get("publish_camera_info", cfg.publish_camera_info))
    cfg.publish_depth = bool(data.get("publish_depth", cfg.publish_depth))

    cfg.reset_ack_timeout_s = float(data.get("reset_ack_timeout_s", cfg.reset_ack_timeout_s))
    cfg.handshake_mode = str(data.get("handshake", cfg.handshake_mode)).strip().lower()
    if cfg.handshake_mode not in ("required", "optional"):
        raise ValueError(
            f'handshake 必须是 "required" 或 "optional"，收到 {cfg.handshake_mode!r}'
        )
    cfg.chunk_size = int(data.get("chunk_size", cfg.chunk_size))
    if cfg.chunk_size < 0:
        raise ValueError(f"chunk_size 必须 ≥ 0（0 = 只认策略哨兵），收到 {cfg.chunk_size}")
    cfg.remote_isaac = bool(data.get("remote_isaac", cfg.remote_isaac))
    cfg.isaac_worker_python = str(
        data.get("isaac_worker_python", cfg.isaac_worker_python) or ""
    )
    if cfg.remote_isaac and not cfg.isaac_worker_python:
        raise ValueError(
            "remote_isaac: true 时必须给 isaac_worker_python（RoboDojo env 的 python 绝对路径）"
        )
    cfg.watchdog_s = float(data.get("watchdog_s", cfg.watchdog_s))
    cfg.give_up_after_s = float(data.get("give_up_after_s", cfg.give_up_after_s))
    cfg.max_republishes = int(data.get("max_republishes", cfg.max_republishes))
    cfg.max_steps_default = int(data.get("max_steps_default", cfg.max_steps_default))
    cfg.handshake_timeout_s = float(
        data.get("handshake_timeout_s", cfg.handshake_timeout_s)
    )

    for name in ("reset_ack_timeout_s", "watchdog_s", "give_up_after_s"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} 必须 ≥ 0（0 = 关闭）")
    if cfg.max_republishes < 0:
        raise ValueError("max_republishes 必须 ≥ 0（0 = 不限）")
    if cfg.max_steps <= 0:
        cfg.max_steps = cfg.max_steps_default

    # 结果目录：相对路径按 YAML 所在目录解析（不是 cwd —— dora 的 cwd 不可控）
    result_dir = Path(cfg.result_dir).expanduser()
    if not result_dir.is_absolute():
        result_dir = (path.parent / result_dir).resolve()
    cfg.result_dir = str(result_dir)

    if cfg.record_dir:
        record_dir = Path(str(cfg.record_dir)).expanduser()
        if not record_dir.is_absolute():
            record_dir = (path.parent / record_dir).resolve()
        cfg.record_dir = str(record_dir)

    cfg.raw_path = str(path)
    return cfg


__all__ = ["RoboDojoConfig", "load_config"]
