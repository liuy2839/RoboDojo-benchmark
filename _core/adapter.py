"""Benchmark adapter 契约。

调度核心只认这个协议，**不 import 任何仿真器**——所以换 Isaac / MuJoCo / SAPIEN
对核心是透明的。接一个新 benchmark = 实现这个协议 + 写配置，``_core`` 不动。

与本仓参照实现（benchmark-libero）的两处差异，都是 RoboDojo 逼出来的：

1. ``step(action, chunk_end)`` 多一个 ``chunk_end`` 参数：RoboDojo 的
   ``is_episode_end()`` 有副作用，官方每个 chunk 在"末动作之后、下一帧观测之前"
   多查一次，成绩口径依赖它。哨兵由 runner 从 ``JointCommand.effort`` 解出来。
2. 多两个可选钩子 ``to_extras()`` / ``instruction_after_reset()``：
   RoboDojo 的 ``scene_objects`` / ``camera_info`` 是额外观测通道，而任务指令是
   **环境在 reset 时按场景生成的**（不是 benchmark 侧预先知道的）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class StepOutcome:
    """单步结果。

    ``success`` 是主判定；benchmark 特有的成绩放 ``metrics``（核心原样带进结果）。
    """

    obs: dict[str, Any]
    reward: float
    done: bool
    success: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    # 长程/链式任务用：本步之后指令换了（RoboDojo 不用，保留给以后的 benchmark）
    next_instruction: str | None = None


@runtime_checkable
class BenchmarkAdapter(Protocol):
    """每个 benchmark 必须实现的方法。"""

    # ---- 批次展开需要的元信息 ----
    @property
    def num_tasks(self) -> int: ...

    def num_init_states(self, task_id: int) -> int: ...

    def task_language(self, task_id: int) -> str: ...

    # ---- episode 生命周期 ----
    def reset_episode(
        self, task_id: int, init_state_id: int, run_index: int, episode_seed: int
    ) -> dict[str, Any]:
        """重置到指定初始状态，返回首帧观测。"""
        ...

    def step(self, action: np.ndarray, chunk_end: bool = False) -> StepOutcome: ...

    def close(self) -> None: ...

    # ---- 观测转换 ----
    def to_state(self, obs: dict[str, Any]) -> np.ndarray | None:
        """proprio 向量；返回 None 表示该 benchmark 不产生 proprio。"""
        ...

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        """{dora 通道名: HWC uint8}。"""
        ...

    # ---- 握手用的"环境视图"（validate 需要这三项）----
    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        """环境接受哪些动作空间（如 ``("joint", "ee")``）。"""
        ...

    @property
    def state_dim(self) -> int:
        """proprio 维度（arx_x5 = 28）。"""
        ...

    def action_component_names(self, action_space: str | None = None) -> list[str]:
        """动作分量名。env 建好后必须是**活推导**（机器人换代零代码改动）。"""
        ...

    # ---- 可选钩子（有默认实现）----
    def to_extras(self, obs: dict[str, Any]) -> dict[str, Any]:
        """额外观测通道（``scene_objects`` / ``camera_info`` / ``depth/*``）。

        返回 ``{通道名: 载荷}``；载荷是 JSON 可序列化对象或 ndarray，
        由 runner 决定怎么编成 Arrow。
        """
        return {}

    def instruction_after_reset(self) -> str | None:
        """reset 之后才能确定的指令（RoboDojo 是环境生成的）。None = 用配置/任务语言。"""
        return None

    def state_joint_names(self) -> list[str]:
        """proprio 的分量名，必须与策略配置的 ``state_joints`` 逐字一致。"""
        ...

    def reproducibility(self) -> dict[str, Any]:
        """影响分数的口径（进结果 JSON 的 ``reproducibility``）。"""
        return {}

    def aggregate(
        self, successes: int, total_episodes: int, episode_metrics: list[dict[str, Any]]
    ) -> tuple[dict, dict]:
        """逐 episode metrics → (primary_metric, metrics)。

        入参带 ``successes`` / ``total_episodes`` 是刻意的：adapter 自己不知道
        成功数，藏成隐藏状态就会写出"成功率恒为 0"的静默 bug。
        """
        ...


def default_aggregate(
    successes: int, total_episodes: int, episode_metrics: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """默认聚合：成功率。分母用**计划总数**，中途取消时不虚高。"""
    denom = total_episodes or 1
    return ({"name": "success_rate", "value": successes / denom, "max": 1.0}, {})


__all__ = ["BenchmarkAdapter", "StepOutcome", "default_aggregate"]
