"""无 Isaac 的假环境：两节点协议冒烟用（对应 benchmark-libero README 的 stub 冒烟）。

它实现 ``BenchmarkAdapter`` 协议、产生**真实形状**的观测（28 维 proprio + 8x8 rgb +
两个 scene_objects），并按固定步数结束一集。目的是在没有 GPU / Isaac 的机器上验证：

- 握手（describe 拉取 + 静态/活两级校验）
- reset 回执 → 首帧门控
- 1:1 锁步与 chunk 末哨兵
- 结果落盘（BenchmarkExecutionResultV1）

⚠️ 它**不是**评测：分数恒为 1.0（跑满 STUB_STEPS 即成功）。
"""

from __future__ import annotations

import numpy as np

from _core.adapter import StepOutcome, default_aggregate
from adapters.robodojo_adapter import StaticSnapshot, static_action_names, static_state_names

STUB_INSTRUCTION = "put the bottle into the dustbin"
STUB_OBJECTS = [
    {"name": "bottle", "type": "rigid", "position": [0.35, -0.15, 0.80], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
    {"name": "dustbin", "type": "geometry", "position": [0.30, 0.25, 0.80], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
]


class StubAdapter:
    def __init__(self, cfg, *, steps: int = 20, log=print) -> None:
        self.cfg = cfg
        self.steps = max(int(steps), 1)
        self._log = log
        self._n = 0
        self._action_names = static_action_names("arx_x5", cfg.action_type)
        self._state_names = static_state_names("arx_x5")

    # ---- 元信息 ----
    @property
    def num_tasks(self) -> int:
        return 1

    def num_init_states(self, task_id: int) -> int:
        del task_id
        return 1

    def task_language(self, task_id: int) -> str:
        del task_id
        return ""

    def instruction_after_reset(self) -> str:
        return STUB_INSTRUCTION

    def episode_step_limit(self) -> int:
        return self.steps

    @property
    def snapshot(self) -> StaticSnapshot:
        return StaticSnapshot("arx_x5", self.cfg.action_type)

    # ---- 握手用的环境视图（与 RoboDojoAdapter 同形）----
    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        return self.snapshot.accepted_action_spaces

    @property
    def state_dim(self) -> int:
        return self.snapshot.state_dim

    # ---- 回合 ----
    def reset_episode(self, task_id, init_state_id, run_index, episode_seed):
        del task_id, run_index, episode_seed
        self._n = 0
        self._log(f"stub: reset_episode(init_state={init_state_id})")
        return {"stub": True}

    def step(self, action: np.ndarray, chunk_end: bool = False) -> StepOutcome:
        del chunk_end
        self._n += 1
        done = self._n >= self.steps
        return StepOutcome(
            obs={"stub": True},
            reward=1.0 if done else 0.0,
            done=done,
            success=bool(done),
            metrics={"score": 1.0 if done else 0.0, "stub_steps": self._n},
        )

    def close(self) -> None:
        self._log("stub: closed")

    # ---- 观测 ----
    def to_state(self, obs) -> np.ndarray:
        """28 维 proprio：末端位置 + **单位四元数**（全零四元数会让下游
        `Found zero norm quaternions` —— 上机踩过）。"""
        del obs
        vec = np.zeros(len(self._state_names), dtype=np.float64)
        idx = {name: i for i, name in enumerate(self._state_names)}
        # left_ee_pose.0..2 = 位置；.3..6 = 四元数 xyzw（index 6 是 w）
        for i, value in enumerate((0.35, -0.15, 0.80)):
            vec[idx[f"left_ee_pose.{i}"]] = value
        vec[idx["left_ee_pose.6"]] = 1.0
        vec[idx["right_ee_pose.6"]] = 1.0
        return vec

    def to_images(self, obs) -> dict[str, np.ndarray]:
        del obs
        return {"image/head": np.zeros((8, 8, 3), dtype=np.uint8)}

    def to_extras(self, obs) -> dict:
        del obs
        return {"scene_objects": [dict(item) for item in STUB_OBJECTS]}

    def state_joint_names(self) -> list[str]:
        return list(self._state_names)

    def action_component_names(self, action_space=None) -> list[str]:
        del action_space
        return list(self._action_names)

    def reproducibility(self) -> dict:
        return {"stub": True, "env_cfg_type": "arx_x5", "action_type": self.cfg.action_type}

    def aggregate(self, successes, total_episodes, episode_metrics):
        return default_aggregate(successes, total_episodes, episode_metrics)


__all__ = ["STUB_INSTRUCTION", "STUB_OBJECTS", "StubAdapter"]
