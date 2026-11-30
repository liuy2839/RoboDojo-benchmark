"""RoboDojo benchmark adapter —— **唯一认识 RoboDojo 的文件**。

换 benchmark 只改这一个文件（外加 ``config.py`` 的字段），``_core`` 不动。

两层信息源：

1. **静态快照**（``static_snapshot``）：不建 Isaac 就能答"动作空间有哪几种、
   分量名是什么、观测几维"。握手的第一级校验（启动期快检）用它——策略配错时
   秒级拒绝，不浪费几分钟的 Isaac 冷启动。
2. **活推导**（``RoboDojoEpisodeEnv``）：env 建好后用 ``action_component_names()``
   的真实值再校一次。机器人换代时评测端**零代码改动**（静态表过期不影响最终
   正确性，活推导是最后防线）。

⚠️ 静态表只覆盖 arx_x5。接别的机器人时先在 ``KNOWN_ROBOTS`` 里登记维度，
或者把 ``static_snapshot`` 换成"从 XPolicyLab 读但不建 env"的实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from _core.adapter import StepOutcome

# 机器人维度表（与 XPolicyLab 的 get_robot_action_dim_info 对齐）。
# 只用于**启动期快检**；最终正确性由活推导保证。
KNOWN_ROBOTS: dict[str, dict[str, tuple[int, ...]]] = {
    "arx_x5": {"arm_dim": (6, 6), "ee_dim": (1, 1)},
}

ACTION_SPACES = ("joint", "ee")


def _prefixes(n_arms: int) -> tuple[str, ...]:
    if n_arms == 1:
        return ("",)
    if n_arms == 2:
        return ("left_", "right_")
    raise NotImplementedError(f"不支持 {n_arms} 条手臂")


def static_action_names(env_cfg_type: str, action_type: str) -> tuple[str, ...]:
    """动作分量名（与 ``robodojo_env.build_state_spec`` 的规则同源）。"""
    info = KNOWN_ROBOTS.get(env_cfg_type)
    if info is None:
        raise KeyError(
            f"静态快照里没有机器人 {env_cfg_type!r}；已知={sorted(KNOWN_ROBOTS)}。"
            "接新机器人请先在 adapters/robodojo_adapter.py 的 KNOWN_ROBOTS 登记维度。"
        )
    if action_type not in ACTION_SPACES:
        raise ValueError(f"action_type 必须是 {ACTION_SPACES} 之一，收到 {action_type!r}")
    arm_dims, ee_dims = info["arm_dim"], info["ee_dim"]
    if len(arm_dims) != len(ee_dims):
        raise ValueError(f"arm_dim 与 ee_dim 数量不一致：{arm_dims} vs {ee_dims}")

    spec: list[tuple[str, int]] = []
    for prefix, arm_dim, ee_dim in zip(_prefixes(len(arm_dims)), arm_dims, ee_dims, strict=True):
        if action_type == "joint":
            spec.append((f"{prefix}arm_joint_state", int(arm_dim)))
        else:
            spec.append((f"{prefix}ee_pose", 7))
        spec.append((f"{prefix}ee_joint_state", int(ee_dim)))
    return tuple(f"{key}.{i}" for key, dim in spec for i in range(dim))


def static_state_names(env_cfg_type: str) -> tuple[str, ...]:
    """观测分量名（与 ``build_obs_spec`` 的规则同源：按键名字典序）。"""
    info = KNOWN_ROBOTS.get(env_cfg_type)
    if info is None:
        raise KeyError(f"静态快照里没有机器人 {env_cfg_type!r}")
    arm_dims, ee_dims = info["arm_dim"], info["ee_dim"]
    spec: list[tuple[str, int]] = []
    for prefix, arm_dim, ee_dim in zip(_prefixes(len(arm_dims)), arm_dims, ee_dims, strict=True):
        spec.append((f"{prefix}arm_joint_state", int(arm_dim)))
        spec.append((f"{prefix}ee_joint_state", int(ee_dim)))
        spec.append((f"{prefix}ee_pose", 7))
    spec.sort(key=lambda item: item[0])
    return tuple(f"{key}.{i}" for key, dim in spec for i in range(dim))


@dataclass(frozen=True)
class StaticSnapshot:
    """握手第一级校验的数据源（不建 Isaac）。"""

    env_cfg_type: str
    action_type: str

    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        return ACTION_SPACES

    @property
    def state_dim(self) -> int:
        return len(static_state_names(self.env_cfg_type))

    def action_component_names(self, action_space: str | None = None) -> tuple[str, ...]:
        return static_action_names(self.env_cfg_type, action_space or self.action_type)

    def state_joint_names(self) -> tuple[str, ...]:
        """观测分量名（静态表版本；活推导见 RoboDojoAdapter.state_joint_names）。"""
        return static_state_names(self.env_cfg_type)


class RoboDojoAdapter:
    """把 ``RoboDojoEpisodeEnv``（官方口径封装，逐字搬自旧仓）适配成 BenchmarkAdapter。"""

    def __init__(
        self,
        cfg: Any,
        app: Any = None,
        log: Callable[[str], None] = print,
        *,
        env_factory: Callable[[Any, Any, Callable[[str], None]], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self._app = app
        self._log = log
        self._env: Any = None
        self._env_factory = env_factory
        self._snapshot = StaticSnapshot(
            env_cfg_type=str(getattr(cfg, "env_cfg_type", "arx_x5")),
            action_type=str(getattr(cfg, "action_type", "joint")),
        )
        # 启动期就把静态表算出来：机器人名写错在这里炸，而不是握手时才发现。
        self._snapshot.action_component_names()

    # ---------------------------------------------------------- 环境
    @property
    def env(self) -> Any:
        if self._env is None:
            if self._env_factory is not None:
                self._env = self._env_factory(self.cfg, self._app, self._log)
            else:
                from adapters.robodojo_env import RoboDojoEpisodeEnv

                self._env = RoboDojoEpisodeEnv(self.cfg, self._app, log=self._log)
            self._log("RoboDojo env 已创建")
        return self._env

    @property
    def snapshot(self) -> StaticSnapshot:
        return self._snapshot

    # ---------------------------------------------------------- 元信息
    @property
    def tasks(self) -> list[str]:
        """任务清单。空 ``cfg.tasks`` = 单任务模式（``suite`` 就是任务名）。

        **刻意不在这里建 env**：``num_tasks`` 在批次校验阶段就会被调用，
        那时建 Isaac 既慢又可能在没有 GPU 的机器上炸。
        """
        configured = list(getattr(self.cfg, "tasks", None) or [])
        if configured:
            return configured
        return [str(self.cfg.suite)]

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)

    def task_name(self, task_id: int) -> str:
        return self.tasks[task_id]

    def num_init_states(self, task_id: int) -> int:
        """布局数。配置值是**预估值**；真实清单以 ``Eval_Layout`` 目录为准。

        真值要建 env 才拿得到（``len(env.seed_manager.seed_list)``），而批次校验
        发生在建 env 之前，所以这里用配置的 ``init_states_per_task`` 展开批次；
        ``reset_episode`` 时会按真实清单解析（越界会明确报错）。
        """
        del task_id
        return int(getattr(self.cfg, "init_states_per_task", 50) or 50)

    def task_language(self, task_id: int) -> str:
        """RoboDojo 的指令由环境在 reset 时生成，这里不做预判。"""
        del task_id
        return ""

    # ---------------------------------------------------------- 回合
    def reset_episode(
        self, task_id: int, init_state_id: int, run_index: int, episode_seed: int
    ) -> dict[str, Any]:
        """重置到指定布局，返回首帧观测。

        ``init_state_id`` 就是 RoboDojo 的布局 ID（``Assets/Eval_Layout/.../<seed>/``）。
        ``episode_seed`` 只进结果文件做稳定标识，不参与环境随机化——随机化种子是
        ``cfg.seed``（官方 eval_cfg 的 seed），布局 ID 是另一个旋钮。
        """
        del run_index, episode_seed
        return self.env.reset_episode(self.task_name(task_id), int(init_state_id))

    def step(self, action: np.ndarray, chunk_end: bool = False) -> StepOutcome:
        outcome = self.env.step(np.asarray(action, dtype=np.float64), chunk_end=chunk_end)
        return StepOutcome(
            obs=outcome.obs,
            reward=float(outcome.score or 0.0),
            done=bool(outcome.done),
            success=bool(outcome.success),
            metrics=dict(outcome.metrics or {}),
        )

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    # ---------------------------------------------------------- 观测
    def to_state(self, obs: dict[str, Any]) -> np.ndarray | None:
        return self.env.to_state(obs)

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return self.env.to_images(obs)

    def to_extras(self, obs: dict[str, Any]) -> dict[str, Any]:
        """额外观测通道（按配置开关，默认全关——端口连了但策略不读也不浪费带宽）。"""
        extras: dict[str, Any] = {}
        if getattr(self.cfg, "publish_scene_objects", False):
            scene = self.env.to_scene_objects(obs)
            if scene is not None:
                extras["scene_objects"] = scene
        if getattr(self.cfg, "publish_camera_info", False):
            info = self.env.to_camera_info(obs)
            if info is not None:
                extras["camera_info"] = info
        if getattr(self.cfg, "publish_depth", False):
            for channel, frame in (self.env.to_depths(obs) or {}).items():
                extras[channel] = np.ascontiguousarray(frame)
        return extras

    def instruction_after_reset(self) -> str | None:
        try:
            return self.env.env_instruction
        except Exception:  # noqa: BLE001 - env 没建好时没有指令
            return None

    def episode_step_limit(self) -> int:
        """环境自己的 horizon（RoboDojo 每任务不同，如 build_tower=1050）。

        **不要走 self.env**：这个钩子在 reset 之后调用，用已建的实例即可，
        避免在没 reset 的路径上意外建 env。
        """
        if self._env is None:
            return 0
        return int(getattr(self._env, "episode_step_lim", 0) or 0)

    # ---------------------------------------------------------- 握手用的环境视图
    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        """握手校验要读：环境接受哪些动作空间。"""
        return self._snapshot.accepted_action_spaces

    @property
    def state_dim(self) -> int:
        """proprio 维度：env 未建用静态表，建好后用活推导。"""
        if self._env is None:
            return self._snapshot.state_dim
        return len(self.state_joint_names())

    # ---------------------------------------------------------- 元信息 / 手感
    def state_joint_names(self) -> list[str]:
        return list(self.env.state_joint_names())

    def action_component_names(self, action_space: str | None = None) -> list[str]:
        if self._env is None:
            # env 未建时用静态表（与活推导同源，规则写在同一处常量里）
            return list(self._snapshot.action_component_names(action_space))
        if action_space is not None and action_space != self._snapshot.action_type:
            return list(static_action_names(self._snapshot.env_cfg_type, action_space))
        return list(self.env.action_component_names())

    def reproducibility(self) -> dict[str, Any]:
        base = {
            "env_cfg_type": self._snapshot.env_cfg_type,
            "action_type": self._snapshot.action_type,
            "publish_scene_objects": bool(getattr(self.cfg, "publish_scene_objects", False)),
            "publish_camera_info": bool(getattr(self.cfg, "publish_camera_info", False)),
            "publish_depth": bool(getattr(self.cfg, "publish_depth", False)),
        }
        try:
            base.update(self.env.reproducibility())
        except Exception:  # noqa: BLE001
            pass
        return base

    def aggregate(
        self, successes: int, total_episodes: int, episode_metrics: list[dict[str, Any]]
    ) -> tuple[dict, dict]:
        """主指标 = 成功率；附带平均过程分（RoboDojo 有资格谈 partial credit）。"""
        from _core.adapter import default_aggregate

        primary, _ = default_aggregate(successes, total_episodes, episode_metrics)
        scores = [float(m.get("score", 0.0)) for m in episode_metrics if "score" in m]
        metrics: dict[str, Any] = {}
        if scores:
            metrics["mean_score"] = sum(scores) / len(scores)
        return primary, metrics


__all__ = [
    "ACTION_SPACES",
    "KNOWN_ROBOTS",
    "RoboDojoAdapter",
    "StaticSnapshot",
    "static_action_names",
    "static_state_names",
]
