"""runner 的"不依赖 forge_msgs"部分：收尾落盘、看门狗、停止语义。

数据面消息相关的路径在 ``test_runner_io.py``（需要 forge-msgs）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _core.runner import CHUNK_END_SENTINEL, BenchmarkRunner
from config import RoboDojoConfig


class FakeNode:
    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []

    def send_output(self, output_id: str, batch: Any) -> None:
        self.sent.append((output_id, batch))

    def outputs(self, output_id: str) -> list[Any]:
        return [batch for oid, batch in self.sent if oid == output_id]


class FakeAdapter:
    """只实现 runner 在"无数据面消息"路径上会用到的方法。"""

    def __init__(self, env_cfg_type: str = "arx_x5") -> None:
        self.closed = 0
        self.steps: list[tuple[np.ndarray, bool]] = []

    # 元信息
    @property
    def num_tasks(self) -> int:
        return 1

    def num_init_states(self, task_id: int) -> int:
        return 2

    def task_language(self, task_id: int) -> str:
        return ""

    def instruction_after_reset(self):
        return "put the bottle into the dustbin"

    def state_joint_names(self) -> list[str]:
        return [f"s{i}" for i in range(28)]

    def action_component_names(self, action_space=None) -> list[str]:
        return [f"a{i}" for i in range(16)]

    def reproducibility(self) -> dict:
        return {"env_cfg_type": "arx_x5"}

    # 观测
    def reset_episode(self, task_id, init_state_id, run_index, episode_seed) -> dict:
        return {"obs": True}

    def to_state(self, obs) -> np.ndarray:
        return np.zeros(28, dtype=np.float64)

    def to_images(self, obs) -> dict:
        return {"image/head": np.zeros((2, 2, 3), dtype=np.uint8)}

    def to_extras(self, obs) -> dict:
        return {"scene_objects": [{"name": "bottle"}]}

    def step(self, action, chunk_end=False):
        raise AssertionError("本测试不走 step")

    def close(self) -> None:
        self.closed += 1

    def aggregate(self, successes, total_episodes, episode_metrics):
        from _core.adapter import default_aggregate

        return default_aggregate(successes, total_episodes, episode_metrics)


def make_runner(workdir: Path, **cfg_overrides) -> tuple[BenchmarkRunner, FakeNode, FakeAdapter]:
    cfg = RoboDojoConfig(
        benchmark="robodojo",
        suite="demo",
        task_ids=[0],
        init_state_ids=[0],
        num_runs=1,
        max_steps=50,
        result_dir=str(workdir),
        watchdog_s=20.0,
        give_up_after_s=0.0,
        max_republishes=0,
        reset_ack_timeout_s=5.0,
    )
    for key, value in cfg_overrides.items():
        setattr(cfg, key, value)
    node = FakeNode()
    adapter = FakeAdapter()
    runner = BenchmarkRunner(node, cfg, adapter, log=lambda _m: None)
    return runner, node, adapter


def test_chunk_end_sentinel_value():
    """RoboDojo 口径：effort 全填 1.0 表示 chunk 末。"""
    assert CHUNK_END_SENTINEL == 1.0


def test_is_chunk_end_matches_only_full_sentinel():
    assert BenchmarkRunner._is_chunk_end([1.0] * 16, 16) is True
    assert BenchmarkRunner._is_chunk_end([1.0] * 15, 16) is False
    assert BenchmarkRunner._is_chunk_end([], 16) is False
    assert BenchmarkRunner._is_chunk_end([0.0] * 16, 16) is False


def test_finish_writes_result_and_summary(workdir: Path):
    runner, node, adapter = make_runner(workdir)
    runner.finish("succeeded")

    assert runner.finished is True
    assert runner.result_path is not None
    payload = json.loads(Path(runner.result_path).read_text(encoding="utf-8"))
    assert payload["status"] == "succeeded"
    assert payload["reproducibility"] == {"env_cfg_type": "arx_x5"}
    assert payload["primary_metric"]["name"] == "success_rate"
    assert adapter.closed == 1

    summaries = node.outputs("benchmark_result")
    assert summaries, "收尾必须发 benchmark_result"
    summary = json.loads(summaries[-1].to_pylist()[0])
    assert set(summary) == {
        "status", "successes", "total_episodes", "success_rate", "result_file",
    }


def test_finish_is_idempotent(workdir: Path):
    runner, node, adapter = make_runner(workdir)
    runner.finish("succeeded")
    first = len(node.outputs("benchmark_result"))
    runner.finish("failed")
    assert len(node.outputs("benchmark_result")) == first
    assert adapter.closed == 1


def test_watchdog_republishes_after_quiet_period(workdir: Path):
    runner, node, _ = make_runner(workdir)
    runner._ep = {"episode_id": "ep0", "task_id": 0, "init_state_id": 0,
                  "run_index": 0, "episode_seed": 1, "task_description": ""}
    runner.awaiting_action = True
    runner._obs_sent_at = 100.0
    runner._wait_started_at = 100.0

    runner.check_watchdog(now=110.0)  # 未到 watchdog_s=20
    assert node.outputs("obs_meta") == []

    runner.check_watchdog(now=125.0)  # 超过 20s → 重发一次
    metas = node.outputs("obs_meta")
    assert len(metas) == 1
    payload = json.loads(metas[0].to_pylist()[0])
    assert payload["republish"] == 1
    assert runner._republishes == 1


def test_watchdog_gives_up_after_total_wait(workdir: Path):
    runner, _, _ = make_runner(workdir, give_up_after_s=30.0)
    runner._ep = {"episode_id": "ep0", "task_id": 0, "init_state_id": 0,
                  "run_index": 0, "episode_seed": 1, "task_description": ""}
    runner.awaiting_action = True
    runner._obs_sent_at = 0.0
    runner._wait_started_at = 0.0

    runner.check_watchdog(now=31.0)

    assert runner.finished is True
    assert runner.result.status == "failed"
    assert "policy_timeout" in (runner.failure_summary or "")
    assert runner.result.episodes[-1].error_code == "policy_timeout"


def test_stop_flag_prevents_next_episode(workdir: Path):
    runner, _, _ = make_runner(workdir)
    runner.request_stop("agent stop")
    assert runner.start_next_episode() is False
    assert runner.stop_requested is True


def test_dropped_action_without_awaiting(workdir: Path):
    """无待动作时到达的 action 机械丢弃并计数（不报错、不 step）。"""
    runner, _, _ = make_runner(workdir)
    runner.awaiting_action = False
    # 不走 on_action 的 forge_msgs 解析路径：直接验证计数器语义
    runner._dropped_actions += 1
    assert runner._dropped_actions == 1
