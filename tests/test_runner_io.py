"""runner 的数据面路径：reset 回执 → 首帧 → 动作 → 记录 → 推进。

需要 forge-msgs（消息载体），本地未安装时整文件跳过。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("forge_msgs")
pytest.importorskip("dora")

from forge_msgs import JointCommand, PolicyCommandStatus  # noqa: E402

from _core.adapter import StepOutcome  # noqa: E402
from _core.config import BaseBenchmarkConfig  # noqa: E402
from _core.runner import BenchmarkRunner  # noqa: E402
from tests.test_runner_pure import FakeAdapter, FakeNode  # noqa: E402


class ScriptedAdapter(FakeAdapter):
    """按脚本返回 step 结果；记录收到的动作。"""

    def __init__(self, *, success: bool = True, done_after: int = 2) -> None:
        super().__init__()
        self.success = success
        self.done_after = done_after
        self.actions: list[tuple[np.ndarray, bool]] = []

    def step(self, action, chunk_end=False):
        self.actions.append((np.asarray(action), chunk_end))
        done = len(self.actions) >= self.done_after
        return StepOutcome(
            obs={"obs": True},
            reward=1.0 if (done and self.success) else 0.0,
            done=done,
            success=bool(done and self.success),
            metrics={"score": 1.0 if (done and self.success) else 0.0},
        )


def make_runner(workdir: Path, adapter=None, **cfg_overrides):
    cfg = BaseBenchmarkConfig(
        benchmark="robodojo",
        suite="demo",
        task_ids=[0],
        init_state_ids=[0],
        num_runs=1,
        max_steps=50,
        result_dir=str(workdir),
        watchdog_s=0.0,
        give_up_after_s=0.0,
        max_republishes=0,
        reset_ack_timeout_s=5.0,
    )
    for key, value in cfg_overrides.items():
        setattr(cfg, key, value)
    node = FakeNode()
    adapter = adapter or ScriptedAdapter()
    return BenchmarkRunner(node, cfg, adapter, log=lambda _m: None), node, adapter


def _reset_done(request_id: str) -> bytes:
    return PolicyCommandStatus.from_outputs(
        policy_id="default",
        command="reset_scene",
        request_id=request_id,
        status="done",
        message="",
        outputs={},
    ).to_arrow()


def _action(values: list[float], *, chunk_end: bool = True) -> bytes:
    names = [f"a{i}" for i in range(len(values))]
    return JointCommand(
        name=names,
        mode="position",
        position=values,
        effort=[1.0] * len(values) if chunk_end else [],
    ).to_arrow()


def test_full_episode_flow(workdir: Path):
    runner, node, adapter = make_runner(workdir)
    runner.policy_command("start")
    assert runner.start_next_episode() is True
    request_id = runner._awaiting_reset
    assert request_id

    # reset 回执之前不该发首帧
    assert node.outputs("proprio_state") == []

    runner.on_policy_status(_reset_done(request_id))
    assert node.outputs("proprio_state"), "reset 回执后必须发首帧"
    assert node.outputs("image/head")
    metas = node.outputs("obs_meta")
    assert json.loads(metas[-1].to_pylist()[0])["seq"] == 0

    # 第一帧动作 → 未结束 → 再发一帧
    runner.on_action(_action([0.0] * 16))
    assert len(adapter.actions) == 1
    assert adapter.actions[0][1] is True, "effort 哨兵必须被解成 chunk_end"
    assert json.loads(node.outputs("obs_meta")[-1].to_pylist()[0])["seq"] == 1

    # 第二帧动作 → 结束 → 记录 + 收批
    runner.on_action(_action([0.0] * 16))
    assert runner.result.episodes
    episode = runner.result.episodes[0]
    assert episode.success is True
    assert episode.num_steps == 2
    assert runner.finished is True
    assert runner.result.status == "succeeded"
    assert Path(runner.result_path).is_file()


def test_action_component_name_mismatch_fails_episode(workdir: Path):
    runner, _, adapter = make_runner(workdir)
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))

    bad = JointCommand(name=["wrong"] * 16, mode="position", position=[0.0] * 16)
    runner.on_action(bad.to_arrow())
    assert adapter.actions == []
    assert runner.result.episodes[-1].error_code == "invalid_action"


def test_policy_error_status_closes_batch(workdir: Path):
    runner, _, _ = make_runner(workdir)
    runner.start_next_episode()
    status = PolicyCommandStatus.from_outputs(
        policy_id="default",
        command="policy_error",
        request_id="",
        status="error",
        message="NO_INSTRUCTION: 未下发指令",
        outputs={"error_code": "NO_INSTRUCTION"},
    )
    runner.on_policy_status(status.to_arrow())
    assert runner.finished is True
    assert runner.result.status == "failed"
    assert "NO_INSTRUCTION" in (runner.failure_summary or "")


def test_extra_action_is_dropped_and_counted(workdir: Path):
    runner, _, adapter = make_runner(workdir)
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))
    runner.on_action(_action([0.0] * 16))
    before = len(adapter.actions)
    # 未发新观测时再来一个动作 → 丢弃
    runner.on_action(_action([0.0] * 16))
    assert len(adapter.actions) == before
    assert runner._dropped_actions == 1
