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
from config import RoboDojoConfig  # noqa: E402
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
    cfg = RoboDojoConfig(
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

    # name 必须唯一（forge_msgs schema 约束），所以用 16 个不同的假名
    bad = JointCommand(
        name=[f"wrong{i}" for i in range(16)],
        mode="position",
        position=[0.0] * 16,
    )
    runner.on_action(bad.to_arrow())
    assert adapter.actions == []
    assert runner.result.episodes[-1].error_code == "invalid_action"
    # 批次执行状态与成绩是两件事：动作级错误只让本集失败，批次按计划收尾。
    # （与 benchmark-libero 一致：score=0 的批次 status 仍可能是 succeeded）
    assert runner.result.status == "succeeded"
    assert runner.result.to_dict()["success_rate"] == 0.0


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
    """回合已收尾（awaiting_action=False）时迟到的动作 → 丢弃并计数。"""
    runner, _, adapter = make_runner(workdir)
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))

    # 本集 2 步就结束（done_after=2）→ 批次收尾，不再等动作
    runner.on_action(_action([0.0] * 16))
    runner.on_action(_action([0.0] * 16))
    assert len(adapter.actions) == 2
    assert runner.awaiting_action is False

    # 收尾后再来一个动作：机械丢弃并计数，不报错
    runner.on_action(_action([0.0] * 16))
    assert len(adapter.actions) == 2
    assert runner._dropped_actions == 1


def test_step_budget_truncates_episode_as_timed_out(workdir: Path):
    """``max_steps`` 是**上限**：触达即截断，本集记 timed_out 并算失败。

    RoboDojo 的物理 horizon 是 env 的 step_lim（每任务不同），配置的 max_steps
    只能往下压，不能往上顶。这里用 10 步完不成的策略 + max_steps=3 验证截断。
    """
    adapter = ScriptedAdapter(success=True, done_after=10)
    runner, node, _ = make_runner(workdir, adapter=adapter, max_steps=3)
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))
    assert runner._step_budget == 3  # 策略没实现 episode_step_limit → 用配置值

    for _ in range(3):
        runner.on_action(_action([0.0] * 16))

    assert runner.finished is True
    episode = runner.result.episodes[0]
    assert episode.termination == "timed_out"
    assert episode.success is False
    assert episode.num_steps == 3
    assert episode.metrics["effective_max_steps"] == 3
    payload = runner.result.to_dict()
    assert payload["timed_out_episodes"] == 1
    assert payload["success_rate"] == 0.0


def test_step_budget_prefers_smaller_env_limit(workdir: Path):
    """环境 horizon 更小时，预算取 env.step_lim。"""

    class LimitedAdapter(ScriptedAdapter):
        def episode_step_limit(self) -> int:
            return 2

    adapter = LimitedAdapter(success=True, done_after=10)
    runner, _, _ = make_runner(workdir, adapter=adapter, max_steps=50)
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))
    assert runner._step_budget == 2

    for _ in range(2):
        runner.on_action(_action([0.0] * 16))
    assert runner.result.episodes[0].termination == "timed_out"
    assert runner.result.episodes[0].metrics["env_step_lim"] == 2


# ---------------------------------------------------------------- chunk 末口径
def _run_steps(runner, adapter, n: int, *, sentinel: bool = False):
    runner.start_next_episode()
    runner.on_policy_status(_reset_done(runner._awaiting_reset))
    for _ in range(n):
        runner.on_action(_action([0.0] * 16, chunk_end=sentinel))
    return [flag for _, flag in adapter.actions]


def test_chunk_size_counts_when_policy_sends_no_sentinel(workdir: Path):
    """第三方策略不发哨兵时，按 ``chunk_size`` 数（G05 那种 8 步/次的场景）。"""
    adapter = ScriptedAdapter(success=True, done_after=99)
    runner, _, _ = make_runner(workdir, adapter=adapter, max_steps=99, chunk_size=2)
    flags = _run_steps(runner, adapter, 4)
    assert flags == [False, True, False, True]
    assert runner._chunk_end_from_config == 2
    assert runner._chunk_end_from_policy == 0
    runner.finish("succeeded")
    protocol = runner.result.protocol
    assert protocol["chunk_end_from_config"] == 2
    assert protocol["chunk_size"] == 2


def test_chunk_size_one_means_every_action(workdir: Path):
    """``chunk_size: 1`` = 每帧制策略（等价 N=1 chunk），每个动作都补查。"""
    adapter = ScriptedAdapter(success=True, done_after=99)
    runner, _, _ = make_runner(workdir, adapter=adapter, max_steps=99, chunk_size=1)
    flags = _run_steps(runner, adapter, 3)
    assert flags == [True, True, True]
    assert runner._chunk_end_from_config == 3


def test_policy_sentinel_wins_over_chunk_size(workdir: Path):
    """策略发的哨兵优先于配置计数，两者分别计数。"""
    adapter = ScriptedAdapter(success=True, done_after=99)
    runner, _, _ = make_runner(workdir, adapter=adapter, max_steps=99, chunk_size=3)
    flags = _run_steps(runner, adapter, 3, sentinel=True)
    assert flags == [True, True, True]
    assert runner._chunk_end_from_policy == 3
    assert runner._chunk_end_from_config == 0


def test_chunk_size_zero_means_no_estimate(workdir: Path):
    """``chunk_size: 0``（默认）= 只认策略哨兵；不发就一次都不补。"""
    adapter = ScriptedAdapter(success=True, done_after=99)
    runner, _, _ = make_runner(workdir, adapter=adapter, max_steps=99, chunk_size=0)
    flags = _run_steps(runner, adapter, 4)
    assert flags == [False, False, False, False]
    assert runner._chunk_end_calls == 0
