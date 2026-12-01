"""IPC 两端的单测：worker 的分发逻辑 + RemoteAdapter 的契约映射。

都在本地可跑（不需要 Isaac / dora / socket）——这正是"把进程边界放在 adapter 上"
带来的可测性。
"""

from __future__ import annotations

import numpy as np
import pytest

from adapters.isaac_worker import Worker
from adapters.remote_adapter import RemoteAdapter, RemoteError

STATE_DIM = 28
ACTION_DIM = 16


class FakeAdapter:
    """worker 侧的被调对象（形状与 RoboDojoAdapter 一致）。"""

    num_tasks = 2
    snapshot = type(
        "Snap", (), {"accepted_action_spaces": ("joint", "ee"), "action_type": "ee",
                     "state_dim": STATE_DIM}
    )()

    def __init__(self) -> None:
        self.reset_calls = 0
        self.step_calls = 0
        self.closed = 0

    def num_init_states(self, task_id: int) -> int:
        return 3 + task_id

    def reset_episode(self, task_id, init_state_id, run_index, episode_seed):
        self.reset_calls += 1
        return {"obs": (task_id, init_state_id)}

    def step(self, action, chunk_end=False):
        self.step_calls += 1

        class Outcome:
            obs = {"obs": "next"}
            done = self.step_calls >= 2
            success = False
            reward = 0.5
            metrics = {"score": 0.5}

        return Outcome()

    def to_state(self, obs):
        del obs
        return np.arange(STATE_DIM, dtype=np.float64)

    def to_images(self, obs):
        del obs
        return {"image/head": np.zeros((2, 3, 3), dtype=np.uint8)}

    def to_extras(self, obs):
        del obs
        return {"scene_objects": [{"name": "bottle"}]}

    def instruction_after_reset(self):
        return "pick the bottle"

    def episode_step_limit(self):
        return 1050

    def action_component_names(self, action_space=None):
        del action_space
        return [f"a{i}" for i in range(ACTION_DIM)]

    def state_joint_names(self):
        return [f"s{i}" for i in range(STATE_DIM)]

    def reproducibility(self):
        return {"env_cfg_type": "arx_x5"}

    def close(self):
        self.closed += 1


# ---------------------------------------------------------------- worker 侧
def test_worker_hello_shape():
    value = Worker(FakeAdapter(), lambda _m: None).hello()
    assert value["num_tasks"] == 2
    assert value["num_init_states"] == [3, 4]
    assert len(value["action_component_names"]) == ACTION_DIM
    assert value["state_dim"] == STATE_DIM
    assert value["accepted_action_spaces"] == ["joint", "ee"]
    assert value["reproducibility"] == {"env_cfg_type": "arx_x5"}


def test_worker_reset_returns_converted_payload():
    worker = Worker(FakeAdapter(), lambda _m: None)
    value = worker.reset_episode({"task_id": 1, "init_state_id": 2, "run_index": 0,
                                  "episode_seed": 7})
    assert value["state"].shape == (STATE_DIM,)
    assert value["images"]["image/head"].shape == (2, 3, 3)
    assert value["extras"]["scene_objects"][0]["name"] == "bottle"
    assert value["instruction"] == "pick the bottle"
    assert value["step_lim"] == 1050


def test_worker_step_returns_outcome_fields():
    worker = Worker(FakeAdapter(), lambda _m: None)
    value = worker.step({"action": np.zeros(ACTION_DIM), "chunk_end": True})
    assert value["done"] is False
    assert value["reward"] == 0.5
    assert value["metrics"] == {"score": 0.5}
    assert value["state"].shape == (STATE_DIM,)


def test_worker_unknown_op():
    response = Worker(FakeAdapter(), lambda _m: None).handle({"op": "nope"})
    assert response["ok"] is False and "未知 op" in response["error"]


def test_worker_close_op():
    adapter = FakeAdapter()
    response = Worker(adapter, lambda _m: None).handle({"op": "close"})
    assert response["ok"] is True and adapter.closed == 1


# ---------------------------------------------------------------- 父进程侧
class FakeTransport:
    """不启子进程、不走 socket，只回放预设响应。"""

    _conn = object()  # 让 RemoteAdapter 以为已连接

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.closed_transport = 0

    def call(self, op: str, timeout_s: float | None = None, **kwargs):
        del timeout_s
        self.calls.append((op, kwargs))
        if op == "hello":
            return {
                "num_tasks": 2,
                "num_init_states": [3, 4],
                "action_component_names": [f"a{i}" for i in range(ACTION_DIM)],
                "state_joint_names": [f"s{i}" for i in range(STATE_DIM)],
                "accepted_action_spaces": ["joint", "ee"],
                "action_type": "ee",
                "state_dim": STATE_DIM,
                "reproducibility": {"env_cfg_type": "arx_x5"},
                "tasks": ["t0", "t1"],
            }
        if op == "reset_episode":
            return {
                "state": np.zeros(STATE_DIM),
                "images": {"image/head": np.zeros((2, 2, 3), dtype=np.uint8)},
                "extras": {"scene_objects": [{"name": "bottle"}]},
                "instruction": "pick the bottle",
                "step_lim": 1050,
            }
        if op == "step":
            return {
                "state": np.ones(STATE_DIM),
                "images": {"image/head": np.ones((2, 2, 3), dtype=np.uint8)},
                "extras": {},
                "done": True,
                "success": True,
                "reward": 1.0,
                "metrics": {"score": 1.0},
            }
        if op == "close":
            return None
        raise AssertionError(f"未预期的 op {op}")

    def close(self) -> None:
        self.closed_transport += 1


def _adapter() -> tuple[RemoteAdapter, FakeTransport]:
    transport = FakeTransport()
    return RemoteAdapter(transport, log=lambda _m: None), transport


def test_remote_adapter_metadata():
    adapter, _ = _adapter()
    assert adapter.num_tasks == 2
    assert adapter.num_init_states(0) == 3
    assert adapter.num_init_states(1) == 4
    assert adapter.tasks == ["t0", "t1"]
    assert adapter.state_dim == STATE_DIM
    assert adapter.accepted_action_spaces == ("joint", "ee")
    assert len(adapter.action_component_names()) == ACTION_DIM
    assert adapter.reproducibility() == {"env_cfg_type": "arx_x5"}
    assert adapter.snapshot.action_type == "ee"


def test_remote_adapter_reset_and_observation_views():
    adapter, transport = _adapter()
    obs = adapter.reset_episode(0, 1, 0, 42)
    op, kwargs = transport.calls[-1]
    assert op == "reset_episode"
    assert kwargs == {"task_id": 0, "init_state_id": 1, "run_index": 0, "episode_seed": 42}
    assert adapter.to_state(obs).shape == (STATE_DIM,)
    assert adapter.to_images(obs)["image/head"].shape == (2, 2, 3)
    assert adapter.to_extras(obs)["scene_objects"][0]["name"] == "bottle"
    assert adapter.instruction_after_reset() == "pick the bottle"
    assert adapter.episode_step_limit() == 1050


def test_remote_adapter_step_returns_outcome():
    adapter, transport = _adapter()
    outcome = adapter.step(np.zeros(ACTION_DIM), chunk_end=True)
    op, kwargs = transport.calls[-1]
    assert op == "step"
    assert kwargs["chunk_end"] is True
    assert kwargs["action"].shape == (ACTION_DIM,)
    assert outcome.done is True and outcome.success is True and outcome.reward == 1.0
    assert outcome.metrics == {"score": 1.0}
    assert adapter.to_state(outcome.obs).shape == (STATE_DIM,)


def test_remote_adapter_close_releases_transport():
    adapter, transport = _adapter()
    adapter.close()
    assert ("close", {}) in transport.calls
    assert transport.closed_transport == 1


def test_remote_error_propagates():
    class Failing(FakeTransport):
        def call(self, op, timeout_s=None, **kwargs):
            if op == "step":
                raise RemoteError("子进程炸了")
            return super().call(op, timeout_s, **kwargs)

    adapter = RemoteAdapter(Failing(), log=lambda _m: None)
    with pytest.raises(RemoteError, match="子进程炸了"):
        adapter.step(np.zeros(ACTION_DIM))
