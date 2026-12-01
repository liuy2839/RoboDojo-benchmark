"""serve 层测试夹具：假 node + StubAdapter。

**不依赖 dora / Isaac / GPU**：``ServeToolLoop`` 的事件是外面喂进来的，所以
除了 ``forge_tool``（py3.12）之外什么都不需要。没有 forge_tool 的环境会自动跳过
（见 ``test_serve_loop.py`` 顶部的 importorskip）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP_ROOT = ROOT / "tests" / ".tmp"


class FakeNode:
    """只记录 ``send_output``，不发任何东西。"""

    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []

    def send_output(self, output_id: str, value: Any) -> None:
        self.sent.append((output_id, value))


@pytest.fixture()
def node() -> FakeNode:
    return FakeNode()


@pytest.fixture()
def workdir() -> Path:
    import shutil
    import uuid

    path = _TMP_ROOT / f"serve-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture()
def cfg(workdir: Path):
    from config import RoboDojoConfig

    return RoboDojoConfig(
        benchmark="robodojo",
        suite="stub_task",
        task_ids=[0],
        init_states_per_task=1,
        num_runs=1,
        max_steps=20,
        seed=0,
        policy_id="default",
        action_type="ee",
        serve=True,
        handshake_mode="optional",       # 无 describe 对端
        chunk_size=0,
        # 0 = 不等重置回执：单测里没有策略节点，等 5s 会一直卡在 reset 阶段
        reset_ack_timeout_s=0.0,
        max_total_episodes=8,
        max_max_steps=200,
        result_dir=str(workdir / "results"),
        record_dir=str(workdir / "record"),
    )


@pytest.fixture()
def adapter(cfg):
    from tools.stub_env import StubAdapter

    return StubAdapter(cfg, steps=2, log=lambda _m: None)


@pytest.fixture()
def loop(node, cfg, adapter):
    from bench_tool.node import ServeToolLoop

    return ServeToolLoop(node, cfg, adapter, log=lambda _m: None)
