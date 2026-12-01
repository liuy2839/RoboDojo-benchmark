"""serve 模式验收：注册 → describe → run → stop。

只依赖 ``forge_tool``（py3.12）。没有它时整文件跳过——在 py3.11 的 RoboDojo
环境里跑 pytest 不会因此变红。

对应的上机验收三步（README「serve 模式验收」）就是这里的前几个测试。
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("forge_tool", reason="serve 层需要 forge_tool（仅 py3.12）")
pytest.importorskip("forge_msgs", reason="需要 forge_msgs")

from forge_msgs import JointCommand, ToolMessage  # noqa: E402
from forge_tool import (  # noqa: E402
    EndpointRegistryResponse,
    ToolContext,
    ToolExecutionKey,
    ToolRequest,
    make_endpoint_registry_response_envelope,
    make_invoke_request_envelope,
)
from forge_tool.dora import tool_envelope_to_message, tool_message_to_envelope  # noqa: E402

from bench_tool.descriptor import BENCH_DESCRIPTOR, OP_DESCRIBE, OP_RUN  # noqa: E402
from bench_tool.node import (  # noqa: E402
    ACTION_INPUT_ID,
    TOOL_INPUT_ID,
    TOOL_OUTPUT_ID,
)

ENDPOINT_ID = BENCH_DESCRIPTOR.endpoint_id


def _messages(node) -> list[ToolMessage]:
    return [ToolMessage.from_arrow(value) for oid, value in node.sent if oid == TOOL_OUTPUT_ID]


def _context(operation: str, invocation_id: str) -> ToolContext:
    return ToolContext(
        execution_key=ToolExecutionKey(invocation_id=invocation_id, attempt_id="a1"),
        tool_id=f"{ENDPOINT_ID}.{operation}",
        implementation_id="forge.benchmark.robodojo",
        endpoint_id=ENDPOINT_ID,
        operation=operation,
    )


def _invoke(loop, operation: str, invocation_id: str, arguments: dict | None = None) -> None:
    envelope = make_invoke_request_envelope(
        ToolRequest(arguments=arguments or {}),
        _context(operation, invocation_id),
        request_id=f"req-{invocation_id}",
        endpoint_instance_id=loop.endpoint_instance_id,
    )
    loop.process_event(
        {
            "type": "INPUT",
            "id": TOOL_INPUT_ID,
            "value": tool_envelope_to_message(envelope).to_arrow(),
        }
    )


def _action(adapter) -> object:
    names = list(adapter.action_component_names())
    return JointCommand.from_np(np.zeros(len(names)), names, "position").to_arrow()


# ---------------------------------------------------------------- 注册与租约
def test_registers_on_first_event(loop, node) -> None:
    assert loop.process_event({"type": "INPUT", "id": "tick", "value": None}) is None
    messages = _messages(node)
    assert messages and messages[0].message_type == "endpoint.register"


def test_registry_response_acknowledged(loop, node) -> None:
    loop.process_event({"type": "INPUT", "id": "tick", "value": None})
    registration = _messages(node)[0]
    response = make_endpoint_registry_response_envelope(
        EndpointRegistryResponse(
            operation="register", status="accepted", registry_revision=1, lease_ttl_ms=3000
        ),
        tool_message_to_envelope(registration),
    )
    loop.process_event(
        {
            "type": "INPUT",
            "id": TOOL_INPUT_ID,
            "value": tool_envelope_to_message(response).to_arrow(),
        }
    )
    assert loop.lease.pending is None
    assert loop.lease.next_registration > 0


def test_caps_reports_node_ready_in_optional_mode(loop) -> None:
    caps = loop.caps()
    assert caps["node_ready"] is True          # handshake=optional
    assert caps["endpoint_id"] == ENDPOINT_ID
    assert caps["num_tasks"] >= 1
    assert "limits" in caps


# ---------------------------------------------------------------- describe
def test_describe_invoke_returns_capabilities(loop, node) -> None:
    _invoke(loop, OP_DESCRIBE, "inv-desc")
    messages = _messages(node)
    assert messages[-1].message_type == "tool.invoke.response"
    payload = json.loads(messages[-1].payload_json)
    # 两种封装（直接 outputs / 包一层 result）都接受
    outputs = payload.get("outputs") or (payload.get("result") or {}).get("outputs") or {}
    for key in ("benchmark", "suite", "tasks", "action_spaces", "action_type", "state_dim"):
        assert key in outputs, f"describe 缺 {key}（实际键：{sorted(outputs)}）"
    assert outputs["benchmark"] == "robodojo"


# ---------------------------------------------------------------- run
def test_run_invoke_completes_with_contract_result(loop, node, adapter) -> None:
    _invoke(loop, OP_RUN, "inv-1", {"task_ids": [0], "init_state_ids": [0], "num_runs": 1,
                                    "max_steps": 5})
    assert _messages(node)[-1].message_type == "tool.invoke.response"
    assert "inv-1" in _messages(node)[-1].payload_json

    loop.process_event(None)  # 拾取 pending → 跑 episode
    assert loop._runner is not None

    for _ in range(5):        # StubAdapter(steps=2) 2 步就 done，多喂几个也无害
        loop.process_event({"type": "INPUT", "id": ACTION_INPUT_ID, "value": _action(adapter)})

    record = loop.table.get("inv-1")
    assert record is not None and record.phase == "completed"
    assert record.outputs is not None
    outputs = record.outputs
    # 7 字段契约（ToolResult.outputs）——就是下游 Agent 唯一能看到的东西
    assert set(outputs) == {
        "run_id",
        "status",
        "total_episodes",
        "completed_episodes",
        "success_rate",
        "result_file",
        "failure_summary",
    }, f"7 字段契约不符：{sorted(outputs)}"
    assert outputs["status"] in {"succeeded", "partial", "failed"}
    assert outputs["total_episodes"] == 1


def test_busy_is_rejected_while_running(loop, node) -> None:
    _invoke(loop, OP_RUN, "inv-1", {"task_ids": [0], "num_runs": 1, "max_steps": 5})
    loop.process_event(None)
    _invoke(loop, OP_RUN, "inv-2", {"task_ids": [0], "num_runs": 1, "max_steps": 5})
    last = _messages(node)[-1]
    assert last.message_type == "tool.invoke.response"
    assert "FORGE_ENDPOINT_CAPACITY" in last.payload_json


def test_idle_action_dropped(loop, adapter) -> None:
    assert (
        loop.process_event({"type": "INPUT", "id": ACTION_INPUT_ID, "value": _action(adapter)})
        is None
    )
    assert loop._runner is None


def test_second_run_after_completion(loop, node, adapter) -> None:
    _invoke(loop, OP_RUN, "inv-1", {"task_ids": [0], "num_runs": 1, "max_steps": 5})
    loop.process_event(None)
    for _ in range(3):
        loop.process_event({"type": "INPUT", "id": ACTION_INPUT_ID, "value": _action(adapter)})
    assert loop.table.get("inv-1").phase == "completed"

    _invoke(loop, OP_RUN, "inv-2", {"task_ids": [0], "num_runs": 1, "max_steps": 5})
    assert "inv-2" in _messages(node)[-1].payload_json


# ---------------------------------------------------------------- 上限拒绝
def test_plan_over_limit_rejected_without_side_effects(loop, node) -> None:
    """超过 max_total_episodes 必须在开跑前拒绝（不建 runner、不 reset）。"""
    _invoke(loop, OP_RUN, "inv-1", {"task_ids": [0], "num_runs": 9, "max_steps": 5})
    last = _messages(node)[-1]
    assert last.message_type == "tool.invoke.response"
    assert "max_total_episodes" in last.payload_json or "FORGE_" in last.payload_json
    loop.process_event(None)
    assert loop._runner is None


def test_suite_override_is_rejected(loop, node) -> None:
    """run 时切 suite 必须被拒——env 是按节点配置构建并缓存的，静默接受会给出假结果。"""
    _invoke(loop, OP_RUN, "inv-1", {"suite": "general_pickup", "task_ids": [0], "num_runs": 1})
    last = _messages(node)[-1]
    assert last.message_type == "tool.invoke.response"
    assert "suite" in last.payload_json
    assert "BENCH_INVALID_ARGUMENT" in last.payload_json or "outcome\":\"rejected" in last.payload_json.replace(" ", "")
    loop.process_event(None)
    assert loop._runner is None


def test_shutdown_terminates_cleanly(loop, node) -> None:
    loop.process_event({"type": "INPUT", "id": "tick", "value": None})
    loop.shutdown()
    types = [m.message_type for m in _messages(node)]
    assert "endpoint.register" in types
    assert loop._closed is True
