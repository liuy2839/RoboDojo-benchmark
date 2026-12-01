"""服务模式：一次 ``benchmark.controller/run`` session 的**描述**（不含事件循环）。

循环在 ``bench_tool/node.py``。本模块只回答两个问题：

1. ``capabilities_payload``：describe（Query）返回什么；
2. ``normalize_plan``：run 的参数怎么校验/归一化成一次 ``BenchmarkRunner`` 的配置。

⚠️ 不 import ``forge_tool``：``_core`` 保持零 tool 依赖，autorun 的独立跑法
不为此拖进任何 tool 运行时。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .config import BaseBenchmarkConfig, parse_id_list, resolve_and_validate_plan


def bench_limits(cfg: BaseBenchmarkConfig) -> dict[str, int]:
    """serve 模式的批次护栏，0 = 不限。endpoint 按这个拒绝超预算计划。"""
    return {
        "max_total_episodes": int(getattr(cfg, "max_total_episodes", 0) or 0),
        "max_max_steps": int(getattr(cfg, "max_max_steps", 0) or 0),
    }


def camera_ids(cfg: BaseBenchmarkConfig, adapter: Any) -> list[str]:
    """要发布出去的图像通道名。以 config 的 ``camera_map`` 为准。"""
    mapping = getattr(cfg, "camera_map", None)
    if isinstance(mapping, dict) and mapping:
        return sorted(mapping)
    hook = getattr(adapter, "camera_ids", None)
    if callable(hook):
        try:
            return sorted(str(x) for x in hook())
        except Exception:  # noqa: BLE001 - 拿不到相机名不该挡住 describe
            return []
    return []


def capabilities_payload(
    cfg: BaseBenchmarkConfig,
    adapter: Any,
    *,
    handshake_report: dict[str, Any] | None = None,
    limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """describe 的数据源：进程内直读，一次 describe 就是一次真实快照。"""
    tasks: list[dict[str, Any]] = []
    names = getattr(adapter, "tasks", None)
    for task_id in range(getattr(adapter, "num_tasks", 0)):
        entry: dict[str, Any] = {
            "task_id": task_id,
            "num_init_states": int(adapter.num_init_states(task_id)),
        }
        if isinstance(names, list) and task_id < len(names):
            entry["name"] = str(names[task_id])
        tasks.append(entry)

    snapshot = getattr(adapter, "snapshot", None)
    payload: dict[str, Any] = {
        "benchmark": cfg.benchmark,
        "suite": cfg.suite,
        "tasks": tasks,
        "num_tasks": len(tasks),
        "cameras": camera_ids(cfg, adapter),
        "action_spaces": list(getattr(snapshot, "accepted_action_spaces", ()) or ()),
        "action_type": getattr(snapshot, "action_type", None),
        "state_dim": getattr(snapshot, "state_dim", None),
        "max_steps": cfg.max_steps,
        "defaults": {
            "seed": cfg.seed,
            "num_runs": cfg.num_runs,
            "send_instruction": cfg.send_instruction,
            "emit_chunk_end": True,
        },
        "limits": limits or bench_limits(cfg),
        "publish": {
            "scene_objects": bool(getattr(cfg, "publish_scene_objects", False)),
            "camera_info": bool(getattr(cfg, "publish_camera_info", False)),
            "depth": bool(getattr(cfg, "publish_depth", False)),
        },
        "policy_id": cfg.policy_id,
        "policy": handshake_report or None,
        "reproducibility": _safe_reproducibility(adapter),
    }
    return payload


def _safe_reproducibility(adapter: Any) -> dict[str, Any]:
    hook = getattr(adapter, "reproducibility", None)
    try:
        return dict(hook()) if callable(hook) else {}
    except Exception:  # noqa: BLE001
        return {}


def normalize_plan(
    arguments: dict[str, Any],
    cfg: BaseBenchmarkConfig,
    adapter: Any,
    capabilities: dict[str, Any],
) -> BaseBenchmarkConfig:
    """把 run 的参数校验成一份新的配置对象（不改动节点级 cfg）。

    参数：``suite`` / ``task_ids`` / ``init_state_ids`` / ``num_runs`` /
    ``max_steps`` / ``seed``。``task_ids=null`` 跑全部、``[]`` 报错。
    """
    limits = capabilities.get("limits") or bench_limits(cfg)
    data = dict(arguments or {})

    new_cfg = replace(
        cfg,
        task_ids=parse_id_list(data.get("task_ids"), []),
        init_state_ids=parse_id_list(data.get("init_state_ids"), []),
        num_runs=int(data.get("num_runs", cfg.num_runs)),
        max_steps=int(data.get("max_steps", cfg.max_steps)),
        seed=int(data.get("seed", cfg.seed)),
    )
    if "suite" in data and data["suite"]:
        requested = str(data["suite"])
        # **不能**在 run 时切 suite：RoboDojo 的 env 在节点启动时按配置构建并缓存
        # （adapter 也绑着那份 cfg）。静默接受会得到"结果说 A、实际跑 B"的假数据。
        if requested != cfg.suite:
            raise ValueError(
                f"suite 不能在 run 时切换（节点当前 {cfg.suite!r}，请求 {requested!r}）。"
                "换任务集要改 BENCHMARK_CONFIG 的 suite 并重启节点。"
            )
    if new_cfg.num_runs < 1:
        raise ValueError(f"num_runs 必须 ≥1，收到 {new_cfg.num_runs}")
    if new_cfg.max_steps < 1:
        raise ValueError(f"max_steps 必须 ≥1，收到 {new_cfg.max_steps}")

    # fail fast：越界 id 必须在开跑前拒绝，否则异常会在事件循环里再抛一次
    resolve_and_validate_plan(new_cfg, adapter)

    total = new_cfg.total_episodes
    max_total = int(limits.get("max_total_episodes") or 0)
    if max_total and total > max_total:
        raise ValueError(
            f"本次计划 {total} 个 episode，超过服务模式上限 max_total_episodes={max_total}"
        )
    max_max_steps = int(limits.get("max_max_steps") or 0)
    if max_max_steps and new_cfg.max_steps > max_max_steps:
        raise ValueError(
            f"max_steps={new_cfg.max_steps} 超过服务模式上限 max_max_steps={max_max_steps}"
        )
    return new_cfg


__all__ = [
    "bench_limits",
    "camera_ids",
    "capabilities_payload",
    "normalize_plan",
]
