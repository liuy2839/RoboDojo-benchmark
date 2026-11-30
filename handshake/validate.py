"""握手校验：纯函数，无 dora / forge 依赖（可直接单测）。

数据源是策略自报的契约 dict（来自 ``PolicyCommandStatus.outputs_json``），
对照的"期望值"由 ``env_view`` 提供——两级校验共用这一份，只是 env_view 不同：

- 启动期：``RoboDojoAdapter.snapshot``（静态表，不建 Isaac，秒级）
- 每回合：``RoboDojoAdapter``（env 已建，活推导）

返回的每条错误都带 ``field/expected/actual``，让"配错"变成一句能直接改的话。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

PROTOCOL_VERSION = "policy.handshake/v1"

ERROR = "error"
WARNING = "warning"


def _first_diff(expected: list[str], actual: list[str]) -> tuple[int, str, str] | None:
    for index, (want, got) in enumerate(zip(expected, actual, strict=False)):
        if want != got:
            return index, want, got
    if len(expected) != len(actual):
        index = min(len(expected), len(actual))
        return index, expected[index] if index < len(expected) else "<缺失>", (
            actual[index] if index < len(actual) else "<缺失>"
        )
    return None


def validate(
    report: Mapping[str, Any],
    env_view: Any,
    cfg: Any,
    *,
    published_extras: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """逐项比对策略自报契约与本地期望。返回 ``[]`` 表示通过。

    ``env_view`` 需要提供：``accepted_action_spaces`` / ``action_component_names(space)``
    / ``state_dim`` / ``state_joint_names()``。
    """
    errors: list[dict[str, Any]] = []
    published = set(published_extras)

    # ① 协议版本：只报警告（未来加字段时仍能互通）
    version = report.get("protocol_version")
    if version != PROTOCOL_VERSION:
        errors.append(
            {
                "field": "protocol_version",
                "level": WARNING,
                "expected": PROTOCOL_VERSION,
                "actual": version,
            }
        )

    # ② 动作空间必须被环境接受
    action_type = report.get("action_type")
    accepted = list(env_view.accepted_action_spaces)
    if action_type not in accepted:
        errors.append(
            {
                "field": "action_type",
                "level": ERROR,
                "expected": accepted,
                "actual": action_type,
            }
        )
        return errors  # 空间都不对，后面没意义

    # ③ 动作分量名逐字一致（握手最值钱的一项）
    expected_names = list(env_view.action_component_names(action_type))
    actual_names = list(report.get("action_names") or [])
    if actual_names != expected_names:
        errors.append(
            {
                "field": "action_names",
                "level": ERROR,
                "expected": expected_names,
                "actual": actual_names,
                "first_diff": _first_diff(expected_names, actual_names),
            }
        )

    # ④ 策略要的相机 ⊆ 环境能给的
    camera_channels = set(getattr(cfg, "camera_map", {}) or {})
    declared_cameras = set(report.get("cameras") or [])
    missing_cameras = sorted(declared_cameras - camera_channels)
    if missing_cameras:
        errors.append(
            {
                "field": "cameras",
                "level": ERROR,
                "expected": sorted(camera_channels),
                "actual": sorted(declared_cameras),
                "missing": missing_cameras,
            }
        )

    # ⑤ 观测维度
    obs_dim = report.get("obs_state_dim")
    expected_dim = int(getattr(env_view, "state_dim", 0) or 0)
    if obs_dim is not None and expected_dim and int(obs_dim) != expected_dim:
        errors.append(
            {
                "field": "obs_state_dim",
                "level": ERROR,
                "expected": expected_dim,
                "actual": int(obs_dim),
            }
        )

    # ⑥ 观测量名：消灭"state_joints 配错 → 按名查表取空值"这个静默坑
    declared_state = report.get("state_names")
    if declared_state is not None:
        hook = getattr(env_view, "state_joint_names", None)
        if callable(hook):
            expected_state = list(hook())
            actual_state = list(declared_state)
            if actual_state != expected_state:
                errors.append(
                    {
                        "field": "state_names",
                        "level": ERROR,
                        "expected": expected_state,
                        "actual": actual_state,
                        "first_diff": _first_diff(expected_state, actual_state),
                    }
                )

    # ⑦ 扩展观测通道：双向核对（旧仓只有开关，没有对照物）
    declared_extras = set(report.get("extra_inputs") or [])
    wanted_but_off = sorted(declared_extras - published)
    if wanted_but_off:
        errors.append(
            {
                "field": "extra_inputs",
                "level": ERROR,
                "detail": "策略要了评测端没开的通道（检查 config 的 publish_*）",
                "missing": wanted_but_off,
                "expected": sorted(published),
                "actual": sorted(declared_extras),
            }
        )
    published_but_unused = sorted(published - declared_extras)
    if published_but_unused:
        errors.append(
            {
                "field": "extra_inputs",
                "level": WARNING,
                "detail": "评测端发了策略没声明的通道（白占带宽）",
                "unused": published_but_unused,
            }
        )

    # ⑧ chunk 语义自洽
    if bool(report.get("chunk_per_action")) and not bool(report.get("emit_chunk_end")):
        errors.append(
            {
                "field": "emit_chunk_end",
                "level": ERROR,
                "detail": "chunk_per_action=true 但 emit_chunk_end=false：RoboDojo 会少查 is_episode_end()",
            }
        )

    # ⑨ 权重身份（不可追溯不是错误，但要记下来）
    if not report.get("weight_id"):
        errors.append(
            {
                "field": "weight_id",
                "level": WARNING,
                "detail": "策略未自报权重身份，结果不可追溯",
            }
        )

    return errors


def errors_only(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(item) for item in items if item.get("level") == ERROR]


def render(items: Iterable[Mapping[str, Any]]) -> str:
    """把校验结果渲染成一行一项（直接贴进日志/报错）。"""
    lines: list[str] = []
    for item in items:
        head = f"[{item.get('level', ERROR)}] {item.get('field')}"
        if "detail" in item:
            head += f": {item['detail']}"
        if "expected" in item or "actual" in item:
            head += f"\n    期望={item.get('expected')}\n    实得={item.get('actual')}"
        if item.get("missing"):
            head += f"\n    缺少={item['missing']}"
        if item.get("first_diff"):
            index, want, got = item["first_diff"]
            head += f"\n    首个不一致：第 {index} 项 期望={want!r} 实得={got!r}"
        lines.append(head)
    return "\n".join(lines)


__all__ = [
    "ERROR",
    "PROTOCOL_VERSION",
    "WARNING",
    "errors_only",
    "render",
    "validate",
]
