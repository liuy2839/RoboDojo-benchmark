"""握手校验的单测：静态表 + 逐项 mismatch。

纯函数，不需要 Isaac / dora / forge-msgs。
"""

from __future__ import annotations

import pytest

from adapters.robodojo_adapter import (
    StaticSnapshot,
    static_action_names,
    static_state_names,
)
from config import RoboDojoConfig
from handshake.validate import ERROR, WARNING, errors_only, render, validate


def _cfg(**overrides) -> RoboDojoConfig:
    cfg = RoboDojoConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _report(**overrides):
    report = {
        "protocol_version": "policy.handshake/v1",
        "policy_id": "default",
        "action_type": "ee",
        "action_names": list(static_action_names("arx_x5", "ee")),
        "cameras": ["image/head"],
        "state_names": list(static_state_names("arx_x5")),
        "obs_state_dim": 28,
        "extra_inputs": ["scene_objects"],
        "emit_chunk_end": True,
        "chunk_per_action": True,
        "weight_id": "rekep-ee",
    }
    report.update(overrides)
    return report


SNAPSHOT = StaticSnapshot(env_cfg_type="arx_x5", action_type="ee")


# ---------------------------------------------------------------- 静态表
def test_static_action_names():
    joint = static_action_names("arx_x5", "joint")
    ee = static_action_names("arx_x5", "ee")
    assert len(joint) == 14
    assert len(ee) == 16
    assert ee[0] == "left_ee_pose.0"
    assert ee[7] == "left_ee_joint_state.0"
    assert ee[8] == "right_ee_pose.0"
    assert joint[0] == "left_arm_joint_state.0"
    assert joint[6] == "left_ee_joint_state.0"


def test_static_state_names():
    names = static_state_names("arx_x5")
    assert len(names) == 28
    assert names[0] == "left_arm_joint_state.0"
    assert names[-1] == "right_ee_pose.6"


def test_static_unknown_robot_raises():
    with pytest.raises(KeyError, match="静态快照里没有机器人"):
        static_state_names("franka")


def test_snapshot_exposes_protocol_fields():
    assert SNAPSHOT.state_dim == 28
    assert SNAPSHOT.accepted_action_spaces == ("joint", "ee")
    assert len(SNAPSHOT.action_component_names()) == 16


# ---------------------------------------------------------------- 通过
def test_good_report_passes():
    items = validate(
        _report(), SNAPSHOT, _cfg(), published_extras=["scene_objects"]
    )
    assert errors_only(items) == []


# ---------------------------------------------------------------- 逐项失败
def test_action_type_not_accepted_short_circuits():
    items = validate(_report(action_type="cartesian"), SNAPSHOT, _cfg())
    assert [i["field"] for i in items] == ["action_type"]


def test_action_names_mismatch_reports_first_diff():
    bad = list(static_action_names("arx_x5", "ee"))
    bad[3] = "left_ee_pose.X"
    items = errors_only(validate(_report(action_names=bad), SNAPSHOT, _cfg()))
    mismatch = next(i for i in items if i["field"] == "action_names")
    assert mismatch["first_diff"][0] == 3
    assert mismatch["first_diff"][1] == "left_ee_pose.3"


def test_action_names_short_list_is_caught():
    items = errors_only(
        validate(_report(action_names=["left_ee_pose.0"]), SNAPSHOT, _cfg())
    )
    mismatch = next(i for i in items if i["field"] == "action_names")
    assert mismatch["expected"] != mismatch["actual"]


def test_camera_not_provided_by_env():
    items = errors_only(validate(_report(cameras=["image/top"]), SNAPSHOT, _cfg()))
    camera = next(i for i in items if i["field"] == "cameras")
    assert camera["missing"] == ["image/top"]


def test_obs_state_dim_mismatch():
    items = errors_only(validate(_report(obs_state_dim=14), SNAPSHOT, _cfg()))
    assert any(i["field"] == "obs_state_dim" for i in items)


def test_state_names_mismatch():
    bad = list(static_state_names("arx_x5"))
    bad[0], bad[1] = bad[1], bad[0]
    items = errors_only(validate(_report(state_names=bad), SNAPSHOT, _cfg()))
    mismatch = next(i for i in items if i["field"] == "state_names")
    assert mismatch["first_diff"][0] == 0


def test_extra_input_policy_wants_but_benchmark_off():
    """策略要 scene_objects，但评测端没开 publish_scene_objects → 硬错误。"""
    items = errors_only(
        validate(_report(), SNAPSHOT, _cfg(publish_scene_objects=False), published_extras=[])
    )
    extra = next(i for i in items if i["field"] == "extra_inputs")
    assert extra["missing"] == ["scene_objects"]


def test_extra_input_benchmark_publishes_but_unused_is_warning():
    items = validate(
        _report(extra_inputs=[]),
        SNAPSHOT,
        _cfg(publish_scene_objects=True),
        published_extras=["scene_objects"],
    )
    assert errors_only(items) == []
    assert any(i["field"] == "extra_inputs" and i["level"] == WARNING for i in items)


def test_chunk_per_action_requires_emit_chunk_end():
    items = errors_only(
        validate(_report(emit_chunk_end=False, chunk_per_action=True), SNAPSHOT, _cfg())
    )
    assert any(i["field"] == "emit_chunk_end" for i in items)


def test_missing_protocol_version_is_warning_only():
    items = validate(
        _report(protocol_version=None), SNAPSHOT, _cfg(),
        published_extras=["scene_objects"],
    )
    assert errors_only(items) == []
    assert any(i["field"] == "protocol_version" and i["level"] == WARNING for i in items)


def test_missing_weight_id_is_warning_only():
    items = validate(
        _report(weight_id=None), SNAPSHOT, _cfg(),
        published_extras=["scene_objects"],
    )
    assert errors_only(items) == []
    assert any(i["field"] == "weight_id" and i["level"] == WARNING for i in items)


def test_render_mentions_field_and_expected():
    text = render(errors_only(validate(_report(obs_state_dim=14), SNAPSHOT, _cfg())))
    assert "obs_state_dim" in text
    assert "期望" in text
