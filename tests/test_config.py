"""配置与批次工具的单测（纯逻辑，不需要 Isaac / dora）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from _core.config import derive_episode_seed, parse_id_list
from config import load_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "config.example.yaml"


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    assert cfg.benchmark == "robodojo"
    assert cfg.env_cfg_type == "arx_x5"
    assert cfg.action_type == "joint"
    assert cfg.policy_id == "default"
    assert len(cfg.camera_map) == 3
    assert cfg.publish_scene_objects is False
    assert cfg.handshake_timeout_s == 900.0
    assert cfg.reset_ack_timeout_s == 5.0
    assert cfg.watchdog_s == 20.0
    assert cfg.give_up_after_s == 900.0
    assert cfg.max_republishes == 30
    # tasks 为空 = 单任务模式
    assert cfg.tasks == []


def test_result_dir_is_absolute_relative_to_yaml():
    cfg = load_config(EXAMPLE)
    assert Path(cfg.result_dir).is_absolute()
    assert Path(cfg.result_dir).parts[-2:] == ("results", "benchmark")
    # 相对 YAML 所在目录（仓库根），不是 cwd
    assert Path(cfg.result_dir).parent.parent == ROOT


def test_raw_path_recorded():
    cfg = load_config(EXAMPLE)
    assert Path(cfg.raw_path) == EXAMPLE


def test_missing_config_raises(workdir):
    with pytest.raises(FileNotFoundError, match="评测配置不存在"):
        load_config(workdir / "nope.yaml")


def test_bad_action_type_rejected(workdir):
    path = workdir / "bad.yaml"
    path.write_text("benchmark: robodojo\nsuite: t\naction_type: cartesian\n", encoding="utf-8")
    with pytest.raises(ValueError, match="action_type"):
        load_config(path)


def test_bad_camera_map_rejected(workdir):
    path = workdir / "bad.yaml"
    path.write_text("benchmark: robodojo\nsuite: t\ncamera_map: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="camera_map"):
        load_config(path)


def test_negative_watchdog_rejected(workdir):
    path = workdir / "bad.yaml"
    path.write_text("benchmark: robodojo\nsuite: t\nwatchdog_s: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="watchdog_s"):
        load_config(path)


# ---------------------------------------------------------------- 批次工具
def test_handshake_mode_default_and_validation(workdir):
    assert load_config(EXAMPLE).handshake_mode == "required"

    ok = workdir / "opt.yaml"
    ok.write_text("benchmark: robodojo\nsuite: t\nhandshake: optional\n", encoding="utf-8")
    assert load_config(ok).handshake_mode == "optional"

    bad = workdir / "bad.yaml"
    bad.write_text("benchmark: robodojo\nsuite: t\nhandshake: maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="handshake"):
        load_config(bad)


def test_additional_info_default():
    """官方 env_cfg 组装要读它（robodojo_env._build_env_cfg）。"""
    cfg = load_config(EXAMPLE)
    assert cfg.additional_info == "forge"


def test_parse_id_list_forms():
    assert parse_id_list(None, []) == []
    assert parse_id_list("all", []) == []
    assert parse_id_list("0-2", []) == [0, 1, 2]
    assert parse_id_list("0,2-3,8", []) == [0, 2, 3, 8]
    assert parse_id_list([1, 2], []) == [1, 2]
    assert parse_id_list(5, []) == [5]


def test_parse_id_list_empty_list_is_error():
    """benchmark-plan 约定：null = 全部，[] = 配置写错。"""
    with pytest.raises(ValueError, match="空列表"):
        parse_id_list([], [])


def test_episode_seed_is_stable_and_distinct():
    a = derive_episode_seed(0, 1, 2, 0)
    assert a == derive_episode_seed(0, 1, 2, 0)  # 纯算术，跨进程恒定
    assert a != derive_episode_seed(0, 1, 2, 1)
    assert a != derive_episode_seed(0, 1, 3, 0)
    assert 0 <= a <= 0x7FFF_FFFF


def test_episode_plan_is_cartesian_product():
    from _core.config import BaseBenchmarkConfig

    cfg = BaseBenchmarkConfig(task_ids=[0, 1], init_state_ids=[0, 1, 2], num_runs=2)
    plan = cfg.episode_plan()
    assert len(plan) == 2 * 3 * 2
    assert plan[0] == (0, 0, 0)
    assert plan[-1] == (1, 2, 1)
    assert cfg.total_episodes == len(plan)
