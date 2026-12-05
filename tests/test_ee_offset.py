"""末端偏移补偿的纯逻辑测试（不需要 Isaac / env 实例）。"""

from __future__ import annotations

import numpy as np

from adapters.robodojo_env import (
    EE_OFFSET_CLAMP_M,
    EE_OFFSET_MAX_UPDATE_M,
    RoboDojoEpisodeEnv,
)


def _make() -> RoboDojoEpisodeEnv:
    """绕过 __init__（它要 Isaac app），只装补偿逻辑需要的状态。"""
    env = RoboDojoEpisodeEnv.__new__(RoboDojoEpisodeEnv)
    env._ee_offset = np.zeros(3)
    env._ee_offset_ready = False
    env._ee_offset_active = True
    env._log = lambda _m: None
    return env


def test_first_update_sets_offset_directly():
    env = _make()
    env._update_ee_offset(np.zeros(7), [0.01, -0.02, 0.03])
    assert env._ee_offset_ready
    assert np.allclose(env._ee_offset, [0.01, -0.02, 0.03])


def test_large_jump_is_treated_as_lag_not_bias():
    env = _make()
    env._update_ee_offset(np.zeros(7), [EE_OFFSET_MAX_UPDATE_M * 3, 0.0, 0.0])
    assert not env._ee_offset_ready, "大跳变（跟随滞后）不应被学成偏置"


def test_integral_is_clamped():
    env = _make()
    raw = np.zeros(7)
    for _ in range(500):
        env._update_ee_offset(raw, [0.03, 0.03, 0.03])
    assert np.all(np.abs(env._ee_offset) <= EE_OFFSET_CLAMP_M + 1e-9)


def test_apply_subtracts_offset_and_returns_raw():
    env = _make()
    env._ee_offset = np.array([0.01, 0.02, -0.03])
    action = {"left_ee_pose": np.array([0.5, 0.1, 0.9, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)}
    raw = env._apply_ee_offset(action)
    assert np.allclose(raw[:3], [0.5, 0.1, 0.9])
    assert np.allclose(action["left_ee_pose"][:3], [0.49, 0.08, 0.93], atol=1e-6)


def test_apply_is_noop_when_offset_disabled():
    env = _make()
    env._ee_offset_active = False
    env._ee_offset = np.array([0.01, 0.02, 0.03])
    action = {"left_ee_pose": np.array([0.5, 0.1, 0.9, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)}
    env._apply_ee_offset(action)
    assert np.allclose(action["left_ee_pose"][:3], [0.5, 0.1, 0.9])
