"""物体位移统计（判断物理抓取是否真的发生）。"""

from __future__ import annotations

from _core.runner import OBJECT_MOVED_THRESHOLD_M, object_travel


def test_object_travel_basic():
    start = {"hammer": [0.0, 0.0, 0.8], "toolbox": [0.3, 0.2, 0.8]}
    end = {"hammer": [0.0, 0.0, 0.95], "toolbox": [0.3, 0.2, 0.8]}
    travel = object_travel(start, end)
    assert abs(travel["hammer"] - 0.15) < 1e-9
    assert travel["toolbox"] == 0.0


def test_object_travel_skips_missing():
    travel = object_travel({"a": [0, 0, 0]}, {"b": [1, 1, 1]})
    assert travel == {}


def test_moved_threshold_is_small_but_nonzero():
    """门限要能滤掉接触抖动，又不能把真实抓取滤掉。"""
    assert 0.005 <= OBJECT_MOVED_THRESHOLD_M <= 0.05


def test_object_travel_uses_3d_distance():
    travel = object_travel({"a": [0.0, 0.0, 0.0]}, {"a": [0.03, 0.04, 0.0]})
    assert abs(travel["a"] - 0.05) < 1e-9
