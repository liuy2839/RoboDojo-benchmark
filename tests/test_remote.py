"""``remote.py`` 的单测：往返、嵌套、二进制安全、错误帧。"""

from __future__ import annotations

import numpy as np
import pytest

from _core.remote import decode, encode


def test_roundtrip_scalars_and_strings():
    payload = {"status": "ok", "n": 3, "ratio": 0.5, "flag": True, "none": None}
    assert decode(encode(payload)) == payload


def test_roundtrip_nested_arrays():
    payload = {
        "state": np.arange(28, dtype=np.float64),
        "images": {"image/head": np.zeros((4, 5, 3), dtype=np.uint8)},
        "extras": {"scene_objects": [{"name": "bottle", "position": [0.1, 0.2, 0.3]}]},
        "nested": [[np.ones(2, dtype=np.float32)]],
    }
    out = decode(encode(payload))
    assert np.array_equal(out["state"], payload["state"])
    assert out["state"].dtype == np.float64
    assert np.array_equal(out["images"]["image/head"], payload["images"]["image/head"])
    assert out["images"]["image/head"].shape == (4, 5, 3)
    assert out["extras"]["scene_objects"][0]["name"] == "bottle"
    assert np.array_equal(out["nested"][0][0], np.ones(2, dtype=np.float32))


def test_roundtrip_preserves_dtype():
    for dtype in (np.uint8, np.float32, np.float64, np.int32):
        arr = np.arange(6, dtype=dtype)
        out = decode(encode({"a": arr}))
        assert out["a"].dtype == np.dtype(dtype)


def test_multiple_arrays_order_independent():
    payload = {"a": np.arange(3, dtype=np.uint8), "b": np.arange(4, dtype=np.float64)}
    out = decode(encode(payload))
    assert np.array_equal(out["a"], payload["a"])
    assert np.array_equal(out["b"], payload["b"])


def test_bad_magic_rejected():
    frame = bytearray(encode({"a": 1}))
    frame[0:4] = b"XXXX"
    with pytest.raises(ValueError, match="magic"):
        decode(bytes(frame))


def test_truncated_frame_rejected():
    with pytest.raises(ValueError, match="太短"):
        decode(b"RR")


def test_truncated_payload_rejected():
    frame = encode({"a": np.arange(3, dtype=np.uint8)})
    with pytest.raises(ValueError, match="blob 长度不符"):
        decode(frame[:-2])


def test_empty_dict():
    assert decode(encode({})) == {}
