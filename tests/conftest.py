"""单测夹具：sys.path 兜底 + 仓库内临时目录。

不用 pytest 的 ``tmp_path``：它落在系统临时目录，某些沙箱/共享机上不可写
（``PermissionError``），会让纯逻辑单测因为"环境的锅"失败。
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP_ROOT = ROOT / "tests" / ".tmp"


@pytest.fixture()
def workdir():
    """一个空的、可写的、仓库内临时目录（yield 后删除）。"""
    path = _TMP_ROOT / f"case-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
