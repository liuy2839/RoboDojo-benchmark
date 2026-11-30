"""``_core``：与具体 benchmark 无关的调度内核。

**不 import 任何 forge_tool**：Tool 面（descriptor / endpoint / 租约 / serve 循环）
全在 ``bench_tool`` 包，这样 autorun 的独立跑法不会为此拖进 tool 运行时。

也不 import 任何仿真器：换 MuJoCo / SAPIEN / Isaac 对这里是透明的。
"""

from __future__ import annotations

from .adapter import BenchmarkAdapter, StepOutcome, default_aggregate
from .config import BaseBenchmarkConfig, derive_episode_seed, resolve_and_validate_plan
from .result import BenchmarkResult, EpisodeRecord

__all__ = [
    "BaseBenchmarkConfig",
    "BenchmarkAdapter",
    "BenchmarkResult",
    "EpisodeRecord",
    "StepOutcome",
    "default_aggregate",
    "derive_episode_seed",
    "resolve_and_validate_plan",
]
