"""benchmark adapters 目录：一个 benchmark 一个文件。

``robodojo_env.py`` 与 ``episode_recorder.py`` 是从旧仓
``PhyAgentOS-Repo/nodes/benchmarks/robodojo_eval`` **逐字搬来**的官方口径封装，
不含本仓的任何改动（只保证 byte-identical 移植，便于与旧结果对分）。

本仓自己写的只有 ``robodojo_adapter.py``（BenchmarkAdapter 适配层）。
"""

from __future__ import annotations
