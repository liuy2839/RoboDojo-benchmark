#!/usr/bin/env python3
"""校验生成后的 dataflow：节点是否齐全、关键 env 是否落到正确的节点上。

踩过的坑（这个脚本就是为了挡住它们）：
* `BENCH_DEBUG` 写进策略节点 → 评测 worker 看不到，诊断日志全空；
* 策略节点用了不设 VLM 环境的启动脚本 → 客户端退回 api.openai.com；
* `REKEP_REF_RUNTIME` 丢失 → 策略去写只读目录，每 tick 抛 PermissionError；
* `REKEP_PLAN_CACHE` 忘关 → 每轮重放旧计划（换任务直接失效）。

用法：python deploy/verify_env.py <dataflow_full.yaml> [--expect-debug] [--expect-no-cache]
"""

from __future__ import annotations

import argparse
import sys

import yaml

POLICY_REQUIRED = ("REKEP_PLAN_SOURCE", "REKEP_REF_RUNTIME", "REKEP_PERCEPTION")
CACHE_KEY = "REKEP_PLAN_CACHE"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--expect-debug", action="store_true", help="要求评测节点 BENCH_DEBUG=1")
    parser.add_argument("--expect-no-cache", action="store_true", help="要求计划回放是关闭的")
    args = parser.parse_args()

    data = yaml.safe_load(open(args.path, encoding="utf-8"))
    nodes = {node["id"]: node for node in data.get("nodes", [])}
    problems: list[str] = []

    bench = nodes.get("bench")
    policy = nodes.get("policy")
    if bench is None:
        problems.append("缺少 bench 节点")
    if policy is None:
        problems.append("缺少 policy 节点")

    if bench is not None:
        debug = (bench.get("env") or {}).get("BENCH_DEBUG")
        print(f"  bench  BENCH_DEBUG={debug!r}")
        if args.expect_debug and str(debug) not in ("1", "1.0", "'1'"):
            problems.append("评测节点 BENCH_DEBUG 不是 1")

    if policy is not None:
        env = policy.get("env") or {}
        for key in POLICY_REQUIRED:
            if not env.get(key):
                problems.append(f"策略节点缺 {key}")
        cache = env.get(CACHE_KEY)
        print(f"  policy PLAN_SOURCE={env.get('REKEP_PLAN_SOURCE')!r} PLAN_CACHE={cache!r}")
        if args.expect_no_cache and cache not in (None, "", "null"):
            problems.append(f"计划回放应为空，实际 {cache!r}")
        if "run_policy.sh" in str(policy.get("path", "")):
            problems.append("策略节点用了 run_policy.sh（不会设置 VLM 环境）")

    if problems:
        print("[fail] 校验失败：")
        for item in problems:
            print(f"  - {item}")
        return 1
    print("[ok] dataflow 校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
