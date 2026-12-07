#!/usr/bin/env python3
"""组装"三节点闭环" dataflow：gateway + serve(评测) + ReKep 策略。

输入（都在 `smoke/` 里）：
    dataflow_serve.yaml   gateway + 评测节点（官方 serve 模式的产物）
    dataflow.yaml         策略节点（含调试好的 REKEP_* 环境变量）

输出：
    dataflow_full.yaml    三节点闭环，可直接 `dora run`

为什么不手写：策略节点那堆 REKEP_* 环境变量（参考运行时 / IK / libEGL）是调出来的，
手动抄写容易漏；而且节点间的边（`policy/action` → `bench/action`）必须两端同时改，
脚本化能保证一致。

用法：python deploy/make_full_dataflow.py <smoke 目录>
"""

from __future__ import annotations

import os
import pathlib
import sys

import yaml

# 评测节点必须发布的端口（少了策略侧就收不到场景物体）
REQUIRED_BENCH_OUTPUTS = ("scene_objects",)
BENCH_LAUNCHER_HINT = "run_serve.sh"


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: make_full_dataflow.py <smoke 目录>")
        return 2
    smoke = pathlib.Path(sys.argv[1])
    serve = yaml.safe_load((smoke / "dataflow_serve.yaml").read_text(encoding="utf-8"))
    real = yaml.safe_load((smoke / "dataflow.yaml").read_text(encoding="utf-8"))

    gateway = next(n for n in serve["nodes"] if n["id"] == "gateway")
    bench = dict(next(n for n in serve["nodes"] if n["id"] == "bench"))
    policy_src = next(n for n in real["nodes"] if "policy" in n["id"])

    # 1) 评测节点输出：策略侧要用 scene_objects
    outputs = list(bench.get("outputs") or [])
    for port in REQUIRED_BENCH_OUTPUTS:
        if port not in outputs:
            anchor = outputs.index("policy_command") if "policy_command" in outputs else len(outputs)
            outputs.insert(anchor, port)
    bench["outputs"] = outputs

    # 2) 诊断开关写进评测节点：环境跑在 bench 节点 spawn 的 worker 里，
    #    写策略节点完全无效（踩过：BENCH_DEBUG 一直不生效）。
    bench_env = dict(bench.get("env") or {})
    bench_env["BENCH_DEBUG"] = os.environ.get("BENCH_DEBUG", "0")
    bench["env"] = bench_env

    # 3) 策略节点：统一 id 为 policy，输入全部指向 bench
    policy = {
        "id": "policy",
        "path": policy_src["path"],
        "args": policy_src.get("args", ""),
        "env": dict(policy_src.get("env") or {}),
        "inputs": {},
        "outputs": ["action", "policy_command_status"],
    }
    for key, value in (policy_src.get("inputs") or {}).items():
        if key == "tick":
            policy["inputs"]["tick"] = value
            continue
        target = value if isinstance(value, str) else value.get("source")
        policy["inputs"][key] = target.replace("robodojo_stub/", "bench/").replace(
            "robodojo_eval/", "bench/"
        )
    policy["inputs"]["policy_command"] = {"source": "bench/policy_command", "queue_size": 32}

    # 4) 评测节点接上策略的动作与回执
    bench["inputs"] = dict(bench.get("inputs") or {})
    bench["inputs"]["action"] = "policy/action"
    bench["inputs"]["policy_command_status"] = "policy/policy_command_status"

    full = {"nodes": [gateway, bench, policy]}
    out = smoke / "dataflow_full.yaml"
    out.write_text(yaml.safe_dump(full, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"  written {out}")
    for node in full["nodes"]:
        env = node.get("env") or {}
        print(
            f"  {node['id']:10s} path={pathlib.Path(node.get('path', '')).name:22s} "
            f"BENCH_DEBUG={env.get('BENCH_DEBUG')!r} "
            f"inputs={list(node.get('inputs') or {})}"
        )
    if not any(BENCH_LAUNCHER_HINT in (n.get("path") or "") for n in full["nodes"]):
        print(f"  [warn] 没有任何节点用 {BENCH_LAUNCHER_HINT} 启动，检查 dataflow_serve.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
