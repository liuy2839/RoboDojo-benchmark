"""配置策略节点的 env（VLM / 计划 / 执行开关），并注入评测节点的诊断开关。

为什么需要它：`dataflow.yaml` 里策略节点的 env 有一堆强耦合的键，手改容易漏、也容易
把 YAML 改坏（踩过：把键追加到文件末尾导致解析失败）。这个脚本是**唯一入口**。

用法：
    python deploy/configure_policy_node.py smoke/dataflow.yaml \
        --vlm-base-url http://127.0.0.1:8010/v1 --vlm-model qwen3-vl-4b \
        --plan-cache /path/to/plan_dir      # 不传则不启用计划回放

常用开关（都可以用环境变量一次性透传）：
    --plan-source vlm|template       REKEP_PLAN_SOURCE
    --orientation current|downward|solver|grasp_solver
    --max-stages N                   只跑前 N 阶段（0=全跑）
    --loop-plan                      计划跑完回到第 1 阶段（多趟推动用）
    --stage-frame-budget N           每阶段帧数上限（0=不限）
    --scene-seed N                   求解器随机种子（0=不固定）
    --bench-debug                    打开评测侧诊断日志（BENCH_DEBUG=1）
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# 策略节点必需的键（会覆盖已有值；缺失则插入到 REKEP_PLAN_SOURCE 之后）
POLICY_KEYS = (
    "REKEP_PLAN_SOURCE",
    "REKEP_REF_RUNTIME",
    "REKEP_PERCEPTION",
    "REKEP_VLM_BASE_URL",
    "REKEP_VLM_MODEL",
    "REKEP_VLM_API_KEY",
    "REKEP_VLM_TEXT_ONLY",
    "REKEP_PLAN_CACHE",
    "REKEP_ORIENTATION_MODE",
    "REKEP_STAGE_FRAME_BUDGET",
    "REKEP_MAX_STAGES",
    "REKEP_LOOP_PLAN",
    "REKEP_SCENE_SEED",
)
ANCHOR = "REKEP_PLAN_SOURCE"
# 策略节点必须用"会设置 VLM 环境"的启动脚本；写成 run_policy.sh
# 会让客户端退回 https://api.openai.com，报 Network is unreachable。
# 换机器时用 --policy-launcher 或同名环境变量覆盖。
POLICY_LAUNCHER = os.environ.get("POLICY_LAUNCHER", "/data1/liuyi/rr/run_policy_vlm.sh")
BENCH_LAUNCHER = "run_serve.sh"


def _rewrite_policy_env(
    lines: list[str], values: dict[str, str], launcher: str = POLICY_LAUNCHER
) -> list[str]:
    """覆盖/插入策略节点 env；同时把启动脚本换成 VLM 版。"""
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        match = re.match(r"^(\s*)([A-Z][A-Z0-9_]*)\s*:", line)
        if match and match.group(2) in values:
            out.append(f"{match.group(1)}{match.group(2)}: {_yaml_value(values[match.group(2)])}")
            seen.add(match.group(2))
            continue
        if re.match(r"^\s*path:.*run_policy\.sh\s*$", line):
            lead = line[: len(line) - len(line.lstrip())]
            out.append(f"{lead}path: {launcher}")
            continue
        out.append(line)

    missing = [key for key in POLICY_KEYS if key not in seen]
    if missing:
        anchor = next(
            (i for i, line in enumerate(out) if re.match(rf"^\s*{ANCHOR}\s*:", line)),
            None,
        )
        indent = "    "
        if anchor is not None:
            indent = re.match(r"^(\s*)", out[anchor]).group(1)
        insert_at = (anchor + 1) if anchor is not None else len(out)
        block = [f"{indent}{key}: {_yaml_value(values[key])}" for key in missing]
        out = out[:insert_at] + block + out[insert_at:]
    return out


def _yaml_value(value: str) -> str:
    """空值写成 null；其余加引号，避免 http:// 之后被当成映射分隔。"""
    text = str(value).strip()
    if text == "":
        return "''"
    return f"'{text}'"


def _inject_bench_env(lines: list[str], bench_debug: str) -> list[str]:
    """把 BENCH_DEBUG 写进**评测节点**的 env。

    评测环境跑在 bench 节点 spawn 的 worker 里，写策略节点完全无效——
    这个坑让两轮诊断日志全空。
    """
    out: list[str] = []
    in_bench = False
    inserted = False
    for line in lines:
        if "path:" in line and BENCH_LAUNCHER in line:
            in_bench = True
        match = re.match(r"^(\s*)BENCH_DEBUG\s*:", line)
        if in_bench and match:
            out.append(f"{match.group(1)}BENCH_DEBUG: '{bench_debug}'")
            inserted = True
            continue
        out.append(line)
        if in_bench and not inserted:
            env_match = re.match(r"^(\s*)env:\s*$", line)
            if env_match:
                out.append(f"{env_match.group(1)}  BENCH_DEBUG: '{bench_debug}'")
                inserted = True
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="配置 dataflow 的策略/评测节点 env")
    parser.add_argument("path", help="dataflow.yaml（源文件，不是生成后的 full）")
    parser.add_argument(
        "--ref-runtime",
        default=os.environ.get("REKEP_REF_RUNTIME", "/data1/liuyi/rr/rekep_ref_runtime"),
        help="ReKep 参考实现目录（必须可写）；换机器时覆盖",
    )
    parser.add_argument(
        "--policy-launcher",
        default=POLICY_LAUNCHER,
        help="策略节点启动脚本（必须会设置 VLM 环境）",
    )
    parser.add_argument("--perception", default="scene_objects")
    parser.add_argument("--plan-source", default="vlm", choices=("vlm", "template"))
    parser.add_argument("--vlm-base-url", default="http://127.0.0.1:8010/v1")
    parser.add_argument("--vlm-model", default="qwen3-vl-4b")
    parser.add_argument("--vlm-api-key", default="dummy")
    parser.add_argument("--vlm-text-only", default="0")
    parser.add_argument("--plan-cache", default="", help="计划回放目录；空=关闭")
    parser.add_argument(
        "--orientation",
        default="current",
        choices=("current", "downward", "solver", "grasp_solver"),
    )
    parser.add_argument("--stage-frame-budget", default="0")
    parser.add_argument("--max-stages", default="0")
    parser.add_argument("--loop-plan", action="store_true")
    parser.add_argument("--scene-seed", default="0")
    parser.add_argument("--bench-debug", action="store_true")
    args = parser.parse_args()

    path = Path(args.path)
    values = {
        "REKEP_PLAN_SOURCE": args.plan_source,
        "REKEP_REF_RUNTIME": args.ref_runtime,
        "REKEP_PERCEPTION": args.perception,
        "REKEP_VLM_BASE_URL": args.vlm_base_url,
        "REKEP_VLM_MODEL": args.vlm_model,
        "REKEP_VLM_API_KEY": args.vlm_api_key,
        "REKEP_VLM_TEXT_ONLY": args.vlm_text_only,
        "REKEP_PLAN_CACHE": args.plan_cache,
        "REKEP_ORIENTATION_MODE": args.orientation,
        "REKEP_STAGE_FRAME_BUDGET": args.stage_frame_budget,
        "REKEP_MAX_STAGES": args.max_stages,
        "REKEP_LOOP_PLAN": "1" if args.loop_plan else "0",
        "REKEP_SCENE_SEED": args.scene_seed,
    }

    lines = path.read_text(encoding="utf-8").splitlines()
    lines = _rewrite_policy_env(lines, values, args.policy_launcher)
    lines = _inject_bench_env(lines, "1" if args.bench_debug else "0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import yaml

    yaml.safe_load(path.read_text(encoding="utf-8"))
    print(f"[ok] 已配置 {path}")
    for key in POLICY_KEYS:
        print(f"  {key} = {values[key]!r}")
    print(f"  BENCH_DEBUG = {'1' if args.bench_debug else '0'}（写入评测节点）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
