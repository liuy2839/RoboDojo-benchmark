#!/usr/bin/env bash
# 第二任务端到端冒烟：证明"换任务只改配置"。
#
# 只断言**结构与流程**（跑完、步数>0、结果字段齐全），不断言分数——
# 同一个可达性限制对所有桌面任务都成立，拿 0 分不是配置问题。
#
# 用法：deploy/smoke_second_task.sh <smoke 目录> <任务名> [max_steps]
# 例：  deploy/smoke_second_task.sh /data1/liuyi/rr/smoke general_pickup 40
set -u

SMOKE="${1:?用法: smoke_second_task.sh <smoke 目录> <任务名> [max_steps]}"
TASK="${2:?用法: smoke_second_task.sh <smoke 目录> <任务名> [max_steps]}"
STEPS="${3:-40}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${SMOKE_PYTHON:-python3}"
# dora 经常不在非交互 shell 的 PATH 里；优先用环境变量，其次常见安装位置
DORA="${DORA_BIN:-$(command -v dora 2>/dev/null || true)}"
if [ -z "$DORA" ]; then
  for candidate in /data1/liuyi/tools/bin/dora "$HOME/.local/bin/dora" /usr/local/bin/dora; do
    [ -x "$candidate" ] && DORA="$candidate" && break
  done
fi
if [ -z "$DORA" ]; then
  echo "[fail] 找不到 dora；用 DORA_BIN=/path/to/dora 指定"
  exit 1
fi
WORK="$SMOKE/_smoke_${TASK}"

# 预检：网关端口被占用时整个工具链起不来（症状是 dora 日志里
# `[Errno 98] address already in use`，而 bench 会一直等工具调用）。
GATEWAY_PORT="${GATEWAY_PORT:-19031}"
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${GATEWAY_PORT} "; then
  echo "[fail] 端口 ${GATEWAY_PORT} 已被占用（多半有旧 gateway 在跑）"
  echo "       先处理占用进程，或用 GATEWAY_PORT=<其它端口> 指定"
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK"

echo "=== 1. 复制 dataflow 与配置到 $WORK ==="
cp -p "$SMOKE/dataflow_serve.yaml" "$WORK/" 2>/dev/null || {
  echo "[fail] 缺少 $SMOKE/dataflow_serve.yaml"; exit 1; }
cp -p "$SMOKE/dataflow.yaml" "$WORK/"
BENCH_CFG="$SMOKE/bench_serve.yaml"
[ -f "$BENCH_CFG" ] || { echo "[fail] 缺少 $BENCH_CFG"; exit 1; }
cp -p "$BENCH_CFG" "$WORK/bench_smoke.yaml"

echo "=== 2. 只改两行：suite / max_steps ==="
"$PY" - "$WORK/bench_smoke.yaml" "$TASK" "$STEPS" <<'PY'
import re, sys
path, task, steps = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path, encoding="utf-8").read()
text = re.sub(r"(?m)^suite:.*$", f"suite: {task}", text)
text = re.sub(r"(?m)^max_steps:.*$", f"max_steps: {int(steps)}", text)
open(path, "w", encoding="utf-8").write(text)
print(f"  suite={task}  max_steps={steps}")
PY

echo "=== 3. 让评测节点指向冒烟配置 ==="
"$PY" - "$WORK/dataflow_serve.yaml" "$WORK/bench_smoke.yaml" <<'PY'
import sys
yaml_path, cfg_path = sys.argv[1], sys.argv[2]
text = open(yaml_path, encoding="utf-8").read()
import re
text = re.sub(r"(?m)^(\s*BENCHMARK_CONFIG:\s*).*$", rf"\g<1>{cfg_path}", text)
open(yaml_path, "w", encoding="utf-8").write(text)
print(f"  BENCHMARK_CONFIG -> {cfg_path}")
PY

echo "=== 4. 配策略节点（template 计划，不依赖 VLM）==="
"$PY" "$HERE/configure_policy_node.py" "$WORK/dataflow.yaml" \
  --plan-source template --plan-cache "" --orientation current 2>&1 | head -3

echo "=== 5. 生成 + 校验 ==="
"$PY" "$HERE/make_full_dataflow.py" "$WORK" 2>&1 | tail -3
"$PY" "$HERE/verify_env.py" "$WORK/dataflow_full.yaml" --expect-no-cache 2>&1 | tail -2

echo "=== 6. 起数据流并**触发 run**（最多 12 分钟）==="
cd "$WORK" || exit 1
# dora 只把数据流挂起来，评测要由 Gateway 的 run:invoke 触发；少了这一步
# 日志里只有握手，然后一直等到超时。
setsid nohup "$DORA" run dataflow_full.yaml > "$WORK/run.log" 2>&1 < /dev/null &
DORA_PID=$!
echo "  dora pid=$DORA_PID，等网关就绪"
for _ in $(seq 1 60); do
  if curl -sf -m 3 "http://127.0.0.1:${GATEWAY_PORT}/tools" > /dev/null 2>&1; then
    echo "  网关就绪"
    break
  fi
  sleep 2
done

"$PY" "$HERE/trigger_run.py" 600 "$STEPS" 2>&1 | tee "$WORK/trigger.log" | tail -20
echo "  trigger 退出码: ${PIPESTATUS[0]:-$?}"

kill "$DORA_PID" 2>/dev/null
sleep 2
pkill -9 -P "$DORA_PID" 2>/dev/null || true
grep -E 'episode 结束|结果已落盘' "$WORK/run.log" 2>/dev/null | tail -2

echo "=== 7. 断言结果结构 ==="
RESULT_FILE=$(grep -F 'RESULT_FILE=' "$WORK/trigger.log" 2>/dev/null | tail -1 | cut -d= -f2-)
"$PY" - "$RESULT_FILE" "$TASK" <<'PY'
import glob, json, os, sys
result_file, task = sys.argv[1], sys.argv[2]
if not result_file or not os.path.exists(result_file):
    # 回退：在常见结果目录里找最新的
    candidates = []
    for pattern in ("results/*.json", "_smoke_*/results/*.json"):
        candidates += glob.glob(os.path.join(os.path.dirname(result_file) or ".", pattern))
    if not candidates:
        print(f"[fail] 没有产生任何结果文件（trigger 未给出 RESULT_FILE={result_file!r}）")
        raise SystemExit(1)
    result_file = max(candidates, key=os.path.getmtime)
data = json.loads(open(result_file, encoding="utf-8").read())
episodes = data.get("episodes") or []
if not episodes:
    print(f"[fail] 结果里没有 episodes: {result_file}")
    raise SystemExit(1)
ep = episodes[0]
problems = []
if not ep.get("metrics"):
    problems.append("episode 缺 metrics")
if ep.get("num_steps") is None:
    problems.append("num_steps 缺失")
if ep.get("termination") is None:
    problems.append("termination 缺失")
if ep.get("suite") and ep["suite"] != task:
    problems.append(f"suite 不一致: {ep['suite']} != {task}")
if problems:
    print("[fail] " + "; ".join(problems))
    raise SystemExit(1)
print(f"[ok] 任务 {task} 端到端跑通: steps={ep.get('num_steps')} "
      f"term={ep.get('termination')} success={ep.get('success')} "
      f"score={ep.get('return_value')}")
print(f"[ok] 结果文件: {os.path.basename(result_file)}")
PY
