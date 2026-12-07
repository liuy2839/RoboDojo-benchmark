#!/usr/bin/env bash
# 本仓库的自检：纯逻辑单测 + （可选）dataflow 静态校验。
#
# 用法：
#   scripts/check.sh                      # 只跑单测
#   scripts/check.sh <dataflow_full.yaml> # 单测 + deploy/verify_env.py 校验
#
# 为什么把两者放一起：单元测试保证代码逻辑，verify_env 保证部署配置；
# 它们都会在"看起来能跑但结果是错"的情况下失败，适合当提交前门禁。
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${CHECK_PYTHON:-python3}"
STATUS=0

echo "=== 单元测试 ==="
if "$PY" -m pytest -q -p no:cacheprovider "$REPO/tests" "$REPO/bench_tool/tests"; then
  echo "[ok] 单元测试通过"
else
  echo "[fail] 单元测试失败"
  STATUS=1
fi

if [ "$#" -ge 1 ]; then
  echo
  echo "=== dataflow 静态校验 ==="
  if "$PY" "$REPO/deploy/verify_env.py" "$1" --expect-no-cache; then
    echo "[ok] dataflow 校验通过"
  else
    echo "[fail] dataflow 校验失败"
    STATUS=1
  fi
fi

exit "$STATUS"
