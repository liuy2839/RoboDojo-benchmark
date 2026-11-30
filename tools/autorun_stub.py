"""stub 版 autorun 入口：不建 Isaac，直接跑协议链路（用于两节点冒烟）。

用法：
    python -u tools/autorun_stub.py --config <abs>/stub_bench.yaml
环境变量：
    STUB_STEPS   每集步数（默认 20）
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg: str) -> None:
    print(f"[robodojo_stub] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoboDojo benchmark 节点（stub 环境）")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    from config import load_config
    from _core.node import run_node
    from stub_env import StubAdapter

    cfg = load_config(args.config)
    log(f"stub 模式：{cfg.summary() if hasattr(cfg, 'summary') else cfg.suite} "
        f"action_type={cfg.action_type} max_steps={cfg.max_steps}")

    steps = int(os.environ.get("STUB_STEPS", "20"))
    adapter = StubAdapter(cfg, steps=steps, log=log)
    return run_node(cfg, adapter, log=log)


if __name__ == "__main__":
    sys.exit(main())
