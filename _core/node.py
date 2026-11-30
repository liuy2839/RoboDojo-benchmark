"""autorun 入口：起来 → 握手 → 跑完配置里的批次 → 退出。

顺序是硬约束：

1. ``resolve_and_validate_plan`` 先 fail fast（越界 id 在建 Node 之前炸掉）
2. 发 ``describe``，等策略自报契约 → **启动期快检**（不建 Isaac，秒级拒绝）
3. 通过后才发 ``start`` 并推进第一集
4. 每集 reset 之后、首帧之前做**活终检**（env 已建，真实动作分量名）
"""

from __future__ import annotations

from typing import Any, Callable

from .config import BaseBenchmarkConfig, resolve_and_validate_plan
from .runner import BenchmarkRunner

# 空闲时 ``node.next`` 的周期：看门狗与握手重发都靠它驱动。
TICK_PERIOD_S = 0.2


def _is_timeout(event: Any) -> bool:
    """dora 把 ``next(timeout=)`` 的超时表达成 ERROR 事件，不是返回 None。

    照抄文档里的 ``if event is None`` 会让超时走进致命错误分支，把整批判失败。
    两种形态都要认。
    """
    if not isinstance(event, dict) or event.get("type") != "ERROR":
        return False
    return "timed out" in str(event.get("error", "")).lower()


def run_node(
    cfg: BaseBenchmarkConfig,
    adapter: Any,
    log: Callable[[str], None] = print,
) -> int:
    from dora import Node

    from handshake.client import HandshakeClient, HandshakeFailed

    resolve_and_validate_plan(cfg, adapter)

    node = Node()
    handshake = HandshakeClient(node, cfg, log)
    runner = BenchmarkRunner(node, cfg, adapter, log=log)

    # handshake=optional 时不等 describe：对端是标准 policy 节点（没有 describe 能力，
    # 例如 operator-lerobot-runner）。安全性由 runner.on_action 的**首帧动作分量名校验**兜底。
    handshake_mode = str(getattr(cfg, "handshake_mode", "required")).lower()
    need_handshake = handshake_mode == "required"
    if need_handshake:
        runner.pre_episode_hook = lambda: handshake.validate_against(
            adapter, level="回合启动（活推导）"
        )
    else:
        log(
            "handshake=optional：不等 describe，改由首帧动作分量名校验"
            "（拿不到 weight_id，结果里 policy 身份为 null）"
        )

    log(
        f"benchmark={cfg.benchmark} suite={cfg.suite} tasks={cfg.task_ids} "
        f"init_states={len(cfg.init_state_ids)} num_runs={cfg.num_runs} "
        f"seed={cfg.seed} → {len(runner.plan)} episodes"
    )

    started = False
    rc = 0
    try:
        handshake.start()
        while True:
            event = node.next(timeout=TICK_PERIOD_S)
            if _is_timeout(event):
                event = None

            if event is not None:
                etype = event.get("type")
                if etype == "STOP":
                    log("收到 dora STOP")
                    runner.finish("cancelled")
                    break
                if etype == "ERROR":
                    log(f"dora error：{event.get('error')}")
                    runner.finish("failed")
                    rc = 1
                    break
                if etype == "INPUT":
                    input_id = event.get("id")
                    value = event.get("value")
                    try:
                        if input_id == "action":
                            runner.on_action(value)
                        elif input_id == "policy_command_status":
                            if not handshake.on_status(value):
                                runner.on_policy_status(value)
                        # 其它输入（tick 之类）只当心跳
                    except HandshakeFailed:
                        raise
                    except Exception as exc:  # noqa: BLE001 - 单条消息不该打死整批
                        log(f"处理 {input_id} 失败：{type(exc).__name__}: {exc}")

            if not started:
                if not need_handshake:
                    runner.policy_command("start")
                    runner.advance()
                    started = True
                elif handshake.report is not None:
                    # 启动期快检：静态表，不建 Isaac
                    handshake.validate_against(adapter.snapshot, level="启动期快检")
                    runner.policy_command("start")
                    runner.advance()
                    started = True
                else:
                    handshake.tick()
            runner.check_watchdog()
            if runner.finished:
                break
    except HandshakeFailed as exc:
        log(f"握手失败：{exc}")
        if started:
            runner.fail_current("handshake_live_mismatch", str(exc), fatal=True)
        else:
            runner.failure_summary = f"握手失败：{exc}"
            runner.finish("failed")
        rc = 1
    finally:
        runner.finish("cancelled")

    return rc


__all__ = ["TICK_PERIOD_S", "run_node"]
