"""Isaac 子进程（跑在 py3.11 的 RoboDojo env 里）——只负责"和仿真器打交道"。

为什么要单独一个进程：`bench_tool` 依赖的 `forge_tool==1.0.0` 用了 PEP 695 的
``type X = ...``，只有 py3.12 能 import；而 Isaac Sim 5.1 只有 py3.11 的 wheel。
把**进程边界落在 adapter 上**（adapter 是唯一需要仿真器的部分），就不用拆 dora 节点、
不用转发数据面消息。

用法（由 RemoteAdapter 拉起，不手工跑）：

    <RoboDojo env>/bin/python -m adapters.isaac_worker --config <bench.yaml> --socket /tmp/x.sock
    ... --fake     # 不建 Isaac，用 StubAdapter（本地/离线验证 IPC 用）

协议：一帧 = `_core.remote.encode(dict)`；请求 ``{"op": ..., ...}``，响应
``{"ok": true, "value": ...}`` 或 ``{"ok": false, "error": "..."}``。

支持的 op：

- ``hello``            元信息（动作名/观测名/维度/动作空间/reproducibility）
- ``reset_episode``    {task_id, init_state_id, run_index, episode_seed}
                       → {state, images, extras, instruction, step_lim}
- ``step``             {action: ndarray, chunk_end: bool}
                       → {state, images, extras, done, success, reward, metrics}
- ``close``            释放 env
- ``shutdown``         退出进程
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import traceback
from typing import Any

# 允许 `python -m adapters.isaac_worker` 与直接 `python adapters/isaac_worker.py`
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _core.remote import decode, encode  # noqa: E402


def _read_exact(conn: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = conn.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("对端关闭")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(conn: socket.socket) -> Any:
    head = _read_exact(conn, 4)
    (length,) = __import__("struct").unpack("<I", head)
    return decode(_read_exact(conn, length))


def _send_frame(conn: socket.socket, value: Any) -> None:
    frame = encode(value)
    conn.sendall(__import__("struct").pack("<I", len(frame)) + frame)


class Worker:
    def __init__(self, adapter: Any, log: Any) -> None:
        self.adapter = adapter
        self._log = log
        self._last_step_lim = 0

    # ---- 把 obs 转成"线上就绪"的形状（转换都留在 worker 里）----
    def _convert(self, obs: Any) -> dict[str, Any]:
        state = self.adapter.to_state(obs)
        return {
            "state": state,
            "images": dict(self.adapter.to_images(obs) or {}),
            "extras": dict(self.adapter.to_extras(obs) or {}),
        }

    def hello(self) -> dict[str, Any]:
        snap = getattr(self.adapter, "snapshot", None)
        num_tasks = int(self.adapter.num_tasks)
        return {
            "num_tasks": num_tasks,
            "num_init_states": [int(self.adapter.num_init_states(i)) for i in range(num_tasks)],
            "action_component_names": list(self.adapter.action_component_names()),
            "state_joint_names": list(self.adapter.state_joint_names()),
            "accepted_action_spaces": list(
                getattr(snap, "accepted_action_spaces", ()) or ()
            ),
            "action_type": getattr(snap, "action_type", None),
            "state_dim": len(self.adapter.state_joint_names()),
            "reproducibility": dict(self.adapter.reproducibility() or {}),
            "tasks": list(getattr(self.adapter, "tasks", []) or []),
        }

    def reset_episode(self, request: dict[str, Any]) -> dict[str, Any]:
        self._last_step_lim = 0
        obs = self.adapter.reset_episode(
            int(request["task_id"]),
            int(request["init_state_id"]),
            int(request.get("run_index", 0)),
            int(request.get("episode_seed", 0)),
        )
        payload = self._convert(obs)
        hook = getattr(self.adapter, "instruction_after_reset", None)
        payload["instruction"] = str(hook()) if callable(hook) else ""
        hook_lim = getattr(self.adapter, "episode_step_limit", None)
        payload["step_lim"] = int(hook_lim() or 0) if callable(hook_lim) else 0
        self._last_step_lim = payload["step_lim"]
        return payload

    def step(self, request: dict[str, Any]) -> dict[str, Any]:
        outcome = self.adapter.step(
            request["action"], chunk_end=bool(request.get("chunk_end", False))
        )
        payload = self._convert(outcome.obs)
        payload.update(
            {
                "done": bool(outcome.done),
                "success": bool(outcome.success),
                "reward": float(outcome.reward or 0.0),
                "metrics": dict(outcome.metrics or {}),
            }
        )
        return payload

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = str(request.get("op", ""))
        if op == "hello":
            return {"ok": True, "value": self.hello()}
        if op == "reset_episode":
            return {"ok": True, "value": self.reset_episode(request)}
        if op == "step":
            return {"ok": True, "value": self.step(request)}
        if op == "close":
            self.adapter.close()
            return {"ok": True, "value": None}
        if op == "shutdown":
            return {"ok": True, "value": "bye"}
        return {"ok": False, "error": f"未知 op: {op!r}"}


def _build_adapter(cfg_path: str, fake: bool, log: Any) -> Any:
    from config import load_config

    cfg = load_config(cfg_path)
    if fake:
        from tools.stub_env import StubAdapter

        log("fake 模式：用 StubAdapter（不建 Isaac）")
        return StubAdapter(cfg, steps=int(os.environ.get("STUB_STEPS", "20")), log=log)

    # 真 Isaac：AppLauncher 必须先于任何 isaaclab import
    import argparse as _argparse

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ.get("ROBODOJO_ROOT")
    if not dojo_root or not os.path.isdir(dojo_root):
        raise RuntimeError("必须设置 ROBODOJO_ROOT")
    # 官方 `src/eval_client` 依赖 `client_server`，它由 XPolicyLab 提供
    # （顶层包：XPolicyLab/client_server）。两处都要在 sys.path 上。
    policylab = os.path.join(dojo_root, "XPolicyLab")
    for path in (policylab, dojo_root):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(dojo_root)

    from isaaclab.app import AppLauncher

    parser = _argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    app_args = parser.parse_args([])
    app_args.headless = True
    app_args.device = f"cuda:{cfg.device_id}"
    app_args.enable_cameras = True
    app_args.kit_args = "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
    app = AppLauncher(app_args).app
    log(f"Isaac Sim 已启动（worker pid={os.getpid()}）")

    from adapters.robodojo_adapter import RoboDojoAdapter

    return RoboDojoAdapter(cfg, app, log=log)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isaac 子进程（数据面 worker）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(f"[isaac_worker] {msg}", flush=True)

    if os.path.exists(args.socket):
        os.unlink(args.socket)
    adapter = _build_adapter(args.config, args.fake, log)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    server.listen(1)
    log(f"监听 {args.socket}")

    worker = Worker(adapter, log)
    try:
        conn, _ = server.accept()
    except KeyboardInterrupt:
        server.close()
        return 0
    log("客户端已连接")
    try:
        while True:
            try:
                request = _recv_frame(conn)
            except (ConnectionError, OSError):
                break
            try:
                response = worker.handle(request)
            except Exception as exc:  # noqa: BLE001 - 把错误回给父进程，别静默死
                log(f"处理 {request.get('op')} 失败：{type(exc).__name__}: {exc}")
                log(traceback.format_exc())
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            _send_frame(conn, response)
            if request.get("op") == "shutdown":
                break
    finally:
        conn.close()
        server.close()
        try:
            if os.path.exists(args.socket):
                os.unlink(args.socket)
        except OSError:
            pass
    log("退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
