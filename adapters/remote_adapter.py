"""父进程侧（py3.12）：把 Isaac 子进程包装成 ``BenchmarkAdapter``。

进程边界就落在这一层——runner 看到的仍是普通 adapter，完全不知道 Isaac 在另一个
进程里。跨进程的只有 adapter 的 7 个方法；图像以裸字节走 Unix socket（不编码成
base64），每帧量与 dora 本来要传的相同。

用法::

    transport = WorkerTransport(
        python="/path/to/robodojo/env/bin/python",
        config="/abs/bench.yaml",
        env={"ROBODOJO_ROOT": ..., "VK_ICD_FILENAMES": ..., ...},
    )
    adapter = RemoteAdapter(transport)

    # 离线/无 Isaac 时用假 worker 验证 IPC：
    transport = WorkerTransport(python=sys.executable, config=..., fake=True)
"""

from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

from _core.adapter import StepOutcome, default_aggregate
from _core.remote import decode, encode

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RemoteError(RuntimeError):
    """子进程返回的 ``{"ok": false}``。"""


class _StaticSnapshot:
    """父进程侧的能力视图（握手校验需要这三项）。"""

    def __init__(self, meta: dict[str, Any]) -> None:
        self._meta = meta

    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        return tuple(self._meta.get("accepted_action_spaces") or ())

    @property
    def action_type(self) -> str | None:
        return self._meta.get("action_type")

    @property
    def state_dim(self) -> int:
        return int(self._meta.get("state_dim") or 0)

    def action_component_names(self, action_space: str | None = None) -> tuple[str, ...]:
        del action_space
        return tuple(self._meta.get("action_component_names") or ())

    def state_joint_names(self) -> tuple[str, ...]:
        return tuple(self._meta.get("state_joint_names") or ())


class WorkerTransport:
    """拉起子进程 + 帧收发。超时给足（Isaac 冷启动几十秒）。"""

    def __init__(
        self,
        *,
        python: str,
        config: str,
        env: dict[str, str] | None = None,
        socket_path: str | None = None,
        fake: bool = False,
        connect_timeout_s: float = 600.0,
        log: Callable[[str], None] = print,
    ) -> None:
        self.python = python
        self.config = config
        self.fake = fake
        self.socket_path = socket_path or f"/tmp/rr-isaac-{os.getpid()}-{int(time.time())}.sock"
        self._log = log
        self._conn: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._connect_timeout_s = connect_timeout_s
        self._env = dict(env or {})
        # 子进程的 stdout/stderr 单独落文件：Isaac 日志极吵，混进父进程输出会淹没报错
        self.worker_log_path = self.socket_path + ".log"
        self._log_file = None

    # ---------------------------------------------------------- 生命周期
    def start(self) -> None:
        cmd = [self.python, "-m", "adapters.isaac_worker", "--config", self.config,
               "--socket", self.socket_path]
        if self.fake:
            cmd.append("--fake")
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONPATH": _ROOT,
            "HF_HUB_OFFLINE": "1",
            **self._env,
        }
        self._log(f"拉起 Isaac worker：{self.python}（socket={self.socket_path}）")
        self._log(f"worker 日志：{self.worker_log_path}")
        self._log_file = open(self.worker_log_path, "wb")  # noqa: SIM115 - 生命周期与 transport 一致
        self._proc = subprocess.Popen(  # noqa: S603 - 命令是内部构造的
            cmd,
            cwd=_ROOT,
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=False,
        )
        deadline = time.monotonic() + self._connect_timeout_s
        while True:
            if self._proc.poll() is not None:
                raise RemoteError(
                    f"Isaac worker 提前退出（rc={self._proc.returncode}）；日志见 "
                    f"{self.worker_log_path}"
                )
            if os.path.exists(self.socket_path):
                try:
                    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    conn.connect(self.socket_path)
                    self._conn = conn
                    self._log("Isaac worker 已连接")
                    return
                except OSError:
                    pass
            if time.monotonic() > deadline:
                raise RemoteError(f"连不上 worker socket（{self._connect_timeout_s:.0f}s 超时）")
            time.sleep(0.5)

    def call(self, op: str, timeout_s: float = 1800.0, **kwargs: Any) -> Any:
        if self._conn is None:
            raise RemoteError("transport 未启动")
        request = {"op": op, **kwargs}
        frame = encode(request)
        self._conn.settimeout(timeout_s)
        self._conn.sendall(struct.pack("<I", len(frame)) + frame)
        head = self._read_exact(4)
        (length,) = struct.unpack("<I", head)
        response = decode(self._read_exact(length))
        if not response.get("ok"):
            raise RemoteError(str(response.get("error", "未知错误")))
        return response.get("value")

    def _read_exact(self, size: int) -> bytes:
        assert self._conn is not None
        buf = bytearray()
        while len(buf) < size:
            chunk = self._conn.recv(size - len(buf))
            if not chunk:
                raise RemoteError("worker 连接被关闭")
            buf.extend(chunk)
        return bytes(buf)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self.call("shutdown", timeout_s=30)
            except Exception:  # noqa: BLE001 - 收尾失败不影响退出
                pass
            try:
                self._conn.close()
            finally:
                self._conn = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError:
            pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None


class RemoteAdapter:
    """把 worker 的响应包装成 ``BenchmarkAdapter``。"""

    def __init__(self, transport: WorkerTransport, log: Callable[[str], None] = print) -> None:
        self._t = transport
        self._log = log
        self._last: dict[str, Any] = {}
        if getattr(self._t, "_conn", None) is None:
            self._t.start()
        self.meta: dict[str, Any] = self._t.call("hello")
        self._log(
            f"worker 能力：tasks={self.meta.get('num_tasks')} "
            f"actions={len(self.meta.get('action_component_names') or [])} "
            f"state_dim={self.meta.get('state_dim')} "
            f"spaces={self.meta.get('accepted_action_spaces')}"
        )

    # ---- 元信息 ----
    @property
    def snapshot(self) -> _StaticSnapshot:
        return _StaticSnapshot(self.meta)

    @property
    def tasks(self) -> list[str]:
        return list(self.meta.get("tasks") or [])

    @property
    def num_tasks(self) -> int:
        return int(self.meta.get("num_tasks") or 0)

    def num_init_states(self, task_id: int) -> int:
        counts = self.meta.get("num_init_states") or []
        if isinstance(counts, list) and 0 <= task_id < len(counts):
            return int(counts[task_id])
        return 1

    def task_language(self, task_id: int) -> str:
        del task_id
        return ""

    @property
    def accepted_action_spaces(self) -> tuple[str, ...]:
        return tuple(self.meta.get("accepted_action_spaces") or ())

    @property
    def state_dim(self) -> int:
        return int(self.meta.get("state_dim") or 0)

    def state_joint_names(self) -> list[str]:
        return list(self.meta.get("state_joint_names") or [])

    def action_component_names(self, action_space: str | None = None) -> list[str]:
        del action_space
        return list(self.meta.get("action_component_names") or [])

    def reproducibility(self) -> dict[str, Any]:
        return dict(self.meta.get("reproducibility") or {})

    # ---- 回合（跨进程）----
    def reset_episode(
        self, task_id: int, init_state_id: int, run_index: int, episode_seed: int
    ) -> dict[str, Any]:
        self._last = self._t.call(
            "reset_episode",
            task_id=int(task_id),
            init_state_id=int(init_state_id),
            run_index=int(run_index),
            episode_seed=int(episode_seed),
        )
        return self._last

    def step(self, action: np.ndarray, chunk_end: bool = False) -> StepOutcome:
        payload = self._t.call(
            "step", action=np.asarray(action, dtype=np.float64), chunk_end=bool(chunk_end)
        )
        self._last = payload
        return StepOutcome(
            obs=payload,
            reward=float(payload.get("reward") or 0.0),
            done=bool(payload.get("done")),
            success=bool(payload.get("success")),
            metrics=dict(payload.get("metrics") or {}),
        )

    # ---- 观测：已经由 worker 转换好，这里只取值（不再跨进程）----
    def to_state(self, obs: dict[str, Any]) -> np.ndarray | None:
        return obs.get("state")

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return dict(obs.get("images") or {})

    def to_extras(self, obs: dict[str, Any]) -> dict[str, Any]:
        return dict(obs.get("extras") or {})

    def instruction_after_reset(self) -> str | None:
        value = self._last.get("instruction")
        return str(value) if value else None

    def episode_step_limit(self) -> int:
        return int(self._last.get("step_lim") or 0)

    def aggregate(self, successes, total_episodes, episode_metrics):
        return default_aggregate(successes, total_episodes, episode_metrics)

    def close(self) -> None:
        try:
            self._t.call("close", timeout_s=120)
        except Exception as exc:  # noqa: BLE001
            self._log(f"worker close 失败：{exc}")
        finally:
            self._t.close()


__all__ = ["RemoteAdapter", "RemoteError", "WorkerTransport"]
