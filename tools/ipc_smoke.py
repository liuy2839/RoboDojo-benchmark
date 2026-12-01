"""离线验证 ``RemoteAdapter`` ↔ ``isaac_worker`` 的跨进程 IPC。

用法（父进程 = 要跑 bench_tool 的 py3.12；worker 可以是另一个 python）：

    # 1) 纯 IPC 验证（worker 用 StubAdapter，不建 Isaac）
    python -m tools.ipc_smoke --config <bench.yaml> --python <同一个解释器> --fake

    # 2) 真 Isaac（worker 用 RoboDojo env 的 py3.11）
    python -m tools.ipc_smoke --config <bench.yaml> --python <RoboDojo env>/bin/python

它会打印 hello 元信息、跑 reset + 若干 step、再 close，最后报告耗时。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RemoteAdapter / isaac_worker IPC 冒烟")
    parser.add_argument("--config", required=True)
    parser.add_argument("--python", default=sys.executable, help="worker 解释器")
    parser.add_argument("--fake", action="store_true", help="worker 用 StubAdapter")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args(argv)

    from adapters.remote_adapter import RemoteAdapter, WorkerTransport

    env_keys = (
        "ROBODOJO_ROOT", "VK_ICD_FILENAMES", "LD_LIBRARY_PATH", "OMNI_KIT_ACCEPT_EULA",
        "ACCEPT_EULA", "TMPDIR", "TEMP", "TMP", "CUDA_VISIBLE_DEVICES", "PATH", "HOME",
    )
    env = {k: v for k, v in os.environ.items() if k in env_keys}

    t0 = time.time()
    transport = WorkerTransport(
        python=args.python, config=args.config, env=env, fake=args.fake, log=print
    )
    adapter = RemoteAdapter(transport, log=print)
    print(f"[ipc] 连接完成 {time.time() - t0:.1f}s")

    meta = adapter.meta
    print(f"[ipc] hello: tasks={meta.get('num_tasks')} "
          f"actions={len(meta.get('action_component_names') or [])} "
          f"state_dim={meta.get('state_dim')} spaces={meta.get('accepted_action_spaces')}")

    t1 = time.time()
    obs = adapter.reset_episode(0, 0, 0, 1)
    print(f"[ipc] reset {time.time() - t1:.1f}s；"
          f"state={np.asarray(obs['state']).shape} images={ {k: v.shape for k, v in obs['images'].items()} } "
          f"instruction={obs.get('instruction')!r} step_lim={obs.get('step_lim')}")

    action_dim = len(adapter.action_component_names())

    def _hold_action(payload: dict) -> np.ndarray:
        """构造一个**合法**的"保持位姿"动作。

        ``ee`` 空间是每臂 7 维位姿 + 1 夹爪；全零动作的四元数不合法，
        官方 IK 会直接抛 ``Found zero norm quaternions``。这里从观测的
        ``*_ee_pose`` 里抄回当前位姿（28 维状态：左臂6+夹爪1+左端7+右臂6+夹爪1+右端7）。
        """
        action = np.zeros(action_dim, dtype=np.float64)
        if action_dim == 16 and np.asarray(payload.get("state")).size == 28:
            state = np.asarray(payload["state"], dtype=np.float64)
            action[0:7] = state[7:14]      # left_ee_pose (xyz + xyzw)
            action[8:15] = state[21:28]    # right_ee_pose
        return action

    current = obs
    for i in range(max(args.steps, 1)):
        t2 = time.time()
        outcome = adapter.step(_hold_action(current), chunk_end=True)
        payload = outcome.obs
        current = payload
        print(f"[ipc] step {i}: {time.time() - t2:.2f}s done={outcome.done} "
              f"success={outcome.success} reward={outcome.reward} "
              f"state={np.asarray(payload['state']).shape}")
        if outcome.done:
            break

    t3 = time.time()
    adapter.close()
    print(f"[ipc] close {time.time() - t3:.1f}s；总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
