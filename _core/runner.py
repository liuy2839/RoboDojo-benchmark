"""批次调度核心（不含事件循环）。通用逻辑，**不认识 RoboDojo**。

时序契约：观测驱动 1:1 锁步。发布一次观测 → 等一个 ``action`` → step → 再发布。
策略内部的 action chunk 由它自己排队，本节点按 1:1 消费；``awaiting_action``
为 False 时到达的多余 action 直接丢弃并计数。

回合边界（RoboDojo 口径，与旧仓逐字对齐）::

    reset_scene →（等 policy_command_status: status=done / 超时兜底）
      → adapter.reset_episode() → set_instruction(环境生成的指令) → 首帧

- **reset 必须先于首帧**：策略端 ``policy_command`` 和观测是两条 dora 边，顺序无
  保证；不等回执就会让策略拿旧缓存跑新回合。回执就是标准消息
  ``PolicyCommandStatus(command="reset_scene", status="done")``——旧仓的自定义
  ``reset_ack`` 在这里被标准消息替代。
- **指令在 reset 之后发**：RoboDojo 的指令是环境按当前场景生成的
  （``adapter.instruction_after_reset()``），不是 benchmark 侧预先已知的。

失败分级（旧仓口径）：动作级错误（非法动作/step 异常）→ 本集 failed，批次继续；
策略已死级（握手活校验失败 / 看门狗放弃 / 策略上报 error）→ 批次立即收尾。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Callable

import numpy as np
import pyarrow as pa

from .config import BaseBenchmarkConfig, derive_episode_seed
from .result import BenchmarkResult, EpisodeRecord

# chunk 末动作的 effort 整条填这个值。RoboDojo 的 is_episode_end() 有副作用，
# 官方每个 chunk 在"末动作之后、下一帧观测之前"多查一次；哨兵让评测端补上。
CHUNK_END_SENTINEL = 1.0
# 动作-到位跟踪样本上限（每集）
TRACK_SAMPLES = 30
# 判定"物体真的动过"的位移门限（米）：低于它只算抖动/接触
OBJECT_MOVED_THRESHOLD_M = 0.02
# 抬升超过这个高度才算"真的被抓起"（推着走时高度基本不变）
OBJECT_LIFT_THRESHOLD_M = 0.05


def object_travel(
    start: dict[str, list[float]], end: dict[str, list[float]]
) -> dict[str, float]:
    """逐物体位移（米）；只算首末都出现过的物体。"""
    travel: dict[str, float] = {}
    for name, first in start.items():
        last = end.get(name)
        if last is None:
            continue
        travel[name] = float(
            np.linalg.norm(np.asarray(last, dtype=float) - np.asarray(first, dtype=float))
        )
    return travel

# 策略已死级错误：命中即收批，不再开下一集
_FATAL_CODES = frozenset(
    {"policy_failed", "policy_timeout", "handshake_live_mismatch", "env_error"}
)


class BenchmarkRunner:
    def __init__(
        self,
        node: Any,
        cfg: BaseBenchmarkConfig,
        adapter: Any,
        log: Callable[[str], None] = print,
        *,
        result_tag: str | None = None,
        close_adapter_on_finish: bool = True,
    ) -> None:
        self.node = node
        self.cfg = cfg
        self.adapter = adapter
        self._log = log
        self.result_tag = result_tag
        self.close_adapter_on_finish = close_adapter_on_finish
        self.plan = cfg.episode_plan()
        self.result = BenchmarkResult(
            benchmark=cfg.benchmark,
            suite=cfg.suite,
            max_steps=cfg.max_steps,
            total_episodes=len(self.plan),
            reproducibility=self._reproducibility(),
        )
        self.plan_index = -1
        self.started_at = time.time()

        # 当前回合
        self._ep: dict[str, Any] | None = None
        self._steps = 0
        self._latencies: list[float] = []
        self._obs_seq = 0

        # 锁步与超时
        self.awaiting_action = False
        self._obs_sent_at: float | None = None
        self._wait_started_at: float | None = None
        self._republishes = 0

        # 步数预算：min(cfg.max_steps, env.step_lim)。config 是**上限**，
        # 环境自己的 horizon 才是物理口径（RoboDojo 每任务不同，build_tower=1050）。
        # 触达预算时本集记 timed_out（算失败），与 benchmark-plan 5.3 一致。
        self._step_budget: int | None = None
        self._env_step_lim: int | None = None

        # reset 回执
        self._awaiting_reset: str | None = None
        self._reset_deadline = 0.0

        # 诊断（进结果 JSON 的 protocol 字段）
        self._dropped_actions = 0
        self._reset_timeouts = 0
        self._chunk_end_calls = 0
        self._chunk_end_from_policy = 0
        self._chunk_end_from_config = 0
        self._request_seq = 0
        # 末端轨迹（诊断用，进 episode.metrics）
        self._ee_start: np.ndarray | None = None
        self._ee_end: np.ndarray | None = None
        # 物体位移（诊断物理抓取是否真的发生）
        self._objects_start: dict[str, list[float]] | None = None
        self._objects_end: dict[str, list[float]] | None = None
        self._object_max_lift: dict[str, float] = {}
        # 夹爪分量采样（判断闭合指令有没有真的发出来）
        self._gripper_samples: list[float] = []
        # 动作跟踪样本（cmd vs achieved，判断 ee 动作语义）
        self._track_pairs: list[dict[str, Any]] = []
        self._track_last_achieved: np.ndarray | None = None

        # chunk 末补查口径：策略哨兵优先，其次按配置的 chunk_size 数
        self._chunk_size = max(int(getattr(cfg, "chunk_size", 0) or 0), 0)
        self._actions_in_chunk = 0

        self.stop_requested = False
        self.stop_reason: str | None = None
        self.failure_summary: str | None = None
        self.finished = False
        self.result_path: str | None = None

        # 回合启动前的钩子（serve/autorun 注入"握手活校验"）。
        # 抛异常 = 本批失败；_core 不认识钩子里的具体协议。
        self.pre_episode_hook: Callable[[], None] | None = None

        # 逐相机录像（cfg.record_dir 非空才启用；缺 cv2 时自行降级并打日志）
        self._recorder: Any | None = None

    # ------------------------------------------------------------ 小工具
    def _now(self) -> float:
        return time.monotonic()

    def _reproducibility(self) -> dict[str, Any]:
        hook = getattr(self.adapter, "reproducibility", None)
        try:
            return dict(hook()) if callable(hook) else {}
        except Exception as exc:  # noqa: BLE001 - 口径拿不到不该挡住评测
            self._log(f"adapter.reproducibility() 失败：{exc}")
            return {}

    def _send(self, channel: str, payload: Any) -> None:
        self.node.send_output(channel, payload)

    def _send_text(self, channel: str, text: str) -> None:
        self._send(channel, pa.array([text]))

    def _send_json(self, channel: str, payload: dict[str, Any]) -> None:
        self._send_text(channel, json.dumps(payload, ensure_ascii=False))

    # ------------------------------------------------------------ 命令
    def policy_command(self, command: str, inputs: dict[str, Any] | None = None) -> str:
        """发一条 ``PolicyCommand``，返回 ``request_id``（供匹配回执）。"""
        from forge_msgs import PolicyCommand

        self._request_seq += 1
        request_id = f"b{self._request_seq:04d}-{uuid.uuid4().hex[:6]}"
        message = PolicyCommand.from_inputs(
            policy_id=self.cfg.policy_id,
            command=command,
            inputs=inputs or {},
            request_id=request_id,
        )
        self._send("policy_command", message.to_arrow())
        return request_id

    # ------------------------------------------------------------ 观测
    def _track_ee(self, state: np.ndarray, names: list[str]) -> None:
        """记录首/末末端位置（诊断"机器人到底动没动"）。取 ``left_ee_pose.0..2``。"""
        try:
            idx = [names.index(f"left_ee_pose.{i}") for i in range(3)]
        except ValueError:
            return
        pose = np.asarray(state, dtype=np.float64)[idx]
        if self._ee_start is None:
            self._ee_start = pose.copy()
        self._ee_end = pose.copy()

    def _track_objects(self, objects: Any) -> None:
        """记录场景物体首/末位置：判断物理上是否真的被抓起（命令回执不算）。

        ``scene_objects`` 每项形如 ``{"name": str, "position": [x, y, z], ...}``，
        是世界系真值位姿——物体位移 > 几厘米就说明夹爪真的带起来了。
        """
        if not isinstance(objects, list) or not objects:
            return
        positions: dict[str, list[float]] = {}
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            pos = obj.get("position")
            if not name or not pos:
                continue
            try:
                positions[str(name)] = [float(x) for x in list(pos)[:3]]
            except (TypeError, ValueError):
                continue
        if not positions:
            return
        if self._objects_start is None:
            self._objects_start = positions
            self._object_max_lift = {name: 0.0 for name in positions}
        self._objects_end = positions
        # 逐帧记录抬升峰值：物体被抓起又放下时，末位置看着没变，抬升能抓到过程
        for name, pos in positions.items():
            base = (self._objects_start or {}).get(name)
            if base is None:
                continue
            lift = float(pos[2]) - float(base[2])
            if lift > self._object_max_lift.get(name, 0.0):
                self._object_max_lift[name] = lift

    def _publish_obs(self, obs: dict[str, Any]) -> None:
        from forge_msgs import Image, JointState

        if self._ep is None:
            raise RuntimeError("没有当前回合，不能发观测")

        state = self.adapter.to_state(obs)
        if state is not None:
            names = self.adapter.state_joint_names()
            self._track_ee(np.asarray(state, dtype=np.float64), list(names))
            self._send(
                "proprio_state",
                JointState.from_np(np.asarray(state, dtype=np.float64), list(names), "position").to_arrow(),
            )

        images = self.adapter.to_images(obs)
        for channel, frame in images.items():
            self._send(channel, Image.from_numpy(np.ascontiguousarray(frame), "rgb8").to_arrow())
        if self._recorder is not None:
            self._recorder.add(images)

        extras = getattr(self.adapter, "to_extras", None)
        if callable(extras):
            payloads = extras(obs) or {}
            self._track_objects(payloads.get("scene_objects"))
            for channel, payload in payloads.items():
                if isinstance(payload, np.ndarray):
                    encoding = "32FC1" if payload.dtype == np.float32 else "16UC1"
                    self._send(channel, Image.from_numpy(payload, encoding).to_arrow())
                else:
                    self._send_json(channel, payload)

        # 观测序号与首帧同拍（同一条 send 序列，dora 单发送端保序）。
        # 跨回合动作污染靠它 + action_meta 判定；这里只负责把身份发出去。
        self._send_json(
            "obs_meta",
            {
                "episode_id": self._ep["episode_id"],
                "episode_index": self.plan_index,
                "seq": self._obs_seq,
                "task_id": self._ep["task_id"],
                "init_state_id": self._ep["init_state_id"],
            },
        )

        self.awaiting_action = True
        self._obs_sent_at = self._now()
        self._wait_started_at = self._obs_sent_at
        self._obs_seq += 1

    # ------------------------------------------------------------ 回合推进
    def advance(self) -> None:
        """推进到下一集；**任何异常都收敛成批次失败**，绝不冲出事件循环。"""
        try:
            if not self.start_next_episode():
                self.finish("stopped" if self.stop_requested else "succeeded")
        except Exception as exc:  # noqa: BLE001
            self.fail_current("advance_error", f"{type(exc).__name__}: {exc}", fatal=True)

    def start_next_episode(self) -> bool:
        """取下一集，发 ``reset_scene`` 并进入等回执状态。返回 False 表示批次结束。"""
        if self.finished:
            return False
        if self.stop_requested:
            return False

        self.plan_index += 1
        if self.plan_index >= len(self.plan):
            return False

        task_id, init_state_id, run_index = self.plan[self.plan_index]
        episode_seed = derive_episode_seed(self.cfg.seed, task_id, init_state_id, run_index)
        self._ep = {
            "episode_id": f"ep{self.plan_index:04d}-t{task_id}-i{init_state_id}-r{run_index}",
            "task_id": task_id,
            "init_state_id": init_state_id,
            "run_index": run_index,
            "episode_seed": episode_seed,
            "task_description": "",
        }
        self._steps = 0
        self._latencies = []
        self._obs_seq = 0
        self._republishes = 0
        self._actions_in_chunk = 0
        # 诊断量按集清零（多集批次里不能串）
        self._ee_start = None
        self._ee_end = None
        self._objects_start = None
        self._objects_end = None
        self._object_max_lift = {}
        self._gripper_samples = []
        self.awaiting_action = False

        self._log(
            f"[{self.plan_index + 1}/{len(self.plan)}] episode "
            f"{self._ep['episode_id']} (seed={episode_seed}) → reset_scene"
        )
        self._awaiting_reset = self.policy_command("reset_scene")
        self._reset_deadline = self._now() + float(
            getattr(self.cfg, "reset_ack_timeout_s", 5.0) or 0.0
        )
        return True

    def _complete_reset(self, *, timed_out: bool = False) -> None:
        """reset 回执到齐（或超时兜底）后：重置环境 → 下发指令 → 发首帧。"""
        if self._ep is None or self._awaiting_reset is None:
            return
        self._awaiting_reset = None
        if timed_out:
            self._reset_timeouts += 1
            self._log("等 reset 回执超时，按旧协议兜底继续（可能拿到稍旧的状态）")

        task_id = self._ep["task_id"]
        episode = self._ep
        obs = self.adapter.reset_episode(
            task_id,
            episode["init_state_id"],
            episode["run_index"],
            episode["episode_seed"],
        )

        # 回合启动时的"活终检"（握手第二级）：env 已建，用真实动作分量名再校一次。
        # 由 node/serve 循环注入；_core 不知道握手的存在。
        if self.pre_episode_hook is not None:
            try:
                self.pre_episode_hook()
            except Exception as exc:  # noqa: BLE001
                # 钩子失败 = 策略已死级：必须收批，否则这一集会停在"已 reset 但没发首帧"
                # 的半启动状态，看门狗也救不回来（awaiting_action 还是 False）。
                self.fail_current(
                    "handshake_live_mismatch", f"{type(exc).__name__}: {exc}", fatal=True
                )
                return

        episode["task_description"] = self._task_description(task_id, obs)

        instruction = None
        hook = getattr(self.adapter, "instruction_after_reset", None)
        if callable(hook):
            instruction = hook()
        if not instruction:
            instruction = self.adapter.task_language(task_id)
        if self.cfg.send_instruction and instruction:
            self.policy_command("set_instruction", {"instruction": instruction})
        episode["instruction"] = instruction or ""

        self._open_recorder()
        self._step_budget = self._compute_step_budget()
        self._publish_obs(obs)

    def _task_description(self, task_id: int, obs: dict[str, Any]) -> str:
        hook = getattr(self.adapter, "instruction_after_reset", None)
        env_instruction = hook() if callable(hook) else None
        if env_instruction:
            return str(env_instruction)
        try:
            return str(self.adapter.task_language(task_id) or "")
        except Exception:  # noqa: BLE001
            return ""

    # ------------------------------------------------------------ 入站事件
    def _track_gripper(self, names: list[str], positions: np.ndarray) -> None:
        """记录夹爪分量（``*_ee_joint_state.*``）——判断夹爪到底闭没闭。

        逐帧动作里夹爪是独立分量（ee 空间下每臂 1 维）。**必须分别记录**：
        ``hold_uncontrolled`` 会把不控制的那条臂的夹爪保持在张开值（1.0），
        取 ``max`` 会让"另一只手张着"掩盖"这只手闭了"。
        """
        idx = [i for i, name in enumerate(names) if "ee_joint_state" in name]
        if not idx:
            return
        self._gripper_samples.append([float(positions[i]) for i in idx])

    def _track_action_tracking(
        self, cmd: np.ndarray, names: list[str], outcome: Any
    ) -> None:
        """对比"下发的末端目标"与"下一步的实际末端"，判断环境怎么解释 ee 动作。

        三种可能的语义，误差形态不同：

        * 绝对（世界/基座系）：``achieved ≈ cmd``；
        * 增量：``achieved ≈ achieved_prev + cmd``；
        * 其它/不可达：都不接近，或误差随步数漂移。

        只统计前 ``TRACK_SAMPLES`` 步，避免结果文件膨胀。
        """
        if len(self._track_pairs) >= TRACK_SAMPLES:
            return
        try:
            idx = [names.index(f"left_ee_pose.{i}") for i in range(3)]
        except ValueError:
            return
        # **不要用 adapter.to_state() 再按动作名索引**：动作名索引落在拍平状态向量
        # 的前几位（关节角），指标会变成假的。环境侧已经把原始 left_ee_pose 放进
        # metrics["ee_pose"]。
        raw = (getattr(outcome, "metrics", None) or {}).get("ee_pose")
        if raw is None:
            return
        achieved = np.asarray(raw, dtype=np.float64)[:3]
        commanded = np.asarray(cmd, dtype=np.float64)[idx]
        previous = self._track_last_achieved
        self._track_last_achieved = achieved.copy()
        self._track_pairs.append(
            {
                "cmd": [round(float(v), 4) for v in commanded],
                "achieved": [round(float(v), 4) for v in achieved],
                "prev": [round(float(v), 4) for v in previous] if previous is not None else None,
            }
        )

    def on_action(self, value: Any) -> None:
        """收到策略动作。异回合/多余动作机械丢弃并计数。"""
        from forge_msgs import JointCommand

        if self.finished or self._ep is None:
            self._dropped_actions += 1
            return
        if not self.awaiting_action:
            # 策略 tick 通常快于我们步进；这些动作属于"多发的"，丢弃是设计。
            self._dropped_actions += 1
            return

        command = JointCommand.from_arrow(value)
        expected = list(self.adapter.action_component_names())
        names = list(command.name)
        if names and names != expected:
            self.fail_current(
                "invalid_action",
                "动作分量名与环境不一致：\n"
                f"  环境={expected}\n  实得={names}",
            )
            return

        positions = np.asarray(list(command.position), dtype=np.float64).reshape(-1)
        if positions.size != len(expected):
            self.fail_current(
                "invalid_action", f"动作维度应为 {len(expected)}，收到 {positions.size}"
            )
            return
        if not np.all(np.isfinite(positions)):
            self.fail_current("invalid_action", "动作含非有限值")
            return

        self._track_gripper(expected, positions)

        chunk_end, chunk_source = self._resolve_chunk_end(
            list(command.effort), len(expected)
        )
        if chunk_end:
            self._chunk_end_calls += 1
            if chunk_source == "policy":
                self._chunk_end_from_policy += 1
            else:
                self._chunk_end_from_config += 1

        if self._obs_sent_at is not None:
            self._latencies.append((self._now() - self._obs_sent_at) * 1000.0)
        self.awaiting_action = False

        try:
            outcome = self.adapter.step(positions, chunk_end=chunk_end)
        except Exception as exc:  # noqa: BLE001 - 单步失败不该打死整批
            self.fail_current("step_error", f"{type(exc).__name__}: {exc}")
            return

        self._steps += 1
        self._track_action_tracking(positions, expected, outcome)

        if outcome.next_instruction:
            self.policy_command("set_instruction", {"instruction": outcome.next_instruction})

        if outcome.done:
            self._record_episode(outcome)
            self.advance()
            return

        # 触达步数预算：本集记 timed_out（算失败），批次继续
        if self._step_budget and self._steps >= self._step_budget:
            self._log(
                f"  触及步数预算 {self._step_budget}"
                f"（env_step_lim={self._env_step_lim}）→ timed_out"
            )
            self._record_episode(outcome, termination="timed_out", success=False)
            self.advance()
            return

        self._publish_obs(outcome.obs)

    def _resolve_chunk_end(self, effort: list[float], expected_dim: int) -> tuple[bool, str]:
        """判定本动作是否 chunk 末。**策略哨兵优先，其次按 ``chunk_size`` 数。**

        返回 ``(是否 chunk 末, 来源)``，来源 ∈ {"policy", "config", ""}。
        两个来源分开计数进结果，方便对齐成绩口径。
        """
        self._actions_in_chunk += 1
        if self._is_chunk_end(effort, expected_dim):
            return True, "policy"
        if self._chunk_size > 0 and self._actions_in_chunk % self._chunk_size == 0:
            return True, "config"
        return False, ""

    @staticmethod
    def _is_chunk_end(effort: list[float], expected_dim: int) -> bool:
        """chunk 末哨兵：effort 整条等于 ``CHUNK_END_SENTINEL``。"""
        if len(effort) != expected_dim or not effort:
            return False
        return all(abs(float(v) - CHUNK_END_SENTINEL) < 1e-9 for v in effort)

    def on_policy_status(self, value: Any) -> None:
        """收 ``policy_command_status``：reset 回执 / 策略失败上报。"""
        from forge_msgs import PolicyCommandStatus

        try:
            status = PolicyCommandStatus.from_arrow(value)
        except Exception as exc:  # noqa: BLE001
            self._log(f"无法解析 policy_command_status：{exc}")
            return

        if status.status == "error":
            # 策略已死级：立即收批，不再继续
            self.fail_current(
                "policy_failed",
                f"{status.command}: {status.message}" or "策略上报 error",
                fatal=True,
            )
            return

        if (
            status.command == "reset_scene"
            and self._awaiting_reset is not None
            and status.request_id == self._awaiting_reset
        ):
            self._complete_reset()
            return

        if status.status in ("rejected",) and status.command in ("start", "reset_scene"):
            self.fail_current(
                "policy_rejected",
                f"{status.command} 被拒绝：{status.message}",
                fatal=True,
            )

    def _compute_step_budget(self) -> int:
        """``min(cfg.max_steps, env.step_lim)``；env 拿不到就用配置值。

        RoboDojo 的 horizon 是每任务的 ``step_lim``（build_tower=1050），配置的
        ``max_steps`` 是"这次最多跑多少"的上限——两者取小才是实际预算。
        """
        cfg_max = max(int(self.cfg.max_steps), 1)
        env_lim = 0
        hook = getattr(self.adapter, "episode_step_limit", None)
        if callable(hook):
            try:
                env_lim = int(hook() or 0)
            except Exception as exc:  # noqa: BLE001 - 拿不到就用配置值
                self._log(f"读取 env step_lim 失败，按 max_steps={cfg_max} 计：{exc}")
        self._env_step_lim = env_lim or None
        budget = min(cfg_max, env_lim) if env_lim and env_lim > 0 else cfg_max
        self._log(
            f"步数预算 = {budget}（max_steps={cfg_max}, env_step_lim={self._env_step_lim}）"
        )
        return budget

    # ------------------------------------------------------------ 录像
    def _open_recorder(self) -> None:
        """每回合一个目录（``<record_dir>/<episode_id>/``），每相机一个 mp4。"""
        self._close_recorder(keep=False)
        record_dir = getattr(self.cfg, "record_dir", None)
        if not record_dir or self._ep is None:
            return
        try:
            from adapters.episode_recorder import PerCameraRecorder
        except Exception as exc:  # noqa: BLE001 - 录像不该挡住评测
            self._log(f"录像模块不可用，已关闭：{type(exc).__name__}: {exc}")
            return
        self._recorder = PerCameraRecorder(
            os.path.join(str(record_dir), self._ep["episode_id"]),
            fps=float(getattr(self.cfg, "record_fps", 30.0) or 30.0),
            log=self._log,
        )

    def _close_recorder(self, *, keep: bool) -> dict[str, str]:
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return {}
        try:
            return recorder.save() if keep else {}
        except Exception as exc:  # noqa: BLE001
            self._log(f"录像落盘失败：{type(exc).__name__}: {exc}")
            return {}
        finally:
            try:
                recorder.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ 收尾
    def _record_episode(
        self,
        outcome: Any,
        *,
        termination: str | None = None,
        success: bool | None = None,
    ) -> None:
        if self._ep is None:
            return
        success_flag = bool(outcome.success) if success is None else bool(success)
        term = termination or ("success" if success_flag else "failed")
        videos = self._close_recorder(keep=True)
        metrics = dict(outcome.metrics or {})
        # 步数三值（旧仓口径）：配置上限 / 环境 horizon / 实际生效预算
        metrics.setdefault("max_steps_requested", int(self.cfg.max_steps))
        if self._env_step_lim:
            metrics.setdefault("env_step_lim", int(self._env_step_lim))
        if self._step_budget:
            metrics.setdefault("effective_max_steps", int(self._step_budget))
        # 末端位移：区分"策略没出动作"与"动作发了但机械臂没动/没到位"
        if self._ee_start is not None and self._ee_end is not None:
            delta = np.asarray(self._ee_end, dtype=float) - np.asarray(self._ee_start, dtype=float)
            metrics.setdefault("ee_start", np.asarray(self._ee_start).tolist())
            metrics.setdefault("ee_end", np.asarray(self._ee_end).tolist())
            metrics.setdefault("ee_travel_m", float(np.linalg.norm(delta)))
        # 动作-到位跟踪：判断环境把 ee 动作当"绝对位姿"还是"增量"
        if self._track_pairs:
            cmd = np.asarray([p["cmd"] for p in self._track_pairs], dtype=float)
            ach = np.asarray([p["achieved"] for p in self._track_pairs], dtype=float)
            track: dict[str, Any] = {
                "n": int(cmd.shape[0]),
                "mean_abs_err": float(np.mean(np.linalg.norm(ach - cmd, axis=1))),
                "mean_offset": [round(float(v), 4) for v in np.mean(ach - cmd, axis=0)],
                "samples": self._track_pairs[:8],
            }
            with_prev = [p for p in self._track_pairs if p.get("prev") is not None]
            if with_prev:
                prev = np.asarray([p["prev"] for p in with_prev], dtype=float)
                cmd2 = np.asarray([p["cmd"] for p in with_prev], dtype=float)
                ach2 = np.asarray([p["achieved"] for p in with_prev], dtype=float)
                delta = ach2 - prev
                track["delta_vs_abs_err"] = float(
                    np.mean(np.linalg.norm(delta - cmd2, axis=1))
                )
                track["delta_vs_delta_err"] = float(
                    np.mean(np.linalg.norm(delta - (cmd2 - prev), axis=1))
                )
            metrics.setdefault("action_track", track)
        if self._gripper_samples:
            samples = np.asarray(self._gripper_samples, dtype=float)  # (N, arms)
            metrics.setdefault("gripper_min", float(samples.min()))
            metrics.setdefault("gripper_max", float(samples.max()))
            metrics.setdefault(
                "gripper_any_closed_fraction", float(np.mean(samples.min(axis=1) < 0.5))
            )
            metrics.setdefault(
                "gripper_all_closed_fraction", float(np.mean(samples.max(axis=1) < 0.5))
            )
            metrics.setdefault("gripper_final", [float(v) for v in samples[-1]])
            metrics.setdefault("gripper_samples", int(samples.shape[0]))
        if self._objects_start and self._objects_end:
            travel = object_travel(self._objects_start, self._objects_end)
            if travel:
                metrics.setdefault("object_travel_m", travel)
                metrics.setdefault("max_object_travel_m", max(travel.values()))
                metrics.setdefault(
                    "objects_moved",
                    sorted(name for name, dist in travel.items() if dist >= OBJECT_MOVED_THRESHOLD_M),
                )
                # **区分"真抓取"与"推着走"**：水平位移大不代表抓起来了。
                # 抬升 = 相对初始高度的最大增量（逐帧记录，掉下去过也算）。
                lift = {
                    name: self._object_max_lift.get(name, 0.0) for name in travel
                }
                metrics.setdefault("object_lift_m", lift)
                metrics.setdefault("max_object_lift_m", max(lift.values()))
                metrics.setdefault(
                    "objects_lifted",
                    sorted(
                        name
                        for name in travel
                        if lift.get(name, 0.0) >= OBJECT_LIFT_THRESHOLD_M
                        and travel[name] >= OBJECT_MOVED_THRESHOLD_M
                    ),
                )
                # 起止坐标：只看位移标量无法判断"推到哪里了"。判分要求物体中心
                # 落在槽位 5 cm 内，所以必须知道末位置。
                metrics.setdefault(
                    "object_start_positions",
                    {name: [round(float(v), 4) for v in pos] for name, pos in self._objects_start.items()},
                )
                metrics.setdefault(
                    "object_end_positions",
                    {name: [round(float(v), 4) for v in pos] for name, pos in self._objects_end.items()},
                )
        record = EpisodeRecord(
            episode_id=self._ep["episode_id"],
            suite=self.cfg.suite,
            task_id=self._ep["task_id"],
            init_state_id=self._ep["init_state_id"],
            run_index=self._ep["run_index"],
            task_description=self._ep.get("task_description", ""),
            success=success_flag,
            termination=term,
            num_steps=self._steps,
            return_value=float(outcome.reward or 0.0),
            episode_seed=self._ep["episode_seed"],
            mean_policy_latency_ms=(sum(self._latencies) / len(self._latencies))
            if self._latencies
            else None,
            success_source="env.is_episode_end",
            metrics=metrics,
            videos=videos,
        )
        self.result.episodes.append(record)
        self._log(
            f"  episode 结束：success={success_flag} termination={term} "
            f"steps={self._steps} score={record.return_value:.4f} "
            f"latency={record.mean_policy_latency_ms or 0.0:.1f}ms"
        )
        self._ep = None

    def fail_current(self, code: str, message: str, *, fatal: bool = False) -> None:
        """异常路径的唯一入口：记为 failed 并（视级别）继续或收批。"""
        if self._ep is not None:
            videos = self._close_recorder(keep=True)
            record = EpisodeRecord(
                episode_id=self._ep["episode_id"],
                suite=self.cfg.suite,
                task_id=self._ep["task_id"],
                init_state_id=self._ep["init_state_id"],
                run_index=self._ep["run_index"],
                task_description=self._ep.get("task_description", ""),
                success=False,
                termination="failed",
                videos=videos,
                num_steps=self._steps,
                return_value=0.0,
                episode_seed=self._ep["episode_seed"],
                error_code=code,
                error_message=message,
            )
            self.result.episodes.append(record)
            self._ep = None
        self._log(f"回合失败 [{code}] {message}（fatal={fatal}）")
        if fatal or code in _FATAL_CODES:
            self._finish_now("failed", f"{code}: {message}")
            return
        self.advance()

    def _finish_now(self, status: str, summary: str | None = None) -> None:
        self.failure_summary = summary
        self.finish(status)

    def finish(self, status: str) -> None:
        """批次收尾。**落盘优先**于发消息和关 env。"""
        if self.finished:
            return
        self.finished = True
        self._close_recorder(keep=False)
        self.result.status = status
        self.result.elapsed_s = time.time() - self.started_at
        self.result.protocol = {
            "dropped_actions": self._dropped_actions,
            "reset_ack_timeouts": self._reset_timeouts,
            "chunk_end_sentinels": self._chunk_end_calls,
            "chunk_end_from_policy": self._chunk_end_from_policy,
            "chunk_end_from_config": self._chunk_end_from_config,
            "chunk_size": self._chunk_size,
            "obs_republishes": self._republishes,
            "policy_id": self.cfg.policy_id,
            # 步数口径：配置上限 vs 环境 horizon（每集的实际预算在 episodes[].metrics）
            "max_steps_requested": int(self.cfg.max_steps),
        }
        if self.failure_summary:
            self.result.failure_summary = self.failure_summary

        aggregate = getattr(self.adapter, "aggregate", None)
        metrics_list = [e.metrics for e in self.result.episodes]
        if callable(aggregate):
            try:
                primary, metrics = aggregate(
                    self.result.successes, self.result.total_episodes, metrics_list
                )
            except Exception as exc:  # noqa: BLE001
                self._log(f"adapter.aggregate() 失败，退回默认：{exc}")
                primary, metrics = self._default_aggregate(metrics_list)
        else:
            primary, metrics = self._default_aggregate(metrics_list)
        self.result.primary_metric = dict(primary or {})
        self.result.metrics = dict(metrics or {})

        stamp = self.result_tag or time.strftime("%Y%m%d-%H%M%S")
        try:
            self.result_path = self.result.dump(self.cfg.result_dir, stamp)
            self._log(f"结果已落盘：{self.result_path}")
        except Exception as exc:  # noqa: BLE001 - 落盘失败必须说出来，不能假交付
            self.failure_summary = f"结果落盘失败：{type(exc).__name__}: {exc}"
            self.result.failure_summary = self.failure_summary
            self.result.status = "failed"
            self._log(self.failure_summary)

        self._send_json(
            "benchmark_result",
            {
                "status": self.result.status,
                "successes": self.result.successes,
                "total_episodes": self.result.total_episodes,
                "success_rate": self.result.to_dict()["success_rate"],
                "result_file": self.result_path,
            },
        )

        if self.close_adapter_on_finish:
            try:
                self.adapter.close()
            except Exception as exc:  # noqa: BLE001
                self._log(f"adapter.close() 失败：{exc}")

    def _default_aggregate(self, metrics_list: list[dict[str, Any]]) -> tuple[dict, dict]:
        from .adapter import default_aggregate

        return default_aggregate(self.result.successes, self.result.total_episodes, metrics_list)

    # ------------------------------------------------------------ 看门狗
    def check_watchdog(self, now: float | None = None) -> None:
        """放弃检查用**独立时钟**：任何事件处理后都执行，高频消息不会饿死它。"""
        now = self._now() if now is None else now
        if self.finished:
            return

        # 1) 等 reset 回执超时 → 兜底继续（旧协议口径）
        if self._awaiting_reset is not None and now >= self._reset_deadline:
            self._complete_reset(timed_out=True)
            return

        if not self.awaiting_action or self._obs_sent_at is None:
            return

        watchdog_s = float(getattr(self.cfg, "watchdog_s", 0.0) or 0.0)
        give_up_after_s = float(getattr(self.cfg, "give_up_after_s", 0.0) or 0.0)
        max_republishes = int(getattr(self.cfg, "max_republishes", 0) or 0)
        waited = now - self._obs_sent_at
        total_wait = now - (self._wait_started_at or self._obs_sent_at)

        if give_up_after_s and total_wait >= give_up_after_s:
            self.fail_current(
                "policy_timeout",
                f"累计等待 {total_wait:.0f}s（give_up_after_s={give_up_after_s}，"
                f"republishes={self._republishes}，卡在 seq={self._obs_seq - 1}）",
                fatal=True,
            )
            return
        if max_republishes and self._republishes >= max_republishes:
            self.fail_current(
                "policy_timeout",
                f"重发 {self._republishes} 次仍无动作（max_republishes={max_republishes}）",
                fatal=True,
            )
            return

        if watchdog_s and waited >= watchdog_s:
            self._republishes += 1
            self._obs_sent_at = now
            self._log(
                f"看门狗：{waited:.1f}s 无动作，重发第 {self._republishes} 次"
                f"（seq={self._obs_seq - 1}）"
            )
            self._resend_last_obs()

    def _resend_last_obs(self) -> None:
        """重发"请给我动作"的信号：只重发 obs_meta（观测本身已在策略缓存里）。"""
        if self._ep is None:
            return
        self._send_json(
            "obs_meta",
            {
                "episode_id": self._ep["episode_id"],
                "episode_index": self.plan_index,
                "seq": max(self._obs_seq - 1, 0),
                "republish": self._republishes,
            },
        )

    # ------------------------------------------------------------ 停止
    def request_stop(self, reason: str | None = None) -> None:
        """置停止标志：当前回合照常收尾，**不再开下一回合**。"""
        self.stop_requested = True
        self.stop_reason = reason
        self._log(f"收到 stop（reason={reason}），本回合收尾后不再开下一集")


__all__ = ["BenchmarkRunner", "CHUNK_END_SENTINEL"]
