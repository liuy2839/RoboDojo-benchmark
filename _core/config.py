"""所有 benchmark 共有的配置字段与批次工具。

benchmark 特有的字段（RoboDojo 的 ``camera_map`` / ``env_cfg_type`` / 看门狗）
由 ``config.py`` 继承 ``BaseBenchmarkConfig`` 追加，核心不认识它们。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml


def parse_id_list(spec: Any, default: Iterable[int]) -> list[int]:
    """解析 episode 规格：``all`` / ``"0-9"`` / ``"0,2-4,8"`` / ``[0,1,2]`` / None。

    ``[]`` 是**错误**（benchmark-plan 的约定：``null`` 表示全部，空列表表示配置写错）。
    """
    if spec is None or spec == "all":
        return list(default)
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, (list, tuple)):
        if not spec:
            raise ValueError("task_ids/init_state_ids 不能是空列表；要跑全部请写 null 或 all")
        return [int(x) for x in spec]

    out: list[int] = []
    text = str(spec).strip()
    if not text:
        return list(default)
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"无法解析的 episode 规格：{spec!r}")
    return out


def derive_episode_seed(
    base_seed: int, task_id: int, init_state_id: int, run_index: int
) -> int:
    """把 episode 身份映射成稳定种子（纯算术，跨进程恒定）。

    刻意不用内建 ``hash()``：它对 str/bytes 带 PYTHONHASHSEED 随机化，
    跨进程不一致，正好会毁掉复现性。

    ⚠️ RoboDojo 的"布局"不是从这个种子派生的（布局 ID 直接就是 ``init_state_id``，
    对应 ``Assets/Eval_Layout/.../<seed>/`` 目录）。这个函数只保证结果文件里
    有一个稳定的 episode 标识。
    """
    h = (int(base_seed) & 0xFFFF) * 1_000_003
    h ^= (int(task_id) + 1) * 73_856_093
    h ^= (int(init_state_id) + 1) * 19_349_663
    h ^= (int(run_index) + 1) * 83_492_791
    return h & 0x7FFF_FFFF


@dataclass
class BaseBenchmarkConfig:
    """所有 benchmark 共有的字段。"""

    benchmark: str = "unknown"
    suite: str = ""
    task_ids: list[int] = field(default_factory=list)
    init_state_ids: list[int] = field(default_factory=list)
    num_runs: int = 1
    max_steps: int = 300
    seed: int = 0

    policy_id: str = "default"
    send_instruction: bool = True

    result_dir: str = "results/benchmark"
    record_dir: str | None = None

    # ---- 服务模式（Forge Tool 接入）----
    # 三个字段默认全关：不配这几项时行为与 autorun 逐字一致。
    serve: bool = False
    # 单次 bench.run 的护栏，0 = 不限。没有这道闸，调用方会一口气开满整个 suite。
    max_total_episodes: int = 0
    max_max_steps: int = 0

    @property
    def total_episodes(self) -> int:
        return len(self.task_ids) * len(self.init_state_ids) * self.num_runs

    def episode_plan(self) -> list[tuple[int, int, int]]:
        """批次 = task_ids × init_state_ids × num_runs 的笛卡尔积，串行执行。"""
        return [
            (task_id, init_state_id, run_index)
            for task_id in self.task_ids
            for init_state_id in self.init_state_ids
            for run_index in range(self.num_runs)
        ]


def read_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 顶层必须是 mapping，收到 {type(data).__name__}")
    return data


def fill_base(cfg: BaseBenchmarkConfig, data: dict[str, Any]) -> BaseBenchmarkConfig:
    """把 YAML 里的共有字段填进配置对象，并做合法性检查。"""
    cfg.benchmark = str(data.get("benchmark", cfg.benchmark))
    cfg.suite = str(data.get("suite", cfg.suite))
    cfg.num_runs = int(data.get("num_runs", cfg.num_runs))
    cfg.max_steps = int(data.get("max_steps", cfg.max_steps))
    cfg.seed = int(data.get("seed", cfg.seed))
    cfg.policy_id = str(data.get("policy_id", cfg.policy_id))
    cfg.send_instruction = bool(data.get("send_instruction", cfg.send_instruction))
    cfg.result_dir = str(data.get("result_dir", cfg.result_dir))
    cfg.record_dir = data.get("record_dir", cfg.record_dir)
    cfg.serve = bool(data.get("serve", cfg.serve))
    cfg.max_total_episodes = int(data.get("max_total_episodes", cfg.max_total_episodes))
    cfg.max_max_steps = int(data.get("max_max_steps", cfg.max_max_steps))

    if cfg.num_runs < 1:
        raise ValueError(f"num_runs 必须 ≥1，收到 {cfg.num_runs}")
    if cfg.max_steps < 1:
        raise ValueError(f"max_steps 必须 ≥1，收到 {cfg.max_steps}")

    cfg.task_ids = parse_id_list(data.get("task_ids"), [])
    cfg.init_state_ids = parse_id_list(data.get("init_state_ids"), [])
    return cfg


def resolve_and_validate_plan(cfg: BaseBenchmarkConfig, adapter: Any) -> None:
    """回填 ``all``，并**逐 task** 校验 id 范围。

    必须 fail fast：越界 id 留到 episode 推进时才炸，异常会在事件循环的 except
    分支里再次抛出，冲出循环导致整批结果不落盘。
    """
    n_tasks = adapter.num_tasks
    if not cfg.task_ids:
        cfg.task_ids = list(range(n_tasks))

    bad = [t for t in cfg.task_ids if not 0 <= t < n_tasks]
    if bad:
        raise ValueError(f"{cfg.suite!r} 只有 {n_tasks} 个 task，越界 task_ids: {bad}")

    # 逐 task 取 init state 数：不同 task 的数量未必相同。
    counts = {t: adapter.num_init_states(t) for t in cfg.task_ids}
    if not cfg.init_state_ids:
        cfg.init_state_ids = list(range(min(counts.values())))

    for t in cfg.task_ids:
        bad = [i for i in cfg.init_state_ids if not 0 <= i < counts[t]]
        if bad:
            raise ValueError(
                f"task {t} 只有 {counts[t]} 个 init state，越界 init_state_ids: {bad}"
            )

    if not cfg.task_ids or not cfg.init_state_ids:
        raise ValueError("批次为空：task_ids 或 init_state_ids 解析后没有任何元素")


__all__ = [
    "BaseBenchmarkConfig",
    "derive_episode_seed",
    "fill_base",
    "parse_id_list",
    "read_yaml",
    "resolve_and_validate_plan",
]
