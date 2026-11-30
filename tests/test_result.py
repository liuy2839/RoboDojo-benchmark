"""结果 schema 的单测：字段集合、分母口径、逐任务统计、原子落盘。"""

from __future__ import annotations

import json
from pathlib import Path

from _core.result import SCHEMA_VERSION, BenchmarkResult, EpisodeRecord


def _episode(task_id: int, success: bool, *, latency=None, error=None) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=f"ep-t{task_id}-{'ok' if success else 'bad'}",
        suite="demo",
        task_id=task_id,
        init_state_id=0,
        run_index=0,
        task_description=f"task {task_id}",
        success=success,
        termination="success" if success else "failed",
        num_steps=10,
        return_value=1.0 if success else 0.0,
        mean_policy_latency_ms=latency,
        metrics={"score": 1.0 if success else 0.25},
        error_code=error,
    )


def _result(total: int = 3) -> BenchmarkResult:
    result = BenchmarkResult(suite="demo", total_episodes=total, max_steps=100)
    result.episodes = [_episode(0, True, latency=10.0), _episode(0, True, latency=20.0),
                       _episode(1, False, latency=0.0)]
    result.status = "succeeded"
    result.primary_metric = {"name": "success_rate", "value": 2 / total, "max": 1.0}
    return result


def test_schema_version_and_skeleton():
    payload = _result().to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION == "benchmark_execution_result_v1"
    for key in (
        "benchmark", "status", "suite", "primary_metric", "metrics", "reproducibility",
        "successes", "total_episodes", "completed_episodes", "valid_episodes",
        "success_rate", "num_steps", "episodes", "per_task", "protocol",
    ):
        assert key in payload, key


def test_success_rate_denominator_is_planned_total():
    """分母是**计划总数**，不是已完成数（中途取消时不能虚高）。"""
    payload = _result(total=10).to_dict()
    assert payload["completed_episodes"] == 3
    assert payload["successes"] == 2
    assert abs(payload["success_rate"] - 0.2) < 1e-9


def test_per_task_aggregation():
    payload = _result().to_dict()
    per_task = payload["per_task"]
    assert per_task["0"]["successes"] == 2
    assert per_task["0"]["episodes"] == 2
    assert per_task["0"]["success_rate"] == 1.0
    assert per_task["1"]["successes"] == 0
    assert per_task["1"]["success_rate"] == 0.0
    assert per_task["1"]["name"] == "task 1"


def test_mean_latency_keeps_zero_values():
    """延迟恰好 0.0 的 episode 不能因为真值判断被丢掉。"""
    assert _result().mean_policy_latency_ms == 10.0  # (10 + 20 + 0) / 3


def test_valid_episodes_excludes_errors():
    result = _result()
    result.episodes.append(_episode(2, False, error="step_error"))
    payload = result.to_dict()
    assert payload["valid_episodes"] == 3
    assert payload["completed_episodes"] == 4


def test_recovery_fields_are_null():
    payload = _result().to_dict()
    for name in (
        "first_attempt_successes", "final_successes", "first_attempt_score",
        "assisted_final_score", "episodes_replanned", "recovered_after_replan",
    ):
        assert payload[name] is None


def test_dump_is_atomic_and_parseable(workdir: Path):
    result = _result()
    path = result.dump(str(workdir), "stamp")
    assert Path(path).name == "demo_stamp.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["suite"] == "demo"
    assert not Path(str(path) + ".tmp").exists(), "临时文件必须已被 os.replace 掉"


def test_timed_out_counter():
    result = _result()
    result.episodes[2].termination = "timed_out"
    assert result.to_dict()["timed_out_episodes"] == 1
