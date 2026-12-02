"""IK 可达包络探针：从当前末端位姿出发，沿 ±x/±y/±z 给不同偏移，看官方 IK 是否可解。

在 RoboDojo conda 环境（py3.11）里跑，需要 ROBODOJO_ROOT / VK_ICD / LD_LIBRARY_PATH。

    python tools/probe_ik_envelope.py --config <bench.yaml>

结论怎么读：
* 连 1 cm 都 Fail  → 坐标系/``frame_bias`` 问题（同一位置换个表达就解不出）
* 只有远距离 Fail  → 工作空间/关节限位（要挪 base 或对 subgoal 做可达性裁剪）
* 全都 Success     → 之前的 target 只是恰好落在奇异/限位点
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE) if os.path.basename(_HERE) == "tools" else _HERE
for _p in (_REPO,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

OFFSETS_M = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)


def main() -> int:
    parser = argparse.ArgumentParser(description="IK 可达包络探针")
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", default="store_tools_in_toolbox")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    dojo_root = os.environ.get("ROBODOJO_ROOT")
    if not dojo_root:
        raise SystemExit("必须设置 ROBODOJO_ROOT")
    for path in (os.path.join(dojo_root, "XPolicyLab"), dojo_root, _REPO):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(dojo_root)

    import argparse as _ap

    from isaaclab.app import AppLauncher

    ap = _ap.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    app_args = ap.parse_args([])
    app_args.headless = True
    app_args.device = args.device
    app_args.enable_cameras = True
    app_args.kit_args = "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior"
    app = AppLauncher(app_args).app
    print("[ik-env] Isaac 起来了", flush=True)

    from adapters.robodojo_env import RoboDojoEpisodeEnv
    from config import load_config

    cfg = load_config(args.config)
    env = RoboDojoEpisodeEnv(cfg, app, log=lambda m: print(f"[ik-env] {m}", flush=True))
    obs = env.reset_episode(args.suite, 0)
    print("[ik-env] env 已 reset", flush=True)

    manager = getattr(env._env, "robot_manager", None)
    if manager is None:
        print("[ik-env] 拿不到 robot_manager，退出", flush=True)
        return 1
    robot = None
    for candidate in getattr(manager, "robot_list", []) or []:
        if getattr(candidate, "type", None) == "target" and str(
            getattr(candidate, "arm_name", "")
        ).startswith("left"):
            robot = candidate
            break
    if robot is None:
        print("[ik-env] 找不到 left_arm robot，退出", flush=True)
        return 1

    state = env.to_state(obs)
    names = list(env.state_joint_names())
    by_name = dict(zip(names, np.asarray(state, dtype=float).tolist(), strict=False))
    current = np.array([by_name[f"left_ee_pose.{i}"] for i in range(7)], dtype=float)
    print(f"[ik-env] 当前末端位姿 = {np.round(current, 3).tolist()}", flush=True)

    def probe(pose: np.ndarray, label: str) -> str:
        result = manager.solve_ik(
            target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
        )
        status = str((result or {}).get("status"))
        print(f"  {label:22s} status={status}", flush=True)
        return status

    print("\n[ik-env] === 基准（当前位姿）===", flush=True)
    probe(current, "current")

    print("\n[ik-env] === 沿各轴偏移 ===", flush=True)
    stats: dict[str, int] = {}
    for axis, axis_name in enumerate(("x", "y", "z")):
        for delta in OFFSETS_M:
            for sign in (+1, -1):
                pose = current.copy()
                pose[axis] += sign * delta
                status = probe(pose, f"{'+' if sign > 0 else '-'}{delta * 100:.0f}cm {axis_name}")
                stats[status] = stats.get(status, 0) + 1

    print("\n[ik-env] === 之前实测失败的那个目标 ===", flush=True)
    probe(np.array([-0.363, -0.084, 0.786, -0.0, -0.0, 0.707, 0.707]), "logged-fail")

    # env 侧偏移量：frame_bias / origin / 工具偏移 —— z 上飘的来源就在这里
    print("\n[ik-env] === 求解器/机器人偏移量 ===", flush=True)
    try:
        planner = manager.ik_solver[robot.robot_name]
        for name in ("frame_bias", "robot_origin_pose", "robot_name"):
            value = getattr(planner, name, "<missing>")
            if isinstance(value, np.ndarray):
                value = np.round(value, 4).tolist()
            print(f"  planner.{name} = {value}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  planner 读取失败: {type(exc).__name__}: {exc}", flush=True)
    for name in ("robot_name", "arm_name", "ee_type", "gripper_move", "gripper_scale",
                 "entity_origin_pose"):
        value = getattr(robot, name, "<missing>")
        if isinstance(value, np.ndarray):
            value = np.round(value, 4).tolist()
        print(f"  robot.{name} = {value}", flush=True)

    # 补偿验证：把目标 z 按几种偏置下移，看观测能否跟上（这里只看 IK 是否 Success）
    print("\n[ik-env] === z 补偿扫描（固定 x=-0.30,y=-0.35）===", flush=True)
    for dz in (0.0, -0.05, -0.10, -0.15, -0.20):
        pose = np.array([-0.30, -0.352, 0.922 + dz, 0.707, 0.0, 0.0, 0.707])
        try:
            result = manager.solve_ik(
                target_pose=np.asarray(pose, dtype=np.float32), env_idx=0, robot=robot
            )
            status = str((result or {}).get("status"))
            joints = np.asarray((result or {}).get("joint_value", []), dtype=float).reshape(-1)
            joints_txt = np.round(joints, 2).tolist() if joints.size else None
        except Exception as exc:  # noqa: BLE001
            status, joints_txt = f"error:{type(exc).__name__}", None
        print(f"  dz={dz:+.2f} z={0.922 + dz:.3f} status={status} joints={joints_txt}",
              flush=True)

    print("\n[ik-env] === 同一目标连续 6 次（稳定性/预热）===", flush=True)
    fixed = np.array([-0.363, -0.084, 0.786, 0.707, 0.0, 0.0, 0.707])
    for i in range(6):
        status = probe(fixed, f"repeat#{i}")
        stats[status] = stats.get(status, 0) + 1

    # 预热后再看"之前失败的那个目标"（旧姿态）
    print("\n[ik-env] === 预热后重试旧失败目标 ===", flush=True)
    probe(np.array([-0.363, -0.084, 0.786, -0.0, -0.0, 0.707, 0.707]), "logged-fail-again")

    print("\n[ik-env] === 坐标系体检 ===", flush=True)
    try:
        base = np.asarray(getattr(robot, "entity_origin_pose", np.zeros(7)), dtype=float)
        print(f"  entity_origin_pose(base) = {np.round(base, 3).tolist()}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  entity_origin_pose 读取失败: {exc}", flush=True)
    for rel in (False, True):
        try:
            pose = manager.get_real_endpose(robot, env_idx_list=[0], is_relative=rel)
            item = pose[0] if isinstance(pose, (list, tuple)) else pose
            if isinstance(item, dict):
                # get_real_endpose 返回 {env_idx: pose}；先剥一层
                key = 0 if 0 in item else next(iter(item), None)
                if key is not None and isinstance(item[key], (dict, list, tuple, np.ndarray)):
                    item = item[key]
            if isinstance(item, dict):
                flat: list[float] = []
                for key in ("position", "pos", "xyz"):
                    if key in item:
                        flat += [float(v) for v in np.asarray(item[key]).reshape(-1)[:3]]
                        break
                for key in ("quaternion", "quat", "ori", "rotation"):
                    if key in item:
                        flat += [float(v) for v in np.asarray(item[key]).reshape(-1)[:4]]
                        break
                print(f"  get_real_endpose(is_relative={rel}) keys={sorted(item)} "
                      f"flat={np.round(flat, 3).tolist()}", flush=True)
            else:
                arr = np.asarray(item, dtype=float).reshape(-1)
                print(f"  get_real_endpose(is_relative={rel}) = {np.round(arr[:7], 3).tolist()}",
                      flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  get_real_endpose(is_relative={rel}) 失败: {type(exc).__name__}: {exc}",
                  flush=True)
    print(f"  obs 里的 left_ee_pose = {np.round(current, 3).tolist()}", flush=True)

    # TCP vs endlink：用 relative 转换把目标抬高后再试 IK
    print("\n[ik-env] === TCP/endlink 偏移 ===", flush=True)
    for label, trans in (("world", "world"), ("relative", "relative")):
        for dz in (0.0, 0.10, 0.12, 0.15):
            pose = np.array([-0.363, -0.084, 0.786 + dz, 0.707, 0.0, 0.0, 0.707])
            try:
                result = manager.solve_ik(
                    target_pose=np.asarray(pose, dtype=np.float32),
                    env_idx=0, robot=robot, trans=trans,
                )
                status = str((result or {}).get("status"))
            except Exception as exc:  # noqa: BLE001
                status = f"error:{type(exc).__name__}"
            print(f"  trans={label:9s} z={0.786 + dz:.3f} status={status}", flush=True)

    print(f"\n[ik-env] 统计: {stats}", flush=True)
    env.close()
    print("[ik-env] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
