# robodojo-benchmark

RoboDojo（Isaac Sim 5.1 + ARX X5 双臂）的 Forge / dora **评测节点**：按批次驱动策略节点、
逐帧锁步、判定成功、落盘结果，并可把能力暴露成 Tool API 供 Agent 调用。

## Node、Endpoint 与 Tool API

| 项目 | 当前实现 |
| --- | --- |
| 生产 Node | 1 个：`robodojo_bench`（源码入口 `main.py`） |
| Tool 支持 | `serve: true` 时本节点直接提供 Endpoint；默认 autorun 不注册 Endpoint |
| Endpoint 数 | serve 模式 1 个：`benchmark.controller` |
| operation 数 | 2 个：`describe`（Query）、`run`（Session，可 stop、可查状态；最大并发 1） |
| 直接 HTTP Tool API | 0；Dora `tool_in/tool_out` 连接 Gateway |
| Gateway Tool 数 | 由 Skill/Gateway 的 `tools.specs` 决定，仓库不固定 tool_id |

兼容性：`dora-rs==0.4.1`、`forge-msgs==1.2.0`、`forge-tool[dora]==1.0.0`（Forge 1.x 线，
Dora 0.4 兼容）。以 [pyproject.toml](pyproject.toml) 与部署环境的 `uv.lock` 为准。

## 环境

**解释器分工**：`serve`（Tool 面）需要 py3.12（`forge-tool` 用了 PEP 695 的
`type X = ...`），而 Isaac Sim 5.1 只有 py3.11 wheel。因此 `remote_isaac: true` 时本进程
不建 Isaac，改为拉起 `isaac_worker_python` 子进程，通过 Unix socket 通信
（`adapters/remote.py`）。两者不能合并到同一个解释器里。

安装：

```bash
pip install -e .        # 在 Isaac 环境内（Isaac Sim 5.1 钉 numpy 1.x）
```

运行期环境变量：

| 变量 | 说明 |
| --- | --- |
| `BENCHMARK_CONFIG` | 配置文件绝对路径；缺省读仓库根的 `config.yaml` |
| `ROBODOJO_ROOT` | RoboDojo 仓库根（且**必须可写**：`eval_result/` 会往这里落） |
| `PYTHONPATH` | 需包含 `$ROBODOJO_ROOT/XPolicyLab` |
| `LD_LIBRARY_PATH` | 需包含 Isaac 环境 `lib`（缺 `libEGL.so.1` 会在起仿真时 SIGSEGV） |
| `OMNI_KIT_ACCEPT_EULA` | `YES` |
| `TMPDIR` | 指向用户可写目录（Isaac 默认临时目录常不可写） |
| `CUDA_VISIBLE_DEVICES` | 选卡；配合 `device_id` 使用（**设了它进程内只有 1 张卡，`device_id` 必须为 0**） |

## 配置

两份文件，都在仓库根：

| 文件 | 作用 |
| --- | --- |
| `config.yaml` | 评测节点自身配置（模板见 [config.example.yaml](config.example.yaml)，全字段带注释） |
| `dataflow.yaml` | 节点拓扑；两节点最小闭环见 [dataflow.example.yaml](dataflow.example.yaml) |

`config.yaml` 主要字段：

| 字段 | 说明 |
| --- | --- |
| `suite` / `tasks` | `tasks` 为空 = 单任务模式，`suite` 即任务名；非空 = 多任务模式，`task_ids` 索引该列表 |
| `task_ids` / `init_state_ids` / `num_runs` | 批次 = 三者笛卡尔积，串行执行；支持 `all` / `"0-9"` / `"0,2-4,8"` |
| `init_states_per_task` | 布局数**预估**；真实清单以 `Assets/Eval_Layout/<task>/<seed>/` 为准 |
| `max_steps` | 步数预算兜底；实际以环境 `step_lim` 为准（每任务不同） |
| `env_cfg_type` / `action_type` | `arx_x5` → joint 14 / ee 16 / obs 28；`action_type` 必须与策略侧 profile 一致 |
| `policy_id` | 必须与策略侧逐字一致，否则握手不应答 |
| `camera_map` | dora 通道名 → RoboDojo 相机名 |
| `publish_scene_objects` / `publish_camera_info` / `publish_depth` | 可选观测通道；开了就必须在 dataflow 里连上对应端口 |
| `serve` / `handshake` | 是否提供 Tool API；握手是 `required`（默认，走 describe 校验）还是 `optional` |

**必须与策略侧一致的三项**：`policy_id`、`action_type`、`camera_map` 与 `publish_*`
（它们决定握手校验的 `cameras` 与 `extra_inputs`）。

## 运行

```bash
# autorun（默认）：起来 → 握手 → 跑完配置里的批次 → 退出
BENCHMARK_CONFIG=<abs>/config.yaml \
ROBODOJO_ROOT=/abs/path/RoboDojo \
PYTHONPATH=/abs/path/RoboDojo/XPolicyLab \
LD_LIBRARY_PATH=<ROBODOJO_ENV>/lib \
OMNI_KIT_ACCEPT_EULA=YES \
TMPDIR=<用户可写目录> \
<ROBODOJO_ENV>/bin/python -u main.py

# serve：config.yaml 设 serve: true，dataflow 里加 gateway 与 tool_in/tool_out
```

### 三节点闭环（gateway + 评测 + 策略）

接真实策略节点时，`dataflow` 里有 13 个强耦合的策略侧环境变量，**不要手改 YAML**——
用 [deploy/](deploy/README.md) 里的三个脚本：

```bash
python deploy/configure_policy_node.py smoke/dataflow.yaml \
    --vlm-base-url http://127.0.0.1:8010/v1 --vlm-model qwen3-vl-4b --plan-source vlm
python deploy/make_full_dataflow.py smoke
python deploy/verify_env.py smoke/dataflow_full.yaml --expect-no-cache
cd smoke && dora run dataflow_full.yaml
```

`dora run` 只把数据流挂起来，**评测要由 Gateway 的 `benchmark.run:invoke` 触发**；
[deploy/trigger_run.py](deploy/trigger_run.py) 负责发起并取回结果。

下面四种症状都来自"env 写错节点/漏键"，`verify_env.py` 会直接挡下来：

| 症状 | 原因 |
| --- | --- |
| `VLM request failed … api.openai.com: Network is unreachable` | 策略节点用了 `run_policy.sh`（不设 VLM env） |
| `PermissionError: /data2/.../rekep-runtime` | 缺 `REKEP_REF_RUNTIME` |
| 逐步诊断日志全空 | `BENCH_DEBUG` 写到了策略节点（worker 由评测节点 spawn） |
| 换任务仍跑旧计划 | `REKEP_PLAN_CACHE` 没清 |

## 代码结构

```text
main.py                 入口：配置 → Isaac AppLauncher → adapter → autorun / serve
config.py               RoboDojo 特有配置（继承 _core 的共有字段）
config.example.yaml     配置模板（全字段带注释）
dataflow.example.yaml   两节点最小闭环（开发自测用）
_core/                  ★ 与 benchmark 无关的调度内核（零 forge_tool 依赖）
├── adapter.py          BenchmarkAdapter 协议 + StepOutcome + default_aggregate
├── config.py           BaseBenchmarkConfig / parse_id_list / derive_episode_seed
├── runner.py           ★ BenchmarkRunner：批次、锁步、reset 回执、看门狗、录像
├── node.py             ★ autorun 事件循环（for event in node）
├── session.py          describe 的能力快照 + run 参数归一化
└── result.py           BenchmarkExecutionResultV1
adapters/
├── robodojo_adapter.py ★ 唯一认识 RoboDojo 的文件（BenchmarkAdapter 实现）
├── robodojo_env.py     ★ 官方口径封装
└── episode_recorder.py 逐相机 mp4
handshake/
├── validate.py         ★ 纯函数校验（静态表 / 活推导两级共用）
└── client.py           ★ 拉 describe + 重试 + 超时
bench_tool/             serve 模式的 Tool 面（控制面）
├── descriptor.py       benchmark.controller + describe/run（通用）
├── lease.py            endpoint 注册租约
├── endpoints.py        describe（Query）/ run（Session）实现
├── invocations.py      invocation 表
├── result_shape.py     ToolResult 七字段输出契约
└── node.py             ★ serve 事件循环（while + next(timeout)）
deploy/                 dataflow 生成 / 配置 / 校验 / 冒烟（不进运行时）
tools/                  环境探针（可达性、夹爪几何、任务高度等）
tests/                  纯逻辑单测 + 需要 forge-msgs 的数据面单测
```

**runner 与 adapter 的分界**：runner 和 dora 打交道（端口名→语义、缓存、就绪判定、
相位、重发、录像）；adapter 和 RoboDojo 打交道（reset/step/观测转换/指令）。
`_core` 不 import 仿真器，也不 import `forge_tool`。

## 接口（数据面）

| 方向 | 端口 | 消息 | 说明 |
| --- | --- | --- | --- |
| 入 | `action` | `forge_msgs.JointCommand` | `mode=position`；chunk 末 `effort` 整条 `1.0` |
| 入 | `policy_command_status` | `forge_msgs.PolicyCommandStatus` | 握手应答 / reset 回执 / 策略失败 |
| 出 | `proprio_state` | `forge_msgs.JointState` | 28 维（arx_x5） |
| 出 | `image/<cam>` | `forge_msgs.Image` | `camera_map` 决定通道名与相机 |
| 出 | `scene_objects` / `camera_info` | 单行 Arrow 字符串（JSON） | `publish_*` 开关 |
| 出 | `depth/<cam>` | `forge_msgs.Image` 32FC1 | `publish_depth` |
| 出 | `policy_command` | `forge_msgs.PolicyCommand` | `start` / `set_instruction` / `reset_scene` / `stop` / `describe` |
| 出 | `obs_meta` | 单行 Arrow 字符串（JSON） | `{episode_id, episode_index, seq}`，重发时带 `republish` |
| 出 | `benchmark_status` / `benchmark_result` | 单行 Arrow 字符串（JSON） | 进度 / 批次结论（Skill 内约定，非 forge-msgs） |

## 回合状态机

```text
批次开始 ── policy_command("start")
   ↓
每集：policy_command("reset_scene")         ← 必须先于首帧
   ├─ 等 PolicyCommandStatus(command=reset_scene, request_id=…, status=done)
   │    （超时 reset_ack_timeout_s → 兜底继续，计数进结果的 protocol 字段）
   ├─ adapter.reset_episode()                ← 建/复用 Isaac env、官方 run_eval 前置
   ├─ 活终检（握手第二级，用 env 真实动作分量名）
   ├─ policy_command("set_instruction", 环境生成的指令)
   └─ 发首帧（proprio_state + image/* + 可选 extras + obs_meta） → awaiting_action
   ↓
每个 action：1:1 消费 → adapter.step(chunk_end) → 未结束则发下一帧
   ↓
done → 记一条 EpisodeRecord（含 videos / metrics）→ 下一集
异常 → fail_current(code)：动作级错误继续批次；策略已死级立即收批
```

**看门狗**（独立时钟，任何事件处理后都执行）：

- `watchdog_s` 无动作 → 重发 `obs_meta`（带 `republish` 计数）
- `give_up_after_s` 累计等待超限，或 `max_republishes` 用尽 → 本集 `policy_timeout`
- 所有计数器进结果的 `protocol` 字段

**chunk 末哨兵**：`action.effort` 整条等于 `1.0` 时，`adapter.step(chunk_end=True)`
会多查一次 `is_episode_end()`——RoboDojo 官方 rollout 的调用次数口径依赖它，
少一次会让分数系统性偏低。

## 握手（与策略节点之间的私有约定）

`forge-msgs` 里**没有**握手消息，所以用标准消息承载私有字段：

```text
评测端 → 策略：  PolicyCommand(policy_id="default", command="describe", request_id="hs-…")
策略 → 评测端：  PolicyCommandStatus(..., status="done", outputs_json={...契约...})
```

两级校验（`handshake/validate.py`，同一份代码两个数据源）：

| 级别 | 时机 | 数据源 | 目的 |
| --- | --- | --- | --- |
| 启动期快检 | 收到 describe 后、发 `start` 前 | `RoboDojoAdapter.snapshot`（静态表，不建 Isaac） | 配错时**秒级拒绝**，不浪费几分钟冷启动 |
| 活终检 | 每集 reset 后、首帧前 | `RoboDojoAdapter`（env 已建，活推导） | 机器人换代零代码改动 |

校验项：`protocol_version`（警告）、`action_type` ∈ 环境接受空间、`action_names`
逐字一致（带首个不一致索引）、`cameras` ⊆ 环境相机、`obs_state_dim`、
`state_names` 逐字一致、`extra_inputs` 与 `publish_*` 双向核对、
`chunk_per_action ⇒ emit_chunk_end`、`weight_id`（警告）。

## 结果

落 `<result_dir>/<suite>_<时间戳或invocation_id>.json`，schema 为
`benchmark_execution_result_v1`：

| 字段 | 说明 |
| --- | --- |
| `status` | `succeeded` / `failed` / `cancelled` |
| `successes` / `total_episodes` / `success_rate` | **分母是计划总数**，中途取消不虚高 |
| `completed_episodes` / `valid_episodes` / `timed_out_episodes` | 已完成 / 无 error / 超时截断 |
| `primary_metric` | 上层统一入口（默认 `success_rate`） |
| `metrics` | benchmark 特有聚合（RoboDojo：`mean_score`） |
| `reproducibility` | 影响分数的口径（`env_cfg_type` / `action_type` / `publish_*`） |
| `per_task` | 每任务成功数/总数/成功率 |
| `protocol` | 诊断：丢弃动作数、reset 回执超时数、chunk 哨兵数、重发数 |
| `episodes[]` | 逐集：`success` / `termination` / `num_steps` / `return_value`（score）/ `episode_seed` / `metrics` / `videos` / `error_*` |
| `first_attempt_*` 等 6 项 | 一律 `null`，留给上层填 |

Tool 侧输出固定七字段（必须与 Skill 的 `gateway.yaml` `output_schema` 一一对应）：
`run_id / status / completed_episodes / total_episodes / success_rate / result_file / failure_summary`。

## 已知边界

1. **静态维度表只覆盖 `arx_x5`**（joint 14 / ee 16 / obs 28）。接别的机器人要在
   `adapters/robodojo_adapter.py` 的 `KNOWN_ROBOTS` 登记维度，否则启动期就报错
   （刻意 fail fast，而不是让握手带着错的期望值通过）。
2. **`ee` 动作的 IK 失败会被官方静默跳过**：`take_action_batch` 里只有
   `ik_result["status"] == "Success"` 才下发关节角，失败时既不报错也不动作。
   排查"手臂不动"时先看这一点。
3. **`init_states_per_task` 是预估值**：真实布局清单以 `Assets/Eval_Layout` 为准，
   `reset_episode` 按真实清单解析，越界会明确报错。
4. **`benchmark_status` / `benchmark_result` 不是 forge-msgs 协议**，是 Skill 内约定。
   Agent 看到的是 Tool API 的 `describe` / `run` 结果。
5. **录像依赖 `cv2`**；缺失时自动降级并打日志，不影响评测。
6. **`ROBODOJO_ROOT` 必须可写**：官方评测会把 `_result.json` 落到 `eval_result/` 下；
   只读仓库会报 `PermissionError`，标准做法是建一个符号链接农场。
