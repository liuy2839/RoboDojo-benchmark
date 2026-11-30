# robodojo-benchmark · RoboDojo 评测节点

RoboDojo（Isaac Sim 仿真，ARX X5 双臂）的**标准 Forge / PhyAgentOS 数据面节点**：
进程内持有仿真环境，按批次展开 episode，逐帧 1:1 锁步驱动策略节点，判定成功、
落盘结果，并可选地把能力暴露成 Tool API 供 Agent 调用。

本仓是旧范式仓库 `PhyAgentOS-Repo` 的新范式版本，参照 `benchmark-libero` 的组织
框架重写。**RoboDojo 官方口径的防坑逻辑逐字保留**（`adapters/robodojo_env.py`
原样搬来），替换的是协议层、调度壳与 Tool 面。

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

## 目录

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
├── robodojo_env.py     ★ 官方口径封装（逐字搬自旧仓）
└── episode_recorder.py 逐相机 mp4（逐字搬自旧仓）
handshake/
├── validate.py         ★ 纯函数校验（静态表 / 活推导两级共用）
└── client.py           ★ 拉 describe + 重试 + 超时
bench_tool/             serve 模式的 Tool 面（控制面）
├── descriptor.py       benchmark.controller + describe/run（通用，搬自参照仓）
├── lease.py            endpoint 注册租约（通用，搬自参照仓）
├── endpoints.py        describe（Query）/ run（Session）实现
├── invocations.py      invocation 表
├── result_shape.py     ToolResult 七字段输出契约
└── node.py             ★ serve 事件循环（while + next(timeout)）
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
| 出 | `benchmark_status` / `benchmark_result` | 单行 Arrow 字符串（JSON） | 进度 / 批次结论（**Skill 内约定，非 forge-msgs**） |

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
- 所有计数器进结果的 `protocol` 字段（查"分数为什么变了"的证据）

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
| `per_task` | 每任务成功数/总数/成功率（benchmark-plan 5.4） |
| `protocol` | 诊断：丢弃动作数、reset 回执超时数、chunk 哨兵数、重发数 |
| `episodes[]` | 逐集：`success` / `termination` / `num_steps` / `return_value`（score）/ `episode_seed` / `metrics` / `videos` / `error_*` |
| `first_attempt_*` 等 6 项 | 一律 `null`，留给上层填 |

Tool 侧输出固定七字段（必须与 Skill 的 `gateway.yaml` `output_schema` 一一对应）：
`run_id / status / completed_episodes / total_episodes / success_rate / result_file / failure_summary`。

## 跑

```bash
# 依赖（Linux / RoboDojo conda env 内；Isaac Sim 5.1 钉 numpy 1.x）
pip install -e .        # 或 uv sync --extra dev
pytest -q

# autorun（默认）：起来 → 握手 → 跑完配置里的批次 → 退出
EVAL_CONFIG=<abs>/config.yaml \
ROBODOJO_ROOT=/abs/path/RoboDojo \
PYTHONPATH=/abs/path/RoboDojo/XPolicyLab \
LD_LIBRARY_PATH=<ROBODOJO_ENV>/lib \
OMNI_KIT_ACCEPT_EULA=YES \
TMPDIR=<用户可写目录> \
<ROBODOJO_ENV>/bin/python -u main.py

# serve：config.yaml 设 serve: true，dataflow 里加 gateway 与 tool_in/tool_out
```

两节点闭环见 [dataflow.example.yaml](dataflow.example.yaml)；真正生效的拓扑在 Skill
Bundle 的 `profiles/<p>/dataflow.yaml`（`path` 换成 `${FORGE_RUNTIME_BIN}/<entrypoint>`）。

## 与旧范式（`PhyAgentOS-Repo`）的差异

| 维度 | 旧仓 | 本仓 |
| --- | --- | --- |
| 驱动方式 | 编排方发 `eval_command`（JSON 文本通道） | dora 数据面 + 标准 `policy_command`；Agent 走 Tool API |
| 控制面 | 无 Endpoint / 无 Tool API | `benchmark.controller`：`describe`(Query) + `run`(Session) |
| 消息载体 | `messages.py` 手抄 4 个 Arrow 类 | `forge_msgs` 直接 import |
| 握手方向 | 策略**主动推** `ready` | 评测端**主动拉** `describe` |
| reset 回执 | 自定义 `reset_ack` 字段 | 标准 `PolicyCommandStatus(status=done)` |
| 结果 schema | 自定义 `episode_result` / `batch_result` | `benchmark_execution_result_v1` + `primary_metric`/`per_task`/`protocol` |
| 批次入口 | `eval_command.run` 参数 | 配置（autorun）或 Session 参数（serve） |
| 调度 | `batch.py` + `episode_service.py`（61 KB 单文件） | `_core/runner.py`（状态机）+ `_core/node.py`（循环） |
| 配置 | env + 命令字段混用 | 一个 YAML（`config.example.yaml` 全字段注释） |
| 环境口径 | 原样 | **原样**（`adapters/robodojo_env.py` 逐字搬） |

**保留的旧范式能力**（参照实现 LIBERO 没有，本仓刻意留着）：看门狗 + 放弃上限、
`reset` 回执门控首帧、`obs_meta` 序号、逐相机录像、结果原子写、`protocol` 诊断字段。

## 已知边界

1. **Python 3.10 未验证**（最大风险）。参考实现是 `>=3.12`，而 RoboDojo 的 Isaac Sim
   5.1 环境钉 py3.10、numpy 1.x、pyarrow<25。上机第一件事是验证 py3.10 能安装并
   import `forge-msgs==1.2.0` + `forge-tool[dora]==1.0.0`：
   ```bash
   python -c "import forge_msgs, forge_tool, forge_tool.dora; print('ok')"
   ```
   装不上时的退路：**(a)** 给 forge 1.2 做 py310 兼容分支；**(b)** py3.12 外壳
   （Tool 面）+ py3.10 子进程（Isaac）两段式；**(c)** 放弃 serve，只做数据面。
2. **serve 模式未实跑**（本机无 `forge_tool`）。首次上机按三步验收：
   `describe` → `run` 1 task × 1 layout × 1 run → `stop`。重点看
   `endpoint.registry.response` 是否被 acknowledge（否则 `ready` 永远 false）。
3. **静态表只覆盖 arx_x5**（joint 14 / ee 16 / obs 28）。接别的机器人在
   `adapters/robodojo_adapter.py` 的 `KNOWN_ROBOTS` 登记维度，否则启动期就报错
   （刻意 fail fast，而不是让握手带着错的期望值通过）。
4. **`init_states_per_task` 是预估值**：真实布局清单以 `Assets/Eval_Layout` 为准，
   `reset_episode` 时按真实清单解析，越界会明确报错。
5. **`benchmark_status` / `benchmark_result` 不是 forge-msgs 协议**，是 Skill 内约定
   （与 LIBERO 同构）。Agent 看到的是 Tool API 的 `describe` / `run` 结果。
6. **录像依赖 cv2**；缺 cv2 时自动降级并打日志，不影响评测。

## 移植说明

| 本仓 | 旧仓 | 是否改动 |
| --- | --- | --- |
| `adapters/robodojo_env.py` | `nodes/benchmarks/robodojo_eval/robodojo_env.py` | **逐字未改** |
| `adapters/episode_recorder.py` | `nodes/benchmarks/robodojo_eval/episode_recorder.py` | **逐字未改** |
| `bench_tool/descriptor.py`、`bench_tool/lease.py` | `benchmark-libero/bench_tool/` 同名文件 | 逐字搬（与 benchmark 无关的通用件） |
| `_core/config.py`、`_core/result.py` | `benchmark-libero/_core/` 同名文件 | 搬 + 针对 RoboDojo 扩展（`chunk_end`、`videos`、`protocol`、`per_task`） |
| `_core/runner.py`、`_core/session.py`、`_core/node.py` | `benchmark-libero/_core/` | 重写（RoboDojo 的 reset 回执/看门狗/指令时序） |
| `handshake/*`、`adapters/robodojo_adapter.py`、`bench_tool/{endpoints,invocations,node,result_shape}.py`、`main.py`、`config.py` | 旧仓 `handshake.py` / `batch.py` / `episode_service.py` / `main.py` | 重写（协议层换代） |
