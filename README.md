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

### 三节点闭环（gateway + 评测 + 策略）怎么生成

接真实策略节点时，`dataflow` 里有 13 个强耦合的 `REKEP_*` 键，**不要手改 YAML**——用
[deploy/](deploy/README.md) 里的三个脚本，顺序是：

```bash
python deploy/configure_policy_node.py smoke/dataflow.yaml \
    --vlm-base-url http://127.0.0.1:8010/v1 --vlm-model qwen3-vl-4b --plan-source vlm
python deploy/make_full_dataflow.py smoke
python deploy/verify_env.py smoke/dataflow_full.yaml --expect-no-cache
cd smoke && dora run dataflow_full.yaml
```

这四个症状都来自"env 写错节点/漏键"，`verify_env.py` 会直接挡下来：

| 症状 | 原因 |
| --- | --- |
| `VLM request failed … api.openai.com: Network is unreachable` | 策略节点用了 `run_policy.sh`（不设 VLM env） |
| `PermissionError: /data2/.../rekep-runtime` | 缺 `REKEP_REF_RUNTIME` |
| 逐步诊断日志全空 | `BENCH_DEBUG` 写到了策略节点（worker 由评测节点 spawn） |
| 换任务仍跑旧计划 | `REKEP_PLAN_CACHE` 没清 |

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

## 上机验证记录（2026-11-30，pro5000 / zy2d，8×RTX PRO 5000）

### 环境事实（实测，不是推测）

| 项 | 实测值 | 结论 |
|---|---|---|
| RoboDojo env | Python **3.11.18**、isaacsim 5.1.0.0、isaaclab 0.54.2、dora-rs 0.4.1、numpy 1.26.0、pyarrow 16.1.0 | ✅ 与 Isaac 5.1 兼容 |
| `forge-msgs==1.2.0` | 纯 py wheel，装得上、`JointCommand/JointState/PolicyCommand/PolicyCommandStatus` 可导入 | ✅ |
| `forge-tool==1.0.0` / `forge-policy==1.0.1` | PyPI 元数据 **`Requires-Python >=3.12`** | ❌ **py3.11 装不上** |
| dora CLI | `0.4.1` + `dora-message 0.7.0` | ✅ 与框架基线一致 |

→ **决策 #2 的答案：autorun（数据面 + 握手）在 py3.11 可用；`serve` 模式在这台机上不可用**
（`bench_tool` 依赖 `forge_tool`）。退路就是当初列的 (c)/(d)：放弃 serve，或用 py3.12 外壳 + py3.11 子进程两段式。

### 已验证（真机、真 dora）

- 单测：**48 passed**（含需要 `forge_msgs` 的数据面路径：reset 回执→首帧→动作→记录→推进、
  动作名错配、策略 error 上报、迟到动作丢弃）
- 两节点 `dora run`（stub 环境 + 真 ReKep 策略）走通全链路：
  `describe 拉取 → 契约 → start → reset_scene → 回执 → reset_episode → set_instruction → 首帧 → 20 步 → 结果落盘`
- 结果 JSON 字段正确：`schema_version=benchmark_execution_result_v1`、
  `primary_metric={name:success_rate,value:1.0}`、
  `protocol={chunk_end_sentinels:20, dropped_actions:0, reset_ack_timeouts:0}`、
  `episodes[0]={success:True,num_steps:20,mean_policy_latency_ms:50.6}`

### 上机才发现并修掉的问题（本地单测覆盖不到）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 策略节点永远不出动作 | `process_event` 的 `if value is None: return` 写在 tick 分支**之前**；dora timer 的 tick **没有 payload** | tick 分支提到守卫之前 |
| 2 | 活校验抛 `AttributeError: accepted_action_spaces` | runner 把 adapter 当 env_view，但该属性只在 `snapshot` 上 | 协议补 `accepted_action_spaces` / `state_dim`，两个 adapter 都实现 |
| 3 | 校验失败后整批静默挂住 | `pre_episode_hook` 抛异常发生在"已 reset、未发首帧"，看门狗救不回来 | `_complete_reset` 捕获 → `fail_current(fatal=True)` |
| 4 | `Ignoring output obs_meta not in node's output list` | dataflow 的 `outputs` 漏声明 `obs_meta` | 补上（本文件已改） |
| 5 | 动作序号/看门狗计数不生效 | 同 #4 | 同 #4 |

### 阻断项：Isaac 在这台机上起不来（与本仓代码无关）

三种隔离（base python / bench venv / 干净 HOME）全部 **SIGSEGV（rc=139）**，py-spy 栈停在
`AppLauncher._create_app → SimulationApp._start_app`。旁证：kangning 最后一次 RoboDojo 运行是
**11-12，状态 `STOPPED — load check failed`**；同机另一位用户在跑的是 cp312 的 Isaac 环境。
若要继续，需要先修 Isaac/驱动（`nvidia-smi` 报 580.126.20；Kit 日志里 Vulkan 段 `Driver Version: 0`）。

### 无 Isaac 的冒烟工具（本仓新增）

```bash
# stub 环境节点（假 env，产生真实形状的观测），用于协议冒烟
STUB_STEPS=20 python -u tools/autorun_stub.py --config <abs>/stub_bench.yaml
```

它会诚实报告"这不是评测"：分数恒为 1.0，用途是验 dora/握手/锁步/落盘。

### 真回合已跑通（同一台机，2026-11-30 11:55）

`arrange_largest_number` × layout 0，真 Isaac + 真 ReKep 策略：

```
Isaac Sim 已启动 (device=cuda:4, headless, cameras enabled)
RoboDojo env 已创建 → describe → 契约 → reset_scene → 回执
本任务 step_lim = 1050
scene_objects: 9 个实例，样例 {'name': 'number_2_1', ...}
[rekep] 规划完成 stages=2 ｜ snapshot objects: number_2_1, number_8_2, number_7_3, number_0_4
env0 step: 1/1050 … 1050/1050 → 结果落盘
```

结果：`success_rate=0.0`、`num_steps=1050`、`termination=failed`、
`protocol.chunk_end_sentinels=1050`（每个动作都带哨兵）、
`mean_policy_latency_ms=17.9`。**分数低是策略能力问题**（模板规划 + 只驱动左臂），不是链路问题。

### 两个部署坑（卡了很久，写下来）

1. **`libEGL.so.1` 缺失会让 Isaac 在 `_start_app` 里 SIGSEGV（rc=139）**，报错信息完全指不到它。
   这台机上该库只在某个 conda env 里：
   `/data2/kangning/envs/robodojo_fastwam_20261022_v2_local/lib/libEGL.so.1`
   → 加进 bench 节点的 `LD_LIBRARY_PATH` 后 Isaac 正常启动。
   （同一目录对策略侧也是必需的：ReKep 参考实现的 `open3d` 依赖它。）
2. **`ROBODOJO_ROOT` 必须可写**：官方链路会往 `<ROOT>/eval_result/...` 写原生结果。
   若 root 是别人的只读 checkout，用**软链 farm** 造一个自己的 root：

   ```bash
   mkdir -p ~/rr/RoboDojo/eval_result
   for e in /path/to/readonly/RoboDojo/*; do
     [ "$(basename "$e")" = eval_result ] && continue
     ln -sfn "$e" ~/rr/RoboDojo/$(basename "$e")
   done
   ```
   `env.global_configs.ROOT_DIR` 用 `abspath(__file__)`（**不解析软链**），所以会正确落到新 root。

### 步数口径（已修，2026-11-30）

实际预算 = **`min(cfg.max_steps, env.step_lim)`**；触达预算时本集记 `terminated=timed_out`
（算失败），批次继续。每集 `metrics` 里同时记录三个值：`max_steps_requested` /
`env_step_lim` / `effective_max_steps`（旧仓的"步数三值"口径）。

真机验证：`max_steps=30` + 环境 `step_lim=1050` →

```
本任务 step_lim = 1050
步数预算 = 30（max_steps=30, env_step_lim=1050）
env0 step: 1/1050 … 30/1050
触及步数预算 30 → timed_out
episode 结束：success=False termination=timed_out steps=30
```

### serve 模式在 py3.11 的可行性（已量化）

`forge_tool==1.0.0` 用了 **14 处 PEP 695 `type X = ...`**（4 个文件）+ **1 处泛型函数
`def _construct[T](...)`**（`wire/messages.py`）。`--ignore-requires-python` 能装进去，
但 import 直接 `SyntaxError`。

我实测过打补丁：把 14 个别名改成 `X = ...` 后，剩下的泛型函数仍需改写（`def f[T](...)`
去参数化会牵动注解里的 `T`），**而且每次升级 forge 都要重打**。
→ 结论：**不做补丁**。serve 走 py3.12 外壳（`bench_tool` 在 py3.12 进程、通过本地 IPC
驱动 py3.11 的 Isaac 子进程），或向上游提 py3.11 兼容改法。
数据面（`forge_msgs` + 握手）在 py3.11 已验证可用。

### serve 的 py3.12 / py3.11 拆分（已实现，2026-12-01）

**不拆 dora 节点**——把进程边界落在 **adapter** 上（它是唯一需要 Isaac 的部分）：

```
dora node「robodojo_eval」(py3.12, 装得了 forge_tool)
├── bench_tool：Tool 协议 / 调用表 / 租约 / 7 字段结果
├── _core.runner + 数据面（proprio_state / image / policy_command / action）
└── RemoteAdapter ──Unix socket──▶ isaac_worker (py3.11, Isaac Sim + RoboDojoSession)
```

跨进程只有 adapter 的 7 个方法；观测在 worker 侧转好再回传（`_core/remote.py`：
JSON 头 + 裸字节 blob，图像不走 base64）。**dataflow 与 runner 一行都不用改。**

配置两个键：

```yaml
remote_isaac: true
isaac_worker_python: /data1/liuyi/rr-envs/bench/bin/python   # py3.11 + isaacsim
```

实测（pro5000，真 Isaac）：

```
[ipc] 连接完成 44.5s          ← Isaac 冷启动
[ipc] reset 63.2s            ← 3 路 480×640 图像 + 28 维状态 + 真任务指令 + step_lim=1050
[ipc] step 0: 0.25s / step 1: 0.20s / step 2: 0.16s   ← IPC 开销很小
[ipc] close 2.9s
```

两个坑记下来：

- worker 的 `sys.path` 必须同时有 `ROBODOJO_ROOT` 和 `<ROOT>/XPolicyLab`——官方
  `src/eval_client` 依赖 `XPolicyLab/client_server`，少了就 `ModuleNotFoundError: client_server`；
- **`ee` 动作不能全零**：arx_x5 的位姿含四元数，全零会被官方 IK 拒
  （`Found zero norm quaternions`）。测试/冒烟要用"保持当前位姿"的动作。

### serve 层验收（真 forge_tool，10 项全绿）

`bench_tool/tests/test_serve_loop.py` 用假 node + StubAdapter 驱动状态机，覆盖：
注册 → registry 应答（ack 后 `lease.pending is None`）→ `describe` 返回能力快照 →
`run` 被接受 → 跑完批次 → 7 字段结果 → 忙时拒绝（`FORGE_ENDPOINT_CAPACITY`）→
超计划上限拒绝（`max_total_episodes`）→ 空闲动作丢弃 → 二次 run → 关闭。

7 字段契约（`ToolResult.outputs`，下游 Agent 唯一看得见的东西）：

```python
{"run_id", "status", "total_episodes", "completed_episodes",
 "success_rate", "result_file", "failure_summary"}
```

### 真 gateway 联调（2026-12-01）：节点侧就绪，gateway 制品不全

在真 dataflow（`gateway` + `bench`）里，serve 节点正常起来并宣告端点：

```
[robodojo_bench] 配置：... serve=True remote_isaac=True
[robodojo_bench] serve 模式：benchmark=robodojo suite=arrange_largest_number
                 1 个 task，endpoint benchmark.controller 等 tool_in
```

但机上的 `gateway-1.1.1-linux-x86_64.tar.gz` **只有 `gateway` 一个文件**（缺
`forge_gateway/resources/static`），PyInstaller 解包后立刻失败：

```
gateway startup failed: Directory '/tmp/_MEI.../forge_gateway/resources/static'
does not exist
```

→ 这是**制品打包缺陷**，不是节点问题。要跑通 HTTP 调用需要一个完整的 gateway
包（或直接 `pip install forge_gateway` 用源码版）。

**已解决（2026-12-01）**：gateway 源码在 `具身智能/forge_gateway-master.zip`
（不是 `PhyAgentOS-core`——那里面只有文档、`ForgeToolClient` 和 `paos forge-node`
命令；网关实现是独立仓 `adapter-forge-gateway`）。从源码跑通的全过程：

```bash
# 1) 单独 venv（网关要 forge-msgs 1.3.0，与 bench 环境的 1.2.0 隔离）
uv venv --python 3.12 /path/rr-envs/gateway
uv pip install --python /path/rr-envs/gateway/bin/python \
  "forge-msgs==1.3.0" forge-common fastapi 'uvicorn[standard]' \
  opencv-python-headless pillow pyyaml httpx 'dora-rs==0.4.1' click

# 2) 用绝对路径的 main.py 所在目录做 PYTHONPATH（源码自带 forge_tool）
cat > run_gateway.sh <<'SH'
#!/bin/bash
export PYTHONPATH=/path/forge_gateway_src/src${PYTHONPATH:+:$PYTHONPATH}
exec /path/rr-envs/gateway/bin/python -m forge_gateway "$@"
SH
```

**接线的关键**（踩了两个坑）：

```yaml
- id: gateway
  inputs:
    tick: dora/timer/millis/50
    bench_tool_in: bench/tool_out        # 网关从端点收
  outputs:
    - tool_response                       # 给 dora caller 用
    - bench_tool_out                      # ★ 网关往端点发（由 tools.providers 指定）
- id: bench
  inputs:
    tool_in: gateway/bench_tool_out       # ★ 必须接这个边，不是 tool_response
```

1. 网关通过 `tools.providers`（`{endpoint_id, input_id, output_id}`）找端点，
   **不是**靠 `endpoint.register` 自己找边；边名必须是 provider 里的 `output_id`。
2. 换 gateway 实例时**旧进程会占着端口**，表现为新节点 `address already in use`
   而 HTTP 仍打到旧实例（`/tools` 里 `available: false`）。先 `ss -ltnp | grep <port>`
   清干净再起。

实测（2 节点：gateway + serve 节点，`handshake: required` 且没有策略节点 →
`node_ready: false`，符合语义）：

```
GET  /tools                                  → 200，两个 tool available=True
POST /tools/benchmark.controller/describe:invoke
                                             → 200，13.9ms
{"ok":true,"data":{"response":{"outcome":"completed","status":"succeeded",
 "result":{"outputs":{"benchmark":"robodojo","suite":"arrange_largest_number",
 "tasks":[{"task_id":0,"num_init_states":1}],"action_spaces":["joint","ee"],
 "action_type":"ee","state_dim":28,"cameras":[...]}}}}}
```

这就是"Agent 一句话启动评测"所需的最后一跳：**HTTP → gateway → dora 边 →
`bench_tool` → 7 字段结果 → HTTP**。

### 完整闭环已跑通（2026-12-01 18:46，三节点 + 真 Isaac + 真策略）

`gateway` + `bench`(serve，`remote_isaac: true`) + `policy`(ReKep，真 IK)：

```
18:47:02 bench 已发出 describe → policy 已应答（action_type=ee actions=16 state=28）
18:47:02 bench 收到策略契约：policy_id='default' extras=['scene_objects']
POST /tools/benchmark.run:invoke → 202（invocation_id=gateway-212deea3…）
phase: dispatching → running → completed（65s）
GET  /invocations/{id}/result → 200
{"run_id":"gateway-212deea3…","status":"succeeded","total_episodes":1,
 "completed_episodes":1,"success_rate":0.0,"result_file":"…","failure_summary":null}
```

落盘结果（同一份 `benchmark_execution_result_v1`）：

```
status=succeeded  episodes=1  timed_out=1  success_rate=0.0  elapsed_s=62.3
protocol: chunk_end_sentinels=20, chunk_end_from_policy=20, dropped_actions=0,
          reset_ack_timeouts=0, obs_republishes=0, policy_id=default
episode: num_steps=20, termination=timed_out, mean_policy_latency_ms=136.9
```

这条链路把三层同时证了：

| 层 | 证据 |
|---|---|
| Tool 面 | HTTP 202/200、invocation 状态机 `dispatching→running→completed`、7 字段结果 |
| 协议面 | 握手 `describe`→契约、`chunk_end_from_policy=20`（策略哨兵生效） |
| 运行时面 | py3.12(bench_tool) + py3.11(Isaac 子进程) + py3.12(策略) 三进程共存，同一个 dora dataflow |

### 换一个策略节点、评测代码零改动（2026-11-30 14:53 实测）

用 `operator-lerobot-runner` 作策略节点 + `lerobot/g05_robotwin20` 真权重（11 GB，
RoboTwin 域，零样本跑 RoboDojo），`handshake: optional` 接上：

```
本任务 step_lim = 1050
步数预算 = 120（max_steps=120, env_step_lim=1050）
env0 step: 1/1050 … 120/1050
episode 结束：success=False termination=timed_out steps=120 score=0.0000 latency=1148.0ms
结果落盘：results/arrange_largest_number_20261130-145604.json
```

结果里 `action_type=joint`、`timed_out_episodes=1`、`mean_policy_latency_ms=1148`。
**评测节点（`path`/`args`/代码）与前一个 ReKep 回合完全相同**，只有 dataflow 的 policy
节点段和 `BENCHMARK_CONFIG` 变了 —— 这就是"换策略不改评测代码"。

分数 0 是**域不匹配**的预期结果（RoboTwin 训练的 G05 跑 RoboDojo 任务）。

暴露的两个跨仓契约问题：

1. **`CUDA_VISIBLE_DEVICES` 与 `device_id` 双重索引**：设了 `CUDA_VISIBLE_DEVICES=4`
   之后进程内只剩 1 张卡，`device_id` 必须是 `0`。否则 Isaac/PhysX 报
   `cudaErrorInvalidDevice`（本次仍能跑，但物理上下文降级）。已在 `bench_joint.yaml` 修正。
2. **chunk 末哨兵是策略侧的责任，`operator-lerobot-runner` 不发**
   （本次 `protocol.chunk_end_sentinels=0`）。RoboDojo 的 `is_episode_end()` 会因此少被
   调用一次 → 成绩系统性偏低。接 chunk 类权重时：要么在策略节点补哨兵
   （`JointCommand.effort` 末动作填 `1.0`），要么接受该偏差并在报告里注明。

   **已解决（2026-11-30 21:34 实测）**：评测端新增 `chunk_size` 口径 ——
   策略哨兵优先，其次按 `chunk_size` 数，两者分别计数进结果：

   ```json
   "protocol": {
     "chunk_end_sentinels": 15,
     "chunk_end_from_policy": 0,
     "chunk_end_from_config": 15,
     "chunk_size": 8
   }
   ```

   同一个 G05 回合，修复前 `chunk_end_sentinels=0`，修复后 `=15`（120 步 / 8）。
   这样第三方 chunk 策略不必改代码也能对上官方口径，且"补了几次、从哪来"都能查。
