# deploy —— 把三节点数据流跑起来

这里放的是**部署期脚本**（不进运行时），解决"每次手改 dataflow 都会出错"的问题。
所有脚本都是纯标准库 + `pyyaml`，可以在任意 Python 3.11+ 下跑。

## 典型顺序

```bash
# 0) 准备：gateway / 评测环境 / 策略环境 / 本地 VLM 服务（见各自 README）
#    - 评测：  robodojo-benchmark
#    - 策略：  rekep-runner
#    - VLM：   rekep-runner/tools/vlm_server.py

# 1) 配置策略与评测节点的 env（唯一入口，别手改 YAML）
python deploy/configure_policy_node.py smoke/dataflow.yaml \
    --vlm-base-url http://127.0.0.1:8010/v1 \
    --vlm-model qwen3-vl-4b \
    --plan-source vlm

# 2) 生成三节点闭环
python deploy/make_full_dataflow.py smoke

# 3) 校验（挡住踩过的四类坑）
python deploy/verify_env.py smoke/dataflow_full.yaml --expect-no-cache

# 4) 跑
cd smoke && dora run dataflow_full.yaml
```

## 三个脚本各自管什么

| 脚本 | 作用 | 失败会怎样 |
| --- | --- | --- |
| `configure_policy_node.py` | 覆盖策略节点 13 个 `REKEP_*` 键、把启动脚本换成 `run_policy_vlm.sh`、把 `BENCH_DEBUG` 写进**评测节点** | 漏键 → 客户端退回 `api.openai.com` / 写只读目录 / 重放旧计划 |
| `make_full_dataflow.py` | 从 `dataflow_serve.yaml` + `dataflow.yaml` 拼出 `dataflow_full.yaml`，接好 `policy/action` ↔ `bench/action` | 边没接 → 评测端一直等动作，最后 `policy_timeout` |
| `verify_env.py` | 静态校验：节点齐全、关键 env 落在正确节点、计划回放是否意外开启 | 只报错不改文件，可安全放进 CI |

## 为什么必须用脚本

`dataflow.yaml` 里策略节点的 env 有强耦合：`REKEP_REF_RUNTIME` 必须以**可写**目录为准
（仓库默认的 `/data2/...` 是只读的），`REKEP_VLM_*` 必须覆盖到启动脚本的默认值，
`BENCH_DEBUG` 必须落在**评测节点**（worker 由它 spawn）。

这些键只要错一个，症状都很隐蔽：

| 症状 | 真实原因 |
| --- | --- |
| `VLM request failed ... api.openai.com: Network is unreachable` | 策略节点用了 `run_policy.sh` |
| `PermissionError: /data2/.../rekep-runtime` | `REKEP_REF_RUNTIME` 缺失 |
| 逐步诊断日志全空 | `BENCH_DEBUG` 写到了策略节点 |
| 换了任务却还跑旧计划 | `REKEP_PLAN_CACHE` 没清 |
