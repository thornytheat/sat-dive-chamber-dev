> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Saturation Diving Chamber Assignment (`sat_dive_chamber`)

面向职业饱和潜水作业班组与氦氧减压舱位分片调度场景的纯 Python 3.11 标准库微批聚合与排序引擎。系统在单条流、微批、全批、乱序、跨舱分片及含维护锁定/占位掩码输入下保持舱位排序与模型权重更新的严格数值一致，并通过 SQLite WAL 账本提供版本乐观并发、幂等去重与延迟钟次撤回能力。

## 本地运行与探测

无需安装第三方包或外部数据库，直接使用本地 Python 3.11+ 运行测试与诊断命令：

```bash
# 运行标准库全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 使用 pytest 运行全量测试
pytest -q

# 运行示例舱位数据演示（输出结构化 JSON 诊断）
PYTHONPATH=src python3 -m sat_dive_chamber.cli demo

# 运行微批吞吐、P95 延迟与线性内存基准测试
PYTHONPATH=src python3 -m sat_dive_chamber.cli bench --items 64 --batches 8

# 运行 6 种切分模式等价性校验与过期版本/延迟撤回故障回放
PYTHONPATH=src python3 -m sat_dive_chamber.cli fault-replay

# 本地启动标准库 HTTP 服务
PYTHONPATH=src python3 -m sat_dive_chamber.cli serve --host 127.0.0.1 --port 8080
```

## 架构与模块划分

代码按有向无环依赖组织为 7 个独立业务子包（位于 `src/sat_dive_chamber/`），跨模块仅通过公开契约与服务入口交互：

| 子包名称 | 职责范围 |
| --- | --- |
| `diver_bell_intake` | 潜水钟班组与减压舱位候选切分、作业班次因果时间截断、维护锁定/占位槽位零贡献隔离、舱位规范排序 |
| `heliox_depth_norm` | 居住深度（bar）、氧分压（PPO2）、钟次时长与累计减压时长的锚点平移中心矩标准化、零方差/空舱保护与极端 CNS 负载置信加权 |
| `oxygen_tox_guard` | 高氧/CO2 洗涤器异常舱位平滑衰减与隔离门控、极值生理风险对数域归一化、过期潜水表版本拒绝 |
| `habitat_bay_reduce` | 基于 `10^12` 固定比例整数的二叉树跨舱归约，保证顺序/批大小/分片/填充严格等价并支持精确延迟钟次撤回 |
| `deco_rank_accum` | 减压舱位指派排序微批梯度累积、L2 范数上限裁剪、饱和作业周期学习率衰减与潜水表版本围栏 |
| `chamber_wal_vault` | SQLite WAL 账本（`chamber_versions`、`bell_commits`、`tox_holds`），实现 `BEGIN IMMEDIATE` 乐观并发、幂等提交、撤回与回滚隔离 |
| `dive_equiv_bench` | 单条/微批/全批/乱序/多舱分片/含掩码 6 模式等价性验证器与 `tracemalloc` O(N) 线性内存基线探测 |

## HTTP API 接口

服务基于标准库 `http.server.ThreadingHTTPServer` 提供 JSON 接口：

- `GET /healthz`：存活探测，返回当前 WAL 活跃版本号与潜水表版本。
- `GET /routes`：列出服务全部可用路由及说明。
- `POST /api/v1/chamber/commit`：提交一个潜水钟班次批次，执行因果筛选、标准化、风险门控、整数归约、梯度更新并原子写入 WAL 账本。
- `GET /api/v1/chamber/versions`：查询历史版本快照、当前排序模型权重及生效中的高氧/CO2 舱位隔离记录。
- `POST /api/v1/chamber/rollback`：将 WAL 账本回滚至指定目标版本，并同步重置下游归约与梯度缓冲状态。
- `POST /api/v1/chamber/retract`：按 `dive_shift_id` 撤回延迟作废的潜水钟班次，仅精确剔除该班次的 `10^12` 定标整数贡献；撤回末班不清空舱位、撤回早班不作废后续班次，撤回后的汇总与权重等同该班从未提交。
- `GET /api/v1/chamber/handover?deadline_ms=50&expected_generation=N`：有时限的交班查询。读取物化账本视图（O(1)，千班不退化），与撤回串行化，绝不返回含作废班的旧结果；并发推进由系统裁定（`adjudicated`），超时返回 `503` 且 `usable=false`。

## 演进方向（Phase 2）

当前实现聚焦单船多舱位场景的确定性微批聚合核心，后续可按以下方向自然扩展：

1. **多船跨母船舱位协同调度**：引入母船标识维度与跨船转运耗时惩罚项，支持多艘饱和潜水支持船之间的减压舱位联合推荐。
2. **动态混合气组分曲线支持**：在 `heliox_depth_norm` 与 `oxygen_tox_guard` 中增加氦/氮/氧三元混合气切换阶段的分段生理阈值表。
3. **账本增量快照压缩**：针对长周期饱和作业（>28 天），在 `chamber_wal_vault` 中增加已归档历史版本的冷热分层压缩导出。

## 容器化部署（可选）

如需以容器方式启动服务（默认将容器 8080 端口映射至宿主机 18444 端口）：

```bash
docker compose up -d --build
docker compose down
```
