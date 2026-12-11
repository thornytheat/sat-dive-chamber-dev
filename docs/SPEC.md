# 接口与数据契约规范 (`sat_dive_chamber`)

## 1. 核心输入记录 (`BellRunRecord`)

| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `dive_shift_id` | `str` | 饱和潜水作业班次编号 |
| `bell_id` | `str` | 潜水钟编号 |
| `habitat_bay` | `str` | 目标氦氧减压居住舱编号（分片键） |
| `crew_id` | `str` | 潜水员或班组成员标识 |
| `event_ts` | `int` | 遥测事件 Unix 秒级时间戳 |
| `storage_depth_bar` | `float` | 居住存储深度压力（bar） |
| `ppo2_bar` | `float` | 舱内/呼吸气氧分压（bar） |
| `bell_run_hours` | `float` | 单次出钟作业时长（小时） |
| `cum_deco_hours` | `float` | 累计已执行减压时长（小时） |
| `cns_load_pct` | `float` | 中枢神经系统氧中毒累计负载（%） |
| `co2_scrub_ppm` | `float` | 舱内 CO2 洗涤器出口读数（ppm） |
| `chamber_slot_score` | `float` | 初始舱位调度推荐基线分 |
| `is_maintenance_lock` | `bool` | 舱位维护锁定掩码（为真时零贡献剔除） |
| `is_padding` | `bool` | 批填充占位掩码（为真时零贡献剔除） |
| `table_version` | `int` | 对应减压潜水表版本号 |

## 2. HTTP API 契约

### 2.1 `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "sat_dive_chamber",
  "head_version": 1,
  "table_version": 3
}
```

### 2.2 `GET /routes`
返回 `200 OK`，列出全部 HTTP 路由元数据数组 `routes`。

### 2.3 `POST /api/v1/chamber/commit`
请求体：
```json
{
  "dive_shift_id": "DSV-2026-S01",
  "idempotency_key": "shift-01-commit",
  "cutoff_ts": 1733745600,
  "expected_version": 0,
  "micro_batch_size": 4,
  "records": []
}
```
响应：
- `200 OK`：返回新版本号、规范排序 `ranked_bays`、`dyadic_digest`、更新后 `weights`、剔除统计与高氧隔离列表；重复 `idempotency_key` 返回 `idempotent_replay: true`。
- `400 Bad Request`：请求体缺少必填字段或 JSON 格式错误。
- `409 Conflict`：`expected_version` 与 WAL 活跃头版本不一致，触发乐观并发拒绝且不修改模型权重。

### 2.4 `GET /api/v1/chamber/versions`
返回 `200 OK`，包含 `head_version`、`table_version`、`accumulator_weights`、`versions` 列表及 `active_tox_holds` 列表。

### 2.5 `POST /api/v1/chamber/rollback`
请求体：`{"target_version": 1}`。返回 `200 OK` 与回滚后的版本、恢复权重、清理提交键及释放的毒性隔离数。

### 2.6 `POST /api/v1/chamber/retract`
请求体：`{"dive_shift_id": "DSV-2026-S02"}`。返回 `200 OK` 与撤回后重算摘要、恢复版本与回滚后权重。

撤回语义（精确剔除，不影响其它班次）：
- 仅剔除目标 `dive_shift_id` 贡献的 `10^12` 定标整数，**不会清空舱位汇总**：撤回末班后，更早班次的舱位与排序原样保留。
- **不会作废后续班次**：撤回早班时，晚于它的班次仍保持 `ACTIVE`；仅目标班次的版本被置为 `RETRACTED`。
- 撤回后 `post_retract_ranked_bays`、`post_retract_digest`、`restored_weights`、`restored_step_index` 与本班次**从未提交**时完全一致（权重按存活班次确定性重放，学习率节奏同步重放）。
- 目标班次的 `idempotency_key` 被加墓碑后缀释放，可用于之后的干净重提；其高氧/CO2 隔离记录被释放。
- 潜水表版本是外部配置，撤回不使表版本回退。

### 2.7 `GET /api/v1/chamber/handover`
交班查询：为下一班排舱提供一份**有时限、可裁决**的一致视图。查询参数：

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `deadline_ms` | `float` | `50` | 硬时限（毫秒）。超时返回 `503` 且 `usable=false`。 |
| `expected_generation` | `int` | 空 | 调用方上次看到的账本代际；若已被并发撤回推进，由系统裁定。 |

返回 `200 OK`（`usable=true`）：

```json
{
  "usable": true,
  "status": "ok",
  "generation": 12,
  "head_version": 12,
  "table_version": 3,
  "step_index": 12,
  "weights": [0.2992, 0.2494, 0.1996, 0.2494],
  "ranked_bays": [],
  "active_count": 37,
  "global_mean_score": 0.61,
  "dyadic_digest": "…",
  "active_tox_holds": [],
  "held_bay_count": 0,
  "adjudicated": false,
  "timed_out": false,
  "elapsed_ms": 0.08
}
```

- 含作废班次的结果会误导排舱：查询读取账本**物化的单一 `ledger_state` 行**，并以 `BEGIN IMMEDIATE` 与撤回串行化；因此要么看到撤回后的干净代际，要么在时限内返回 `503 / usable=false`，**绝不返回仍含作废班的混合视图**。
- 并发撤回推进了 `generation` 时，系统裁定以最新权威代际作为可用结果并置 `adjudicated=true`（`status="adjudicated"`），调用方不得沿用旧视图。
- 交班查询的成本与班次数无关（O(1)）：千班后时延与峰值内存不随账本规模增长。

`503 Service Unavailable`：无法在时限内取得可信视图，返回 `usable=false` 快照，调用方应重试或转备。

## 3. SQLite WAL 表结构

- `chamber_versions`：版本主键 `version_id`、`table_version`、`step_index`、`idempotency_key (UNIQUE)`、`dive_shift_id`、定标整数得分/权重、`dyadic_digest`、`ranked_bays_json`、`weights_json`、`status`（`ACTIVE`/`RETRACTED`/`ROLLED_BACK`）、`shift_bay_states_json`（该班次精确 `10^12` 舱位聚合）、`bay_assessments_json`（该班次全部舱位评估，用于重建隔离状态）。
- `bell_commits`：提交日志 `commit_id`、外键 `version_id`、`idempotency_key (UNIQUE)`、`dive_shift_id`、`retracted` 标记。
- `tox_holds`：高氧/CO2 舱位隔离审计表 `hold_id`、外键 `version_id`、`habitat_bay`、`status`、`risk_score`、`reason`、`active` 标记。
- `ledger_state`：物化的当前账本状态（单行）`state_id`、`generation`、`head_version`、`table_version`、`step_index`、`weights_json`、`active_count`、`global_mean_score`、`dyadic_digest`、`ranked_bays_json`、`aggregate_json`、`holds_json`、`bay_status_json`。重启恢复与交班查询均只读此行。

## 4. CLI 子命令规范

- `python3 -m sat_dive_chamber.cli demo`：加载 `sample_data/` 样本数据并输出 JSON 诊断。
- `python3 -m sat_dive_chamber.cli bench --items 64 --batches 8`：输出 `throughput_items_per_sec`、`p95_ms`、`peak_memory_kb` 及 O(N) 内存验证结果。
- `python3 -m sat_dive_chamber.cli fault-replay`：执行 6 模式等价校验 + 过期潜水表拒绝 + 乐观并发冲突 + 延迟班次撤回故障演练。
- `python3 -m sat_dive_chamber.cli serve --host 0.0.0.0 --port 8080 [--db-path PATH]`：启动常驻 HTTP 服务；指定文件型 `--db-path` 时，进程重启后自动从账本恢复权重与交班视图。

## 5. Phase 2 扩展契约预留

- 预留 `vessel_id` 字段以支持多母船舱位联合推荐；
- 预留 `gas_mix_profile` 字段以支持三元混合气减压阶段切换。
