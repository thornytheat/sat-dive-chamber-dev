# 系统设计文档 (`sat_dive_chamber`)

## 1. 背景与数值对齐目标

在职业饱和潜水支持船（DSV）作业中，多个潜水钟班组按不同节拍上报居住深度、氧分压（PPO2）、单次出钟时长、累计减压时长、CNS 氧中毒负载以及 CO2 洗涤器读数。调度推荐引擎需要根据实时与微批遥测对各氦氧减压居住舱（Habitat Bay）进行适宜度排序，并增量更新排序权重。

朴素浮点在线聚合会在以下场景产生不可复现偏差：
- 不同微批切分尺寸或异步分片到达顺序改变浮点累加结合次序；
- 居住深度基准偏置较大时，直接计算平方均值减均值平方会发生有效数字抵消；
- 维护锁定舱位、占位填充槽位或晚到/超前时间戳记录渗入统计均值与梯度；
- 传感器突发极端高氧或 CO2 读数引起指数运算溢出或下溢；
- 延迟撤回钟次或账本版本回滚后，下游梯度缓冲区仍残留旧版本微批梯度。

## 2. 模块依赖拓扑（严格 DAG）

```text
Layer 0: diver_bell_intake
            |
            +-----------------------+
            v                       v
Layer 1: heliox_depth_norm     oxygen_tox_guard
            |                       |
            +-----------+-----------+
                        v
Layer 2:       habitat_bay_reduce
                        |
                        v
Layer 3:        deco_rank_accum
                        |
                        v
Layer 4:       chamber_wal_vault
                        |
Layer 5:        dive_equiv_bench  (独立验证层，调用 Layer 0..3 公开门面)
```

所有跨子包引用均限定在 `__init__.py`、`contracts.py` 与 `service.py` 公开接口内，避免循环依赖与隐式全局状态。

## 3. 核心数值不变量机制

### 3.1 因果截断与掩码零贡献隔离 (`diver_bell_intake`)
- 任何 `event_ts > cutoff_ts` 的记录在入口阶段即被剔除，杜绝未来班次遥测泄漏至当前调度窗口。
- 带有 `is_padding=True`、`is_maintenance_lock=True`、哨兵标识（`PAD`、`LOCK`、`MAINT`、`NULL`）或非有限浮点值的记录被完全剥离，确保对均值、方差、排序分数与梯度均产生严格零贡献。
- 有效记录按规范复合键 `(habitat_bay, bell_id, crew_id, dive_shift_id, event_ts)` 稳定排序。

### 3.2 锚点平移中心矩与安全置信加权 (`heliox_depth_norm`)
- 每个分片以规范最小值为锚点，在高精度十进制上下文中计算平移偏差 `delta = x - anchor` 的一阶与二阶和；跨分片合并时通过精确锚点重基准公式合并，既消除大偏置下的有效数字抵消，又保证任意分片合并顺序的严格结合律与交换律。
- 当舱位为空或方差低于 `variance_floor` 时输出零中心化特征（`z = 0.0`），避免除零与 `NaN`。
- CNS 负载权重及批内分布采用最大值平移后的对数域指数稳定形式计算，极端正负输入均严格保持有限且在有效概率区间内。

### 3.3 固定比例整数二叉树归约与精确撤回 (`habitat_bay_reduce`)
- 将候选适宜度得分、风险权重、原始槽位得分及 4 维排序梯度统一量化至 `10^12` 固定比例整数（半偶舍入）。
- 舱内叶子节点按规范记录键排序后以平衡成对二叉树逐层相加，跨舱与跨分片合并直接执行精确任意精度整数加法，从数学上保证单条、微批、全批、乱序、多舱分片与含填充输入得到比特级一致的归约结果与 SHA-256 摘要。
- 延迟钟次撤回直接按对应记录的 `10^12` 整数精确相减，撤回后状态与该记录从未到达时完全一致。

### 3.4 梯度裁剪、版本围栏与回滚隔离 (`deco_rank_accum` + `chamber_wal_vault`)
- 微批梯度以 `10^12` 精确整数暂存，执行 `flush_step` 时统一按有效样本数均值化、使用 `math.hypot` 执行防溢出 L2 范数裁剪，并应用饱和作业周期衰减学习率。
- 任何携带过期 `table_version` 的微批在 `oxygen_tox_guard` 与 `deco_rank_accum` 双层均被拒绝，不会污染权重与缓冲。
- `chamber_wal_vault` 在 SQLite WAL 模式下使用 `BEGIN IMMEDIATE` 事务校验 `expected_version`，支持幂等键重放；发生回滚或班次撤回时，`pipeline.py` 从账本重建归约视图、门控版本与梯度缓冲区，彻底隔离脏状态。

### 3.5 精确班次撤回与存活语义 (`chamber_wal_vault` + `pipeline`)
- 每个 `chamber_versions` 行保存**该班次自身**的 `10^12` 定标舱位整数（`shift_bay_states_json`）。累计舱位汇总是各存活班次整数之和，存于 `ledger_state.aggregate_json`。
- 撤回某班次只做精确整数相减（等价于从累计汇总中剔除该班次的叶子节点），因此：
  - 撤回末班**不会清空舱位**——更早班次的舱位与排序原样保留；
  - 撤回早班**不会作废后续班次**——晚于它的班次仍为 `ACTIVE`，仅目标班次版本置 `RETRACTED`；
  - 撤回后的舱位汇总、`dyadic_digest`、排序权重与“该班次从未提交”严格一致。权重按存活班次从初始模型**确定性重放**（`_replay_weights`），连同学习率节奏一起对齐，而非从撤回前权重做增量回退。
- 目标班次的 `idempotency_key` 加墓碑后缀释放、隔离记录释放；潜水表版本作为外部配置不随撤回回退。

### 3.6 重启续跑一致性 (`pipeline` + `ledger_state`)
- 进程重启时 `ChamberAssignmentPipeline._restore_from_ledger()` 读取物化的 `ledger_state`：恢复 `weights`、`step_index`（即学习率节奏）、`table_version` 与累计舱位汇总。
- 未落账的微批梯度一律丢弃（仅已 `flush_step` 的已提交状态被物化），因此重启后续跑与连续运行的下一次排舱结果、权重、摘要严格逐位一致。
- 隔离记录（高氧/CO2 舱位状态）物化为**每舱最新评估**（`bay_status_json`），其规模受舱位数约束，不随班次数增长。

### 3.7 有时限的交班查询与并发裁定 (`chamber_wal_vault.handover`)
- 交班查询读单一物化 `ledger_state` 行，成本 O(1)：千班后时延与峰值内存不随账本规模增长。
- 撤回以 `BEGIN IMMEDIATE` 写事务串行化；交班查询同样以 `BEGIN IMMEDIATE` 进入，因此查询要么读到撤回**已提交后的干净代际**，要么在 `deadline_ms` 内以 `busy_timeout` 失败并返回 `usable=false`，绝不返回仍含作废班的旧视图。
- 查询携带 `expected_generation` 时，若并发撤回已推进 `generation`，由系统裁定以最新权威代际作为可用结果（`adjudicated=true`），调用方不得沿用旧视图。
- HTTP 层将交班路由放在全局路由锁之外，避免长写事务饿死有时限的查询。

## 4. Phase 2 演进边界

- 多船联合减压舱位池化调度与跨船转运代价建模；
- 深度分段式三元混合气（He-O2-N2）生理暴露曲线接入；
- 面向超长饱和作业周期的 WAL 历史版本归档与只读副本查询。
