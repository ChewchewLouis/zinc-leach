# 数据契约与数值规范 (`zinc_leach`)

## 1. 数据契约定义

### 1.1 净化工艺规则版本 (`PurifyPolicy`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `policy_tag` | `str` | 净化规则版本唯一标识 |
| `window_open_ts` | `int` | 合法班次化验时间窗起点（含） |
| `window_close_ts` | `int` | 合法班次化验时间窗终点（含），超过视为未来窗越界 |
| `assay_norms` | `dict[str, dict[str, float]]` | 指标参考中心 `ref`、跨度 `span` 与缺失标记 `null_marker` |
| `eta_zero` | `float` | 初始学习步长 |
| `decay_beta` | `float` | 双曲衰减系数（`eta = eta_zero / (1 + decay_beta * epoch)`） |
| `reg_alpha` | `float` | L2 正则系数 |
| `redissolve_co_limit` | `float` | 出槽返溶钴浓度上限（mg/L） |
| `orp_redissolve_ceiling` | `float` | 返溶氧化还原电位警戒上限（mV，越高越易返溶） |
| `high_cobalt_feed_threshold` | `float` | 高钴难处理原液保留阈值（mg/L） |
| `flagged_cell_weight_min` | `float` | 返溶异常槽降权下限 |

### 1.2 净化槽化验记录 (`LeachAssay`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `assay_id` | `str` | 化验单编号 |
| `stage_no` | `int` | 净化段号（1/2/3） |
| `vessel_tag` | `str` | 净化槽号 |
| `captured_ts` | `int` | 取样时间戳（秒） |
| `zinc_dust_g_l` | `float` | 锌粉添加量（g/L） |
| `cell_temp_c` | `float` | 槽温（℃） |
| `ph_acidity` | `float` | 浸出液 pH 值 |
| `feed_co_ni_mg_l` | `float` | 入槽钴镍总浓度（mg/L） |
| `redissolve_co_mg_l` | `float` | 出槽返溶钴浓度（mg/L） |
| `orp_mv` | `float` | 氧化还原电位（mV） |
| `removal_pct` | `float` | 目标钴镍脱除率（%） |
| `cell_offline` | `bool` | 停槽填充标记，为 `True` 时所有计算贡献严格为 0 |

## 2. 定点数值不变量规范

1. **五态重排与切分等价**：单条（`batch_limit=1`）、微批、全批、乱序重排与追加停槽填充记录五种模式下：
   - 有效化验计数严格相等；
   - 脱除率均值与方差绝对偏差 `<= 1e-12`；
   - 经 `10^9` 微单位整数累加并步进更新后的权重与偏置最大偏差 `<= 1e-12`。
2. **大偏移与极端尺度**：
   - 叠加 `1e9` 基准偏移后，锚点平移定点二阶矩方差与原始序列方差误差 `<= 1e-12`；
   - 面对 `1e120` 与 `1e-120` 极端化验值与零跨度通道，特征输出保持有限且不产生除零异常。
3. **停槽掩码与缺失隔离**：
   - `cell_offline=True` 或空槽名槽位对计数、均值、方差、梯度贡献严格为 `0`；
   - 命中 `null_marker` 或 `NaN`/`Inf` 的指标维度掩码置 `0`。

## 3. 持久化与并发状态契约

- 文件 SQLite 自动启用 `PRAGMA journal_mode=WAL`。
- **幂等重放**：相同 `replay_key` 重复执行直接返回已登记响应，不推进乐观锁版本。
- **乐观锁冲突**：提交水位或回滚水位均检查 `expected_version`，不匹配则抛出 `ConcurrentVersionError`。
- **版本快照绑定**：梯度引擎拒绝吸收 `policy_tag` 不一致或快照代次不匹配的微批。

### 3.1 多净化规则并行的状态隔离

- `registry_state` 只保留进程级单调修订号（`state_head()` 与健康探针沿用）；每条 `policy_tag` 在 `policy_state` 中拥有独立的乐观锁版本号与最新水位 `(version_no, latest_watermark_id)`。不同规则集的并行提交互不阻塞、互不覆盖版本。
- `cell_watermarks`、`flagged_cells`、`replay_ledger` 均带 `policy_tag`。单套回退 `rewind_watermark(target, expected_version, policy_tag=...)` 只在该规则谱系内：
  - 将本规则 `watermark_id > target` 的检查点置 `superseded=1`；
  - 删除本规则晚于目标水位的返溶标记与幂等重放账；
  - 目标水位必须属于该 `policy_tag`，否则拒绝。
  - 其余规则即使 `watermark_id` 自增序号交错，其水位、返溶标记与重放账原样保留。
- 不带 `policy_tag` 的 `rewind_watermark` 保留旧版全局语义，仅供既有入口与向后兼容使用；编排器撤回入口始终按规则限定作用域。
- 共享 SQLite 连接由 `ElectrowinRegistry` 内可重入锁串行化访问，支持 `ThreadingHTTPServer` 与线程池并行批次；并行批次的计算复杂度与内存特征沿用现版 O(N) 定点归约与基准预算，不随规则数复制全量账。

### 3.2 已发布规则不可改写

- `purify_policies.policy_tag` 是已发布规则版本的不可变身份：同一 `policy_tag` 提交完全相同的序列化体为幂等空操作；提交不同内容抛出 `PublishedPolicyImmutableError`（HTTP 映射 `409 published_policy_immutable`），原记录与 `saved_at` 不变。
- 规则修订必须以新 `policy_tag` 发布（如 `zn-purify-2026-v2`），不得 `INSERT OR REPLACE` 改写已发布规则。

### 3.3 重放失败保留原版账与对账等价

- `ZincPurifyOrchestrator.retract_shard_and_replay` 采用**先重算、后提交**：先基于回退目标检查点快照（目标 `0` 即零快照）无副作用地跑完切分、缩放、归约、返溶裁决、梯度步进与脱除率对账；任何计算异常都发生在写库之前。
- 重算成功后，`ElectrowinRegistry.replace_policy_lineage` 在**单个 SQLite 事务**内完成该规则的作用域回退与新水位/标记/重放账提交。事务失败整体回滚，原版水位、返溶标记与重放账保持不变，并写入 `retraction_replay_failed` 审计事件后原样抛出异常。
- 重算成功的结果（含 `mean_removal_pct`、`pre_mae`、`post_mae`、`error_reduced` 与斜率/偏置）必须与"无故障、直接对撤回后干净化验集执行"的参考重放逐项一致（数值偏差 `<= 1e-12`，契约测试要求精确相等）。

### 3.4 回退时机由系统决策并说明理由

- `InFlightBatchTracker` 按 `policy_tag` 统计在途批次（`execute_shift_batch` 的计算+提交临界区持有槽位）；`RollbackScheduler.decide` 输出 `RollbackTimingDecision`（含 `action`、`in_flight_batches`、中文 `reason`、时间戳与排空预算）。
- 无在途批次：决策 `immediate`，立即原子回退重算——不打断任何批次，错账即时更正。
- 存在同规则在途批次：决策 `deferred`，等待在途批次排空（默认 `drain_timeout_s=10`，HTTP 可用 `drain_timeout_s` 覆盖）后再执行 3.3 的原子替换，避免立即回退打断在途批次或使其乐观锁提交落到已回退谱系之上；排空后决策定稿为 `deferred_drained` 并记录等待毫秒数。
- 超过排空预算仍有在途批次：抛出 `RollbackDrainTimeoutError`（HTTP `503 rollback_drain_timeout`），在任何账变动之前中止，原版账保留，调用方可在批次排空后重试。
- 决策载荷随撤回结果 `rollback_decision` 返回，并写入 `watermark_rewound` 事件的 `info.rollback_decision`，形成可审计的"何时回退、为何这样回退"记录。
