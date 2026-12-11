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
