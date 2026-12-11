> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 湿法炼锌净化槽钴镍锑渣脱除率微批梯度累积与重排等价 (`zinc_leach`)

面向湿法炼锌多段置换净化车间（一段除铜镉、二段热酸除钴镍、三段精净化）的钴镍脱除率在线预测微批梯度累积与数值重排等价工程。项目完全基于 Python 3.11 标准库实现，利用 `10^9` 分辨率微单位定点数整数累加器与分组有序归并保证单条、微批、全批、乱序重排与停槽填充五种形态下完全一致，并依托 SQLite WAL 管理净化规则版本、检查点水位、迟到撤回与乐观锁并发提交。

## 快速开始（本机 Python 3.11 直跑）

在项目根目录直接执行单元测试与命令行工具（零第三方依赖）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
```

运行内置净化班次样例、线性性能基准与故障重放校验：

```bash
PYTHONPATH=src python3 -m zinc_leach.cli demo
PYTHONPATH=src python3 -m zinc_leach.cli bench --items 320 --batches 8
PYTHONPATH=src python3 -m zinc_leach.cli fault-replay
```

启动本机标准库 HTTP 服务：

```bash
PYTHONPATH=src python3 -m zinc_leach.cli serve --host 127.0.0.1 --port 8000
```

## 业务模块架构与依赖拓扑

全工程按 7 个独立子包分层组织，依赖方向严格无环（以 `electrowin_store` 为唯一状态底座）：

- `electrowin_store`：SQLite WAL 净化规则版本表、水位检查点快照、幂等重放账本、异常槽标记表与乐观锁回滚。
- `leach_intake`：多段净化槽浸出液微批切分、停槽占位填充掩码与采样时间窗归属校验。
- `impurity_scale`：锌粉加量/槽温/酸度/入槽钴镍浓度版本化缩放、大偏移稳定化与缺失哨兵隔离。
- `cell_aggregate`：基于 `10^9` 微单位定点数整数累加器按 `(stage_no, vessel_tag)` 分组有序归约。
- `cement_accum`：置换除杂脱除率微批定点整数梯度累积、双曲步进衰减与版本快照校验。
- `residue_gate`：返溶异常槽位（高出槽返溶钴/高氧化还原电位）降权隔离、高钴难处理原液长尾保留与安全阈裁决。
- `purity_reconcile`：除杂前后纯度指标对账、五态等价回放与 O(N) 吞吐和内存基准。

## 命令行与 HTTP 诊断接口

CLI `python3 -m zinc_leach.cli` 提供：

- `demo`：载入 `data/zinc_policy.json` 与 `data/zinc_batches.json`，输出净化槽分片聚合、返溶裁决与模型更新水位。
- `bench --items N --batches B`：执行线性吞吐、P95 单批耗时与 `tracemalloc` 峰值内存统计。
- `fault-replay`：执行五态等价验证、大基准偏移方差稳定性检查、迟到返溶槽撤回后的无脏态回滚重放，并追加三组对抗校验：多净化规则并行时单套回退对其余规则水位/返溶标记/重放账的隔离、重放中断失败后原版账保留与重算成功后脱除率对账同无故障重放一致、以及回退时机 `immediate`/`deferred` 决策与理由。
- `serve --host ... --port ...`：启动基于 `ThreadingHTTPServer` 的 HTTP 服务。

HTTP 接口清单：

- `GET /healthz`：服务健康探针与当前净化规则版本。
- `GET /routes`：查看已注册的 HTTP 端点列表。
- `POST /zinc/v1/policies`：登记新的净化工艺规则版本。
- `POST /zinc/v1/leach/execute`：执行微批聚合、返溶裁决、梯度步进并提交水位检查点。
- `GET /zinc/v1/leach/watermarks`：查询已提交水位检查点与标记返溶槽记录。
- `POST /zinc/v1/leach/retract-shard`：撤回迟到返溶槽分片并回滚至指定水位重算。
- `POST /zinc/v1/leach/equivalence`：对给定班次化验数据执行五态数值等价核验。

## 架构与规范文档

- 系统架构与二期扩展边界：[docs/DESIGN.md](docs/DESIGN.md)
- 数据契约、定点归约精度与并发控制规范：[docs/SPEC.md](docs/SPEC.md)

## 可选容器部署

如需通过容器运行服务（默认将宿主端口 `18515` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18515/healthz
docker compose down --remove-orphans
```
