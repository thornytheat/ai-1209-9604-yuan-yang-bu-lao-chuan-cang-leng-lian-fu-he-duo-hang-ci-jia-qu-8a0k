> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# trawler_reefer_align

远洋超低温金枪鱼船队多航次舱温与压缩机冷链负荷批处理回归系统（Python 3.11 纯标准库实现）。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m trawler_reefer_align.cli demo
PYTHONPATH=src python3 -m trawler_reefer_align.cli bench --items 400
PYTHONPATH=src python3 -m trawler_reefer_align.cli fault-replay
PYTHONPATH=src python3 -m trawler_reefer_align.cli load-summary

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m trawler_reefer_align.cli serve --host 0.0.0.0 --port 8000
```

## 船队负荷汇总与台账对账（fleet_load_summary）

从现有遥测接入与 SQLite WAL 台账入口交付**可复核的船队负荷汇总**：

- **空舱不占权重**：`EMPTY`/`PORT_STANDBY`/填充位/缺测哨兵槽位权重严格为零，追加任意垃圾空舱不改变基准统计与摘要指纹。
- **系统定边界、留证据**：按航次用中位数 + 稳健 MAD（一致性系数 1.4826）对 `target_kw`/盐水温度/载重三维算稳健 z 分；`|z| > strict_z(3.5)` 越界。刚开舱样本（`CHILL` 且舱内活跃序位 ≤ 2）仅在 `|z| ≤ grace_z(6.0)` 时给 `WARMUP_GRACE`，越 grace 线或非开舱样本一律 `QUARANTINED`；化霜温升超门限独立扣留。每条裁决带边界值、z 分与原因，全量进审计输出。
- **异常不改写正常舱结论**：基准均值/方差/载重仅由 `NORMAL` 舱计算；`WARMUP_GRACE` 与 `QUARANTINED` 单独计重并保留在隔离清单，不进入基准。
- **重跑/撤回/回滚后仍与台账一致**：摘要重放走与提交完全相同的 ingest→mask→fence→reduce→step 管线，逐提交比对 shard 摘要、计数与权重；幂等重放不改变指纹，撤回与版本回滚后按 ACTIVE 集合重建，对账差异逐条命名。
- **防护成本不突破现网上限**：`tracemalloc` 与计时包裹整段构建，默认上限 400 ms / 8192 KiB（400 帧实测约 84 ms / 1258 KiB），超限抛 `ResourceBudgetExceededError`（HTTP 509）。

```bash
PYTHONPATH=src python3 -m trawler_reefer_align.cli load-summary
curl -fsS http://127.0.0.1:8000/api/fleet/load-summary
```


## 核心能力

- **航次冷舱窗口切分与空位标记**：按航次评估时间窗精确截断未来报文，自动识别空舱、靠泊停航槽位与传感器缺测哨兵值，阻断非法非有限数与重复槽位冲突。
- **空舱严格零贡献与大偏置数值稳态**：在归一化与二阶矩统计阶段对零载重/填充槽位施加严格零权重掩蔽，采用锚点平移与尺度缩放防范超低温大偏置抵消及极值溢出。
- **跨船分片与切批确定性等价归约**：通过规范键排序与双精度补偿累加（及十进制高精折算），确保单航次逐条计算、微批、全量合批及乱序多船分片归约结果比特级或极高精度一致。
- **化霜浪涌门限与梯度范数裁剪**：结合化霜温升门控与残差衰减抑制异常浪涌，并基于全局梯度范数上限与步进衰减率稳定迭代回归权重。
- **SQLite WAL 标定台账与撤回回滚隔离**：内置 `PRAGMA journal_mode=WAL` 持久化账本，支持 `BEGIN IMMEDIATE` 乐观锁版本控制、幂等键去重、迟到航次报文撤回重算与标定版本回滚脏态隔离。

## 目录结构

```text
src/trawler_reefer_align/
  __init__.py
  coordinator.py           # 端到端船队回归编排与多模块协同
  http_api.py              # 标准库 ThreadingHTTPServer HTTP API
  cli.py                   # demo / bench / fault-replay / serve 命令行入口
  voyage_hold_ingest/      # 航次冷舱遥测接入、时间窗切分与空位标记
  empty_bay_mask/          # 盐水/制冷温差重标度、空位归零与零方差守卫
  reefer_load_reduce/      # 船队负荷特征确定性折叠与分片顺序等价归约
  compressor_decay_step/   # 压缩机占空比梯度累积、范数裁剪与衰减步进
  brine_spike_fence/       # 化霜浪涌门限、异常舱位衰减与版本隔离栅栏
  fleet_wal_store/         # SQLite WAL 标定台账、幂等提交、撤回与回滚
  fleet_load_summary/      # 稳健异常边界、开舱宽限裁决、船队汇总与台账对账
  hold_reconcile_bench/    # 多模式等价性校验与 O(N) 内存吞吐基准
tests/                     # 9 个独立单元测试套件
config/defaults.json       # 默认配置与标定基线
docs/SPEC.md               # 契约与接口规范
docs/DESIGN.md             # 架构设计与数值稳定性说明
```

## HTTP 接口

- `GET /healthz`：服务健康探针与当前标定版本摘要
- `GET /routes`：列出全部可用 HTTP 路由
- `POST /api/voyages/commit`：提交单航次或船队分片遥测并执行标定回归步进
- `POST /api/voyages/retract`：撤回迟到或异常航次分片并基于活跃分片重算状态
- `POST /api/calibration/rollback`：回滚至历史标定版本并隔离旧版本残留状态
- `GET /api/calibration/state`：查询当前活跃标定版本、锁修订号与回归权重向量
- `GET /api/reconcile/parity`：执行单条/微批/全批/乱序分片等价性校验并返回误差上界
- `GET /api/fleet/load-summary`：重放 ACTIVE 台账提交，输出带异常裁决、边界证据与对账结果的船队负荷汇总（资源超限时返回 509）

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18363` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18363/healthz
docker compose down --remove-orphans -v
```
