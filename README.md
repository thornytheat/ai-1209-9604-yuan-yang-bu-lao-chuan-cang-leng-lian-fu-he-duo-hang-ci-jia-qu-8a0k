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

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m trawler_reefer_align.cli serve --host 0.0.0.0 --port 8000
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
  hold_reconcile_bench/    # 多模式等价性校验与 O(N) 内存吞吐基准
tests/                     # 8 个独立单元测试套件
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

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18363` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18363/healthz
docker compose down --remove-orphans -v
```
