# trawler_reefer_align 契约与接口规范

## 1. 数据契约（HoldTelemetry & CalibrationRule）

每条远洋渔船冷舱遥测记录包含以下核心字段：

| 字段 | 类型 | 约束与说明 |
|---|---|---|
| `voyage_id` | `str` | 非空航次编号，如 `"VY-2026-041"` |
| `vessel_id` | `str` | 非空渔船编号，如 `"TRW-702"` |
| `hold_slot` | `str` | 冷舱槽位编号，如 `"HOLD-A1"` |
| `seq_no` | `int` | 航次内单调序列号，`>= 0` |
| `epoch_sec` | `int` | 采集 UTC 秒级时间戳 |
| `hold_status` | `str` | `"LADEN"` / `"CHILL"` / `"DEFROST"` / `"EMPTY"` / `"PORT_STANDBY"` |
| `cargo_tons` | `float` | 舱内金枪鱼装载吨位，`>= 0.0` |
| `brine_temp_c` | `float` | 超低温盐水/蒸发盘管温度（℃），可为缺测哨兵 |
| `ambient_sea_c` | `float` | 海水/甲板环境温度（℃） |
| `compressor_duty` | `float` | 压缩机占空比 `[0.0, 1.0]` |
| `defrost_delta_c` | `float` | 化霜周期温升幅值（℃），`>= 0.0` |
| `target_kw` | `float` | 目标制冷压缩机负荷（kW） |
| `is_padding` | `bool` | 批处理对齐填充槽位标记 |

### 空位与缺测判定规则

满足以下任一条件时，记录被标记为非活跃槽位（`active = False`，`effective_weight = 0.0`）：
1. `is_padding is True`
2. `hold_status` 属于 `{"EMPTY", "PORT_STANDBY"}`
3. `cargo_tons <= 0.0`
4. `brine_temp_c`、`ambient_sea_c`、`compressor_duty` 或 `target_kw` 命中缺测哨兵值（如 `-999.0`、`-9999.0`、`-32768.0`）

非活跃槽位在特征归一化、方差统计、负荷归约与梯度更新中的贡献严格恒为零。

### 活跃记录边界校验

对于 `active = True` 的记录：
- 全部数值字段必须满足 `math.isfinite(val)`，禁止 `NaN` 或 `Inf`。
- `cargo_tons > 0.0`，`0.0 <= compressor_duty <= 1.0`，`defrost_delta_c >= 0.0`。
- `(voyage_id, vessel_id, hold_slot, seq_no)` 在同一批次内不得出现参数不一致的重复键。
- 启用时间窗 `[window_start, window_end]` 时，任何 `epoch_sec > window_end` 的未来报文必须被截断隔离，禁止进入当期统计量。

## 2. 标定规则版本与 WAL 事务语义

标定规则版本表 `calibration_versions` 字段：
- `version_id` (`str`, 主键)：如 `"cal-v1"`、`"cal-v2"`
- `parent_version` (`str | None`)：父版本标识
- `brine_offset_c` (`float`)：盐水温差锚点偏移
- `compressor_gain` (`float`)：压缩机负荷增益系数
- `ambient_coeff` (`float`)：海温补偿系数
- `lock_rev` (`int`)：乐观锁单调递增修订号
- `is_active` (`int`)：`1` 表示当前唯一活跃版本

### 提交、撤回与回滚规则

1. **幂等提交 (`commit_voyage`)**：
   - 使用 `BEGIN IMMEDIATE` 事务校验 `expected_lock_rev == current.lock_rev`，不匹配则抛出乐观锁冲突异常。
   - 若 `idempotency_key` 已存在，直接返回既有提交回执，不重复累加梯度或修改权重。
2. **迟到分片撤回 (`retract_voyage`)**：
   - 将指定 `voyage_id` 标记为 `RETRACTED` 并递增 `lock_rev`。
   - 协调器与基准校验器按当前活跃版本的 `ACTIVE` 航次集合按规范序全量重算，清除被撤回航次的全部残留梯度与统计分量。
3. **版本回滚 (`rollback_to_version`)**：
   - 切换活跃标定版本至目标历史版本 `target_version`，将高于该版本的派生航次记录标记为 `ROLLED_BACK`，隔离异常版本的化霜栅栏缓存与模型权重。

## 3. CLI 与 HTTP API 规范

### CLI 子命令
- `demo`：运行标准船队多航次回归、空位掩码、分片等价、迟到撤回与版本回滚完整演示并输出 JSON。
- `bench --items N`：构造 `N` 条船舱遥测，验证单条/微批/全批/乱序四路等价性及内存峰值增长特性并输出 JSON。
- `fault-replay`：回放乐观锁冲突、幂等重放、未来窗口截断、非有限数拒绝、迟到撤回与版本回滚并输出 JSON。
- `serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer` 服务。

### HTTP 路由
- `GET /healthz` -> `200 OK`
- `GET /routes` -> `200 OK`
- `GET /api/calibration/state` -> `200 OK`
- `GET /api/reconcile/parity` -> `200 OK`
- `POST /api/voyages/commit` -> `200 OK` / `400 Bad Request` / `409 Conflict`
- `POST /api/voyages/retract` -> `200 OK` / `404 Not Found` / `409 Conflict`
- `POST /api/calibration/rollback` -> `200 OK` / `404 Not Found` / `409 Conflict`
- 未知路径 -> `404 Not Found` JSON
