# trawler_reefer_align 架构设计说明

## 1. 模块边界与有向无环依赖（DAG）

系统由 7 个物理隔离的业务子包与顶层编排器组成，模块间严格遵循无环单向依赖，跨模块调用仅通过各子包的 `__init__.py`、`contracts.py` 或 `service.py` 公开接口进行：

1. `voyage_hold_ingest`（叶节点，无内部模块依赖）
   - 负责船队冷舱原始遥测解析、航次时间窗 `[window_start, window_end]` 截断、未来报文拦截、空舱/停航/缺测哨兵标记与重复槽位校验。
2. `empty_bay_mask`（依赖 `voyage_hold_ingest`）
   - 负责对活跃槽位执行基于标定版本 `brine_offset_c` 与 `ambient_coeff` 的特征构造与中心化重标度，对空位/填充位施加严格零权重与特征清零掩码，并在恒定温度低方差工况下执行安全下限保护。
3. `reefer_load_reduce`（依赖 `empty_bay_mask`）
   - 负责把已掩蔽特征流按规范键 `(voyage_id, vessel_id, hold_slot, seq_no)` 排序，使用高精补偿累加与可结合分片归约结构完成跨船分片与单航次逐条等价聚合。
4. `compressor_decay_step`（依赖 `reefer_load_reduce`）
   - 负责计算压缩机冷链负荷线性回归梯度、执行全局 L2 梯度范数裁剪、L2 正则项与按航次步数递增的衰减步长更新。
5. `brine_spike_fence`（依赖 `voyage_hold_ingest`、`empty_bay_mask`、`reefer_load_reduce`）
   - 负责识别化霜阶段温升浪涌（`defrost_delta_c` 超阈值），对异常浪涌残差实施平滑衰减，并维护带 `rule_version` 标识的栅栏缓冲以在版本切换或回滚时自动清除旧版脏态。
6. `fleet_wal_store`（依赖 `voyage_hold_ingest`、`reefer_load_reduce`、`compressor_decay_step`、`brine_spike_fence`）
   - 负责 SQLite WAL 持久化（`PRAGMA journal_mode=WAL`），通过 `BEGIN IMMEDIATE` 事务维护标定规则版本表、幂等提交台账、乐观锁修订号校验、迟到航次撤回与版本回滚重算。
7. `hold_reconcile_bench`（依赖以上 6 个子包公开接口）
   - 负责单条、微批、全批、乱序分片四路数值等价校验与固定内存占用的流式归约基准测试。
8. `fleet_load_summary`（依赖 1~6 子包公开接口，不反向依赖协调器）
   - 负责按航次推导中位数/MAD 稳健边界、开舱宽限与化霜浪涌裁决、船队/航次/船舶三级负荷汇总、摘要指纹以及对 SQLite WAL 台账的逐提交重放对账，并以计时与 `tracemalloc` 强制执行期资源上限。

顶层 `coordinator.py`、`http_api.py` 与 `cli.py` 负责串联完整业务流、暴露 REST 接口与命令行工具。

## 2. 数值稳定性与批处理对齐设计

### 2.1 顺序无关与分片等价归约
- 不同通信链路传回的船队分片往往存在切批大小不一（1 条、4 条微批、整航次合批）以及渔船报文乱序到达问题。
- 系统在归约入口或分片融合前以 `(voyage_id, vessel_id, hold_slot, seq_no)` 作为唯一规范全序键，并在底层采用带误差补偿的双分量累加器及高精度 `Decimal` 量化折叠，使任意切批与分片合并结果保持一致。

### 2.2 大偏置抵消与极值尺度的二阶矩保护
- 超低温金枪鱼冷舱温度集中在 `-60 ℃` 附近，若直接累加平方值极易发生大偏置有效数字抵消；遇到极高或极低负荷量级时平方操作又可能上溢或下溢。
- `empty_bay_mask` 与 `reefer_load_reduce` 采用先求最大绝对尺度归一化与锚点平移后的中心矩递推公式，再结合 `std_floor` 保护恒定冷舱零方差场景，杜绝除零与 `NaN` 传播。

### 2.3 空位与填充槽位零贡献保证
- 对于 `EMPTY`、`PORT_STANDBY`、`is_padding=True`、零载重或命中缺测哨兵的槽位，系统在掩蔽阶段将其有效权重与特征向量全部置零，并在分片统计中直接跳过计数与均值分母贡献，保证追加任意数量与任意垃圾数值的空位都不影响模型权重与回归预测值。

### 2.4 状态版本传播与回滚隔离
- `fleet_wal_store` 发布的标定版本（包含 `brine_offset_c`、`compressor_gain`、`ambient_coeff`）同时驱动 `empty_bay_mask` 的特征提取、`brine_spike_fence` 的版本校验以及 `compressor_decay_step` 的初始/步进更新。
- 一旦触发迟到航次撤回或标定版本回滚，旧版本或失效航次在 `brine_spike_fence` 与回归快照中的残留状态会立即失效，并由活跃分片台账按规范顺序重算重建干净权重。

### 2.5 稳健异常边界与开舱宽限（fleet_load_summary）
- 边界完全由数据推导：每航次对目标负荷、盐水温度、载重三维取中位数与稳健 MAD（`1.4826*MAD`），以稳健 z 分判定越界，避免化霜浪涌、盐水偏置或特大载重把正常舱均值/方差拉偏。
- 零展布通道（尺度 ≤ `mad_floor`）不产生 z 越界，恒定冷舱零误报；样本不足的薄航次不借用船队尺度（跨船物理工况不同会误判盐水偏置），仅保留化霜温升硬门限。
- 开舱宽限是有界的：仅 `CHILL` 且舱内活跃序位 ≤ 2 的样本，在越过 `strict_z=3.5` 但未越 `grace_z=6.0` 时给 `WARMUP_GRACE`；越 grace 线、非开舱状态或化霜浪涌一律 `QUARANTINED`。宽限与扣留均不计入 `NORMAL` 基准，只单列载重并保留完整边界证据。
- 摘要重放复用提交期同一条 ingest→mask→fence→reduce→step 管线，逐提交比对 shard 摘要、计数与补偿累加权重；幂等重放、撤回、回滚后对账结果与台账 ACTIVE 集合严格一致，差异在 `mismatches` 中逐条命名。
- 摘要指纹只哈希规范序的活跃裁决（排除零权重空舱与易变的 `lock_rev`），保证追加垃圾空舱与同状态重跑不改变指纹；整段构建由计时与 `tracemalloc` 包裹，超过 400 ms / 8192 KiB 上限即抛 `ResourceBudgetExceededError`，HTTP 层映射为 509。
