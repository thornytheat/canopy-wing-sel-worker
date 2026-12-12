# canopy_wing_sel 数据契约与接口规范

## 1. 核心领域数据模型

### 1.1 起跳架次与探空记录 (`CanopySortieRecord`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sortie_id` | `str` | 架次唯一标识（如 `SORTIE-20261210-001`） |
| `dropzone_code` | `str` | 空域编码（如 `DZ-NORTH`、`DZ-COAST`） |
| `shard_id` | `str` | 探空微批所属分片标识 |
| `slot_seq` | `int` | 架次槽位序号 |
| `timestamp_sec` | `int` | 探空观测 Unix 秒级时间戳 |
| `canopy_sku` | `str` | 候选主伞型号编码（如 `NAV-260`、`SAB-150`、`VLX-096`） |
| `jumper_tier` | `str` | 跳伞员等级：`STUDENT` / `LICENSE_A` / `LICENSE_B` / `LICENSE_D` / `PRO_SWOOP` |
| `jump_count` | `int` | 累计跳伞次数 |
| `exit_weight_lb` | `float` | 含装备出舱总重（磅） |
| `canopy_area_sqft` | `float` | 主伞标称面积（平方英尺） |
| `aspect_ratio` | `float` | 主伞展弦比 |
| `surface_wind_kt` | `float` | 地面持续风速（节） |
| `surface_gust_kt` | `float` | 地面瞬时阵风（节） |
| `aloft_shear_kt` | `float` | 高空风切变强度（节/千英尺） |
| `is_padding` | `bool` | 是否为批次对齐空占位槽位 |
| `sensor_fault` | `bool` | 测风仪自检异常标记 |

派生翼载公式：`wing_loading_psf = exit_weight_lb / canopy_area_sqft`（仅在有效且面积为正时计算）。

### 1.2 缩放特征向量 (`ScaledWindVector`)
包含 `profile_rev`、`canonical_key`、原始特征、缩放后四维特征 `(wl_z, gust_z, shear_z, aspect_z)`、`valid_mask`（四维布尔掩码）以及 `active` 标记。缺失哨兵值对应维度 `valid_mask[i] = False` 且缩放输出为 `0.0`。

### 1.3 空域分片归约摘要 (`ShardAggregate`)
包含 `shard_id`、`valid_count`、`padding_dropped`、各特征精确均值、方差（总体二阶中心矩）、最小值、最大值及精确有理数内部状态（`sum_num/sum_den`、`m2_num/m2_den`、`anchor_num/anchor_den`），支持无损跨分片结合律合并。

### 1.4 围栏裁决 (`FenceDecision`)
| 决策枚举 | 含义 | 有效权重 |
| --- | --- | --- |
| `CLEARED` | 处于风场与翼载安全包线内 | `1.0` |
| `PRESERVED_TAIL` | 资深高翼载竞速小伞合法长尾工况 | `1.0` |
| `DOWNWEIGHTED` | 轻中度阵风脉动异常，降权参与聚合 | `(0.05, 0.75]` |
| `HOLD_WIND` | 超出对应跳伞员等级放行阵风上限 | `0.1`（放行拒绝） |
| `QUARANTINED` | 测风仪尖峰或故障，隔离出聚合与训练 | `0.0` |

### 1.5 精排输出 (`RankedCanopyCandidate`)
包含 `rank`（1 起连续序号）、`canopy_sku`、`score`、`wing_loading_psf`、`clearance_status`、`rule_gen`、`weight_applied` 与 `rationale`。同分按 `canopy_sku` 字典序确定性破平。

## 2. HTTP JSON 接口契约

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "canopy_wing_sel",
  "active_rule_gen": "dz-safety-2026-r1",
  "checkpoint_version": 1
}
```

### `GET /routes`
返回已注册路由列表与 HTTP 方法说明。

### `POST /dropzone/canopies/rank`
请求体：
```json
{
  "batch_id": "batch-20261210-a1",
  "window_start_sec": 1700000000,
  "window_end_sec": 1700000300,
  "rule_gen": "dz-safety-2026-r1",
  "microbatch_size": 4,
  "apply_training_step": false,
  "records": [ ... ]
}
```
响应体返回 `batch_id`、`idempotent_replay`、`rule_gen`、`window_clipped_count`、`padding_dropped_count`、`aggregate`、`fence_summary`、`ranked_candidates` 与 `checkpoint_version`。重复提交相同 `batch_id` 与负载摘要时直接命中幂等回执，不重复累加权重。

幂等摘要（`payload_digest`）覆盖每条记录的全部决策相关字段（含 `sensor_fault`、`jumper_tier`、`jump_count`、风场与几何字段），并在哈希前按规范键 `(dropzone_code, canopy_sku, sortie_id, slot_seq)` 排序，因此**与到达顺序无关**：

- 同一批记录乱序重传 → 摘要不变，命中同一回执，返回与整批完全一致的得分与名次，不重复入账；
- 仅修改 `sensor_fault` 或伞员资质等任意决策字段后沿用原 `batch_id` 重传 → 摘要变化，返回 `409 Conflict`（`optimistic_lock_conflict`，异常类型 `StaleBatchPayloadConflict`），旧回执保留备查、拒绝重新入账；
- 每个响应额外给出 `receipt_rule_gen`、`active_rule_gen`、`receipt_current`、`usable_as_current_release` 与 `current_top_sku`，判明该回执能否作为现行放行结论。

### `GET /dropzone/receipts/{batch_id}?compare_rule_gen=...`
返回历史回执的审计视图：持久化摘要、回执所属规则代次、当前激活规则代次、`usable_as_current_release` 判定、存储的旧榜 `stored_leaderboard`，以及 `leaderboard_diff`。换版后默认用当前激活规则对同一批保存的规范输入做**只读重算**（独立临时 ranker，不写账本、不重复入账、不改变已提交权重），逐 SKU 交代两榜的名次差 `rank_delta`、得分差 `score_delta`、放行状态变化与首选是否变更。不存在的 `batch_id` 返回 `404 Not Found`。旧规则榜始终保留可审计，但 `usable_as_current_release=false`，不得当作现行结论。

### `GET /dropzone/rigging`
返回当前安全规则列表、激活权重检查点、已提交批次数量及活跃/已撤回空域分片账本。

### `POST /dropzone/shards/retract`
请求体：`{"shard_id": "SHARD-COAST-02", "reason": "late_anemometer_recalibration"}`。返回撤回状态、恢复后的检查点版本与是否幂等重入。

### `POST /dropzone/rules`
请求体：`{"rule_gen": "dz-safety-2026-r2", "expected_version": 1, "student_max_gust_kt": 12.0, "licensed_max_gust_kt": 22.0, "pro_swoop_max_gust_kt": 26.0}`。若 `expected_version` 与库内当前锁版本不一致，返回 `409 Conflict`。

## 3. CLI 子命令契约

- `python3 -m canopy_wing_sel demo`：运行多空域演示批次并打印 JSON 精排与围栏摘要。
- `python3 -m canopy_wing_sel bench --loads 600 --batch-size 40`：执行 `O(N)` 吞吐与 `tracemalloc` 内存基准，输出包含 `records_processed`、`elapsed_sec`、`throughput_rps`、`p95_ms`、`peak_kb` 以及硬门禁 `p95_limit_ms=50.0`、`peak_limit_kb=1024.0` 与布尔 `sla_passed` 的 JSON。600 架次要求 P95 ≤ 50ms、峰值内存 ≤ 1MiB。
- `python3 -m canopy_wing_sel fault-replay`：执行五态等价对拍（单条/微批/全批/乱序/分片）、大偏移抵消验证、尖峰隔离与长尾保留验证、换版清零及迟到分片撤回回演，并内嵌 600 架次 P95/内存 SLA 核验，全部通过（含 `benchmark_sla.sla_passed=true`）退出码为 `0`。
- `python3 -m canopy_wing_sel serve --host 0.0.0.0 --port 8080 --db ./rigging.sqlite3`：启动 `ThreadingHTTPServer`。

## 4. 后续兼容演进约定

- 契约字段升级遵循向后兼容增量原则，新增多层高空风廓线字段均提供缺省值；
- 串联伞（Tandem）与编队跳伞扩展规则通过新增 `rule_gen` 代次登记，沿用现有乐观锁与换版梯度清零协议。
