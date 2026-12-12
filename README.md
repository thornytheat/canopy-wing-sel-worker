> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# canopy_wing_sel — 跳伞基地主伞翼载面积风速伞型选配微批分片聚合与数值对齐

本工程面向跳伞基地多空域风场探空与主伞型号候选批次，提供从探空微批切分、极端尺度特征缩放、确定性分片归约、规则代次隔离精排、阵风尖峰围栏、SQLite WAL 放行账本到五态等价对拍的纯 Python 3.11 标准库运行链路。

## 本机纯 Python 一键验证与 CLI 探测

无需任何第三方依赖或外部容器，直接在项目根目录执行单元测试与命令行探针：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 -m canopy_wing_sel demo
PYTHONPATH=src python3 -m canopy_wing_sel bench --loads 600 --batch-size 40
PYTHONPATH=src python3 -m canopy_wing_sel fault-replay
PYTHONPATH=src python3 -m canopy_wing_sel serve --host 127.0.0.1 --port 18564 --db ./rigging.sqlite3
```

## 子系统职责与数据流

工程采用 7 个物理隔离的业务子包，遵循严格无环依赖顺序组织：

- `dropzone_feed`：接入多空域起跳架次与风场探空观测，执行 `[window_start, window_end)` 半开时间窗边界裁剪、空架次/填充槽位掩码过滤及规范键微批切分。
- `wind_rescale`：执行版本化翼载、地面阵风、高空风切变与伞翼展弦比特征缩放，隔离缺失哨兵值，在 `1e120` / `1e-120` 极端尺度和零方差列下保持有限数值输出。
- `chute_fold`：对多空域分片执行规范排序与精确有理数锚点平移二阶矩归约，保证单条流式、微批、全批、乱序与跨空域分片合并五种路径结果一致，并在 `1e9 + delta` 大基线偏移下避免相消误差。
- `gust_fence`：识别测风仪瞬时尖峰与剧烈风切变并进行降权或隔离，同时保留资深竞速小面积高翼载长尾跳伞员样本，输出放行边界裁决。
- `wing_ranker`：按安全规则代次锁定精排权重，在规则代次切换时强制清空待提交梯度累积缓冲，执行范数裁剪步进与确定性候选伞型排序打分。
- `rigging_store`：基于 SQLite WAL 持久化安全规则版本、批次幂等去重回执、精排权重快照与乐观锁校验，并支持迟到空域分片撤回回滚。
- `flare_replay`：执行批前/批后候选排序一致性与分数残差对账、五态数值等价对拍以及吞吐/P95/内存基准评估。

## HTTP 诊断与选配接口

服务监听 `--port`（容器内默认 `8080`），提供纯标准库 JSON 接口：

- `GET /healthz`：健康检查与当前激活安全规则代次。
- `GET /routes`：列出当前注册的 HTTP 端点清单。
- `POST /dropzone/canopies/rank`：提交多空域探空与候选主伞批次，返回精排列表、安全放行裁决与幂等回执。幂等摘要覆盖全部决策字段（含测风故障态与伞员资质）且与到达顺序无关：乱序同负载命中同一回执，改字段沿用原批次号返回 `409` 且不重复入账。
- `GET /dropzone/rigging`：查询当前持久化规则、权重快照与近期批次/分片账本摘要。
- `GET /dropzone/receipts/{batch_id}`：审计历史回执，判明其规则代次是否仍为现行结论，并对换版前后两榜逐 SKU 给出名次、得分与放行状态差异（只读重算，不重复入账）。
- `POST /dropzone/shards/retract`：按空域分片编号执行迟到异常分片撤回并恢复上一有效快照。
- `POST /dropzone/rules`：按乐观锁版本升级或登记新的安全放行规则代次。

## 可选容器部署

如需在容器内隔离运行 HTTP 服务（宿主端口 `18564` 映射到容器 `8080`），可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18564/healthz
docker compose down
```
