> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# user_profile_fallback

内容社区用户画像多代特征兼容拼装、过期缓存失效、静态热榜兜底与**并发升代批次处置裁定**引擎（纯 Python 3.11 标准库，CLI + HTTP JSON API）。

## 业务定位

- **核心业务对象**：社区用户长短期画像分片（long-term / short-term shards）、特征世代元数据（`gen_v1` / `gen_v2` / `gen_v3` / `gen_v4`）与并发升代瞬间在途的**批次处置单**（`BatchDispositionOrder`）。
- **核心业务产出**：经过半开时效校验、跨世代矩阵投影、Welford 分布健康检查与三级降级保护的用户画像特征包（`AssembledPersonaBundle`）；以及在「旧代刚算完、新代已上线」竞态下由系统裁定 `return_and_isolate`（退回旧代并隔离）或 `discard_and_recompute`（整批作废按新代重算）、逐户写明去向/结果/依据的批次处置单。
- **运行约束**：仅依赖 Python 3.11 标准库（`http.server.ThreadingHTTPServer`、`sqlite3`、`dataclasses`、`argparse`、`unittest`），零第三方包安装，兼容 Apple Silicon (arm64) 与 Linux x86_64 容器。

## 模块架构（8 个物理独立业务子包）

| 编号 | 子包 | 职责 |
|---|---|---|
| M1 | `profile_shard_loader` | 长短期画像分片读写与半开区间 `[issued_at, expires_at)` 时效窗口扫描 |
| M2 | `generation_compat_map` | SQLite WAL 多代特征映射表、最短路径投影与乐观锁世代发布 |
| M3 | `cache_ttl_invalidator` | SQLite WAL 缓存纪元（epoch）与上游配置哈希变更即时失效；提交边界世代守卫 |
| M4 | `stale_vector_detector` | Welford 抗大偏置方差计算、因果时间截断基线与 OOD/损坏向量隔离 |
| M5 | `hotlist_fallback_tier` | 三级优雅降级路由：实时双分片 → 单分片/群体先验 → 类目多样性静态热榜 |
| M6 | `persona_bundle_merger` | 动态标签 padding 掩码批拼装，保证批处理与单用户输出数值一致 |
| M7 | `degrade_telemetry_db` | SQLite WAL 降级比例、缓存驱逐与活跃世代校验和审计库 |
| M8 | `batch_disposition` | 并发升代在途批次的系统裁定（退回隔离 / 作废重算）、批次处置单、旧代隔离区与批次号幂等降级遥测 |

## 快速启动

### 1. 本地运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 场景与操作命令

```bash
# 正常多代拼装 + 世代升级触发缓存失效演示
PYTHONPATH=src python3 -m user_profile_fallback.cli demo

# 退化边界场景（半开边界过期、乐观锁冲突、Welford大偏置、未来泄漏隔离、OOD拦截、Padding一致性、配置漂移失效）
PYTHONPATH=src python3 -m user_profile_fallback.cli degraded

# 并发升代批次处置演练：三代批次刚算完而四代/五代连发上线，
# 分别演示「干净单次升代 -> 整批作废按四代重算」与「连发 -> 退回三代并隔离」，
# 并验证同批次号重试幂等回放、不重复记降级遥测
PYTHONPATH=src python3 -m user_profile_fallback.cli batch-disposition

# 持久化数据库模式：按用户拼装 / 驱逐缓存 / 查看遥测
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 assemble --users u_1001 u_1002
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 evict-cache --reason ops_flush
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 telemetry

# 单个批次的处置裁定与处置单查询（同一 --batch-id 重试只回放原单）
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 dispose-batch \
  --batch-id BATCH-20261204-001 --users u_1001 u_1002 --now-ts 1733300000
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 batch-order --batch-id BATCH-20261204-001
```

### 3. 启动 HTTP JSON API

```bash
PYTHONPATH=src python3 -m user_profile_fallback.api --host 0.0.0.0 --port 8000
```

或使用 Docker Compose（默认宿主机映射端口 `18215`）：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18215/healthz
curl -s http://127.0.0.1:18215/routes
```

### 主要接口

- `GET /healthz`：存活探针与当前活跃特征世代、锁版本、缓存纪元
- `GET /routes`：接口目录
- `POST /api/profile/assemble`：单用户或批量画像拼装并记录遥测
- `POST /api/batches/dispose`：提交批次号与（可选的）在途计算结果，系统裁定退回隔离 / 作废重算并返回批次处置单；同批次号重试幂等回放
- `GET /api/batches/{batch_id}`：按批次号读取已签发的处置单
- `POST /api/generations/publish`：带乐观锁版本号发布新特征世代并触发缓存驱逐
- `POST /api/cache/evict`：按用户或全局纪元递增执行缓存清理
- `GET /api/telemetry`：查询降级分布、P95 陈旧度、缓存驱逐与世代校验和审计

## 并发升代批次处置（M8 契约要点）

- **批次级统一代数**：同一批次所有户共用处置单头中的 `batch_generation` / `batch_checksum` / `batch_cache_epoch`，裁定结果对整批生效，不做逐户混合裁决。
- **旧代零污染新池**：提交边界 `CacheTTLInvalidatorService.commit_bundle_if_epoch_current` 校验 bundle 的 `target_generation` / 校验和必须等于当前活跃代数，否则抛 `CacheEpochMismatchError` 拒写；`return_and_isolate` 分支的旧代结果只写入 `batch_quarantined_bundles` 隔离表并随单退回，绝不写入 `profile_cache_entries`。
- **系统裁定规则**（`batch_disposition/adjudicator.py`，纯函数可测，阈值见 `configs/profile_tiers.json` 的 `batch_disposition`）：
  1. 代数无漂移 → `commit_current`，按当前代数入池交付（R0）；
  2. 显式策略提示优先（R1/R2，运维覆盖）；
  3. 批次窗口内升代次数超过 `burst_switch_threshold`（默认 ≥2，即连发）→ `return_and_isolate`（R3），避免重算耗时按约 2x 放大且再次过期；
  4. 单次干净升代且要求最新画像 → `discard_and_recompute`（R4）；
  5. 默认单次干净升代 → `discard_and_recompute`（R5），整批按新代重算回填新纪元缓存，发版即读最新；
  6. 策略偏好隔离时 → `return_and_isolate`（R6）。
- **处置单逐户可审计**：`households[]` 每户含 `destination`（去向）、`bundle`/`bundle_digest`（结果）、`basis_code`/`basis_detail`/`basis`（依据），重算分支另附 `voided_generation`/`voided_digest` 作废留痕。
- **批次号幂等遥测**：`batch_disposition_orders` 以 `batch_id` 为主键，`batch_telemetry_ledger` 以 `(batch_id, telemetry_kind, user_id)` 唯一；同批次号重试直接回放原单，不重算、不写缓存、不重复记录降级遥测。
