# 工程深度与模块隔离登记（user_profile_fallback）

- 项目名称：`user_profile_fallback`（内容社区用户画像多代特征兼容拼装、过期缓存失效与静态热榜兜底引擎）
- 领域：AI/ML - 搜索与推荐
- 运行形态：纯后端（CLI + 标准库 HTTP JSON API，零第三方依赖）
- 持久化介质：SQLite WAL（共享连接策略 + `BEGIN IMMEDIATE` 写事务串行化）

## 功能模块

| 模块 | 独立子包 | 业务职责 | 核心源码文件 | 独立单元测试 |
|---|---|---|---|---|
| M1 | `profile_shard_loader` | 长短期用户画像分片加载与半开 TTL 时效窗口过滤 | `src/user_profile_fallback/profile_shard_loader/contracts.py` `src/user_profile_fallback/profile_shard_loader/ttl_window_scanner.py` `src/user_profile_fallback/profile_shard_loader/service.py` | `tests/test_profile_shard_loader.py` |
| M2 | `generation_compat_map` | 多代特征向量线性投影、标签别名归一与乐观锁世代发布 | `src/user_profile_fallback/generation_compat_map/contracts.py` `src/user_profile_fallback/generation_compat_map/compat_projector.py` `src/user_profile_fallback/generation_compat_map/service.py` | `tests/test_generation_compat_map.py` |
| M3 | `cache_ttl_invalidator` | SQLite WAL 缓存纪元管理与上游配置哈希漂移即时失效 | `src/user_profile_fallback/cache_ttl_invalidator/contracts.py` `src/user_profile_fallback/cache_ttl_invalidator/epoch_evictor.py` `src/user_profile_fallback/cache_ttl_invalidator/service.py` | `tests/test_cache_ttl_invalidator.py` |
| M4 | `stale_vector_detector` | Welford 数值稳定方差检测、因果基线拟合与 OOD 损坏向量隔离 | `src/user_profile_fallback/stale_vector_detector/contracts.py` `src/user_profile_fallback/stale_vector_detector/welford_ood_guard.py` `src/user_profile_fallback/stale_vector_detector/service.py` | `tests/test_stale_vector_detector.py` |
| M5 | `hotlist_fallback_tier` | 三级降级路由状态机（实时画像 → 群体先验 → 多样性静态热榜） | `src/user_profile_fallback/hotlist_fallback_tier/contracts.py` `src/user_profile_fallback/hotlist_fallback_tier/tier_cascade_router.py` `src/user_profile_fallback/hotlist_fallback_tier/service.py` | `tests/test_hotlist_fallback_tier.py` |
| M6 | `persona_bundle_merger` | 跨分片画像特征包拼装与动态标签 Padding 掩码批单一致保障 | `src/user_profile_fallback/persona_bundle_merger/contracts.py` `src/user_profile_fallback/persona_bundle_merger/masked_bundle_composer.py` `src/user_profile_fallback/persona_bundle_merger/service.py` | `tests/test_persona_bundle_merger.py` |
| M7 | `degrade_telemetry_db` | 降级档位、缓存驱逐与活跃世代校验和遥测审计库 | `src/user_profile_fallback/degrade_telemetry_db/contracts.py` `src/user_profile_fallback/degrade_telemetry_db/telemetry_aggregator.py` `src/user_profile_fallback/degrade_telemetry_db/service.py` | `tests/test_degrade_telemetry_db.py` |
| M8 | `batch_disposition` | 并发升代在途批次的系统裁定（退回旧代隔离 / 整批作废重算）、批次处置单、旧代隔离区与批次号幂等降级遥测 | `src/user_profile_fallback/batch_disposition/contracts.py` `src/user_profile_fallback/batch_disposition/adjudicator.py` `src/user_profile_fallback/batch_disposition/service.py` | `tests/test_batch_disposition.py` |

## 深度登记表

| 编号 | 工程陷阱与防护策略 | 处理位置 | 验证测试 |
|---|---|---|---|
| TRAP-23 | 半开 TTL 有效期边界 `[issued_at, expires_at)`：`now_ts == expires_at` 判为过期并拒绝空/倒置区间 | `src/user_profile_fallback/profile_shard_loader/ttl_window_scanner.py:29` | `tests/test_profile_shard_loader.py::TestProfileShardLoader::test_trap23_half_open_boundary_excludes_exact_expiry` |
| TRAP-26 | 世代发布乐观并发锁：`BEGIN IMMEDIATE` 事务内校验 `expected_lock_version` 与单调 `version_rank`，拒绝过期写入覆盖 | `src/user_profile_fallback/generation_compat_map/service.py:226` | `tests/test_generation_compat_map.py::TestGenerationCompatMap::test_trap26_optimistic_lock_rejects_stale_generation_write` |
| TRAP-32 | Welford 单遍增量方差算法：在大偏置向量（如 `1e7 + eps`）上避免 `E[x^2]-E[x]^2` 灾难性相消，准确识别零方差塌缩 | `src/user_profile_fallback/stale_vector_detector/welford_ood_guard.py:18` | `tests/test_stale_vector_detector.py::TestStaleVectorDetector::test_trap32_welford_variance_remains_accurate_under_large_offset` |
| TRAP-42 | 因果时间截断拟合基线：校准群体向量均值与范数阈值时严格过滤 `issued_at < eval_cutoff_ts`，杜绝未来画像更新泄漏 | `src/user_profile_fallback/stale_vector_detector/welford_ood_guard.py:83` | `tests/test_stale_vector_detector.py::TestStaleVectorDetector::test_trap42_causal_baseline_excludes_future_user_updates` |
| TRAP-44 | OOD 与损坏向量拦截：检出 NaN/Inf、维度不匹配、常数零方差、L2 范数突刺及逐维 Z-Score 异常并自动隔离降级 | `src/user_profile_fallback/stale_vector_detector/welford_ood_guard.py:148` | `tests/test_stale_vector_detector.py::TestStaleVectorDetector::test_trap44_rejects_ood_norm_and_zscore_corrupted_embedding` |
| TRAP-53 | 动态标签 Padding 批单一致：显式布尔掩码排除 `<PAD>` 槽位对标签归一、熵调制与向量融合的影响，批处理与单用户结果一致 | `src/user_profile_fallback/persona_bundle_merger/masked_bundle_composer.py:90` | `tests/test_persona_bundle_merger.py::TestPersonaBundleMerger::test_trap53_padded_batch_equals_single_user_assembly_exactly` |
| TRAP-54 | 上游世代与策略配置哈希漂移即时失效：缓存键绑定 `(user_id, generation_id, config_checksum, cache_epoch)`，切代或改策略后在 TTL 到期前立刻驱逐旧缓存 | `src/user_profile_fallback/cache_ttl_invalidator/epoch_evictor.py:36` | `tests/test_cache_ttl_invalidator.py::TestCacheTTLInvalidator::test_trap54_generation_switch_evicts_warm_cache_before_ttl_expiry` |
| TRAP-61a | 并发升代竞态批次处置：三代批次刚算完而四代已上线，系统按信号裁定「整批作废按四代重算」，旧代结果仅作废留痕、经世代守卫拒写新池，处置单逐户写明去向/结果/依据且全批共用同一世代与缓存代数 | `src/user_profile_fallback/batch_disposition/adjudicator.py:67` | `tests/test_batch_disposition.py::TestBatchDispositionServiceRace::test_trap61_clean_switch_adjudicates_discard_and_recompute_order` |
| TRAP-61b | 连发升代成本放大防护：批次窗口内 ≥2 次升代时裁定「退回旧代并隔离」，旧代 bundle 入 `batch_quarantined_bundles` 隔离区，绝不写入/覆盖 `profile_cache_entries` 新代池，本批停在旧画像 | `src/user_profile_fallback/batch_disposition/service.py:222` | `tests/test_batch_disposition.py::TestBatchDispositionServiceRace::test_trap61_release_burst_adjudicates_return_and_isolate` |
| TRAP-61c | 同一批次号重试幂等：`batch_disposition_orders.batch_id` 主键回放原单，`batch_telemetry_ledger` 以 `(batch_id, telemetry_kind, user_id)` 唯一，重试不重算、不写缓存、不重复记降级遥测 | `src/user_profile_fallback/batch_disposition/service.py:124` | `tests/test_batch_disposition.py::TestBatchDispositionServiceRace::test_trap61_same_batch_id_retry_replays_without_duplicate_telemetry` |

## 模块依赖图（严格无环 DAG）

- `M1 profile_shard_loader` → `{}`
- `M2 generation_compat_map` → `{}`
- `M3 cache_ttl_invalidator` → `{M2}`
- `M4 stale_vector_detector` → `{M1}`
- `M5 hotlist_fallback_tier` → `{M1, M4}`
- `M6 persona_bundle_merger` → `{M1, M2, M3, M4, M5}`
- `M7 degrade_telemetry_db` → `{M2, M3, M5, M6}`
- `M8 batch_disposition` → `{M2, M3, M6, M7}`（运行时由 `ProfileEngineRuntime` 装配到共享 SQLite WAL；M8 经 M3 世代守卫提交、经 M6 整批重算、经 M7 落降级遥测）
