# 契约与数据规范（SPEC）

## 1. 核心数据模型

### 1.1 画像分片 `ProfileShardRecord`
- `shard_id` (str): 分片唯一键。
- `user_id` (str): 社区用户标识。
- `cohort_id` (str): 所属兴趣群体标识（用于缺失或异常时的二级先验回退）。
- `shard_kind` (`long_term` | `short_term`): 长短期时间尺度。
- `generation_id` (str): 产出该分片的特征世代（如 `gen_v1`、`gen_v2`、`gen_v3`）。
- `issued_at` / `expires_at` (int, Unix seconds): 半开有效期区间 `[issued_at, expires_at)`，必须满足 `0 <= issued_at < expires_at`。
- `embedding` (tuple[float, ...]): 对应世代维度的浮点向量。
- `tags` (dict[str, float]): 用户兴趣标签及正向权重。

### 1.2 组装产出 `AssembledPersonaBundle`
- `user_id`, `cohort_id`: 用户与最终生效群体标识。
- `source_generation`, `target_generation`, `generation_checksum`: 源世代、当前活跃目标世代与目标世代配置校验和（16 位 SHA-256 摘要）。
- `degrade_tier`: 降级档位枚举：
  - `LIVE_PERSONA`: 长期与短期分片均有效且通过向量健康检查。
  - `PARTIAL_LIVE`: 仅一侧分片存活，按配置权重与群体先验温和融合。
  - `COHORT_PRIOR`: 实时分片全部过期或因 OOD 被隔离，但存在匹配的群体先验。
  - `STATIC_HOTLIST`: 无可用实时分片且无匹配群体先验，使用按类目上限去重后的静态热榜合成画像。
- `embedding`: L2 单位化且经过掩码标签熵调制的目标维度向量。
- `tags`: 最多 `max_tags_per_bundle` 条 L1 归一化标签权重列表。
- `bundle_digest`: 面向下游检索/召回的一致性摘要。
- `diagnostics`: 包含缓存命中状态、缓存纪元、过期分片数、OOD 隔离数、陈旧秒数、跨代投影路径以及批处理 padding 宽度。

## 2. SQLite WAL 表结构

所有状态持久化于单一 SQLite WAL 数据库（`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`）：

1. `profile_shards`: 存放原始长短期画像分片及索引 `(user_id, shard_kind, issued_at DESC)`。
2. `feature_generations`: 存放各特征世代的维度、`version_rank`、`schema_fingerprint` 与 `config_checksum`。
3. `generation_edges`: 存放世代间有向线性投影矩阵与标签别名映射。
4. `generation_lock_state`: 单行乐观锁表（`singleton_id = 1`），记录 `active_generation`、`lock_version` 与 `active_checksum`。
5. `cache_epoch_meta`: 单行缓存纪元表（`singleton_id = 1`），绑定 `cache_epoch`、`active_generation` 与上游 `config_checksum`。
6. `profile_cache_entries`: 缓存画像特征包，主键为绑定用户、世代、配置校验和与纪元的版本化键。
7. `cache_eviction_log`: 每次缓存驱逐批记录（原因、纪元变更、清理条目数、世代校验和）。
8. `vector_cohort_baselines`: 按 `(cohort_id, generation_id)` 持久化的因果 Welford 基线统计。
9. `degrade_events`: 每次画像拼装的降级档位、缓存命中、OOD 标记与陈旧度流水。
10. `generation_audit_log`: 世代发布与缓存驱逐的校验和审计轨迹。

## 3. 跨模块状态传播链

1. 调用 `POST /api/generations/publish` 或 CLI `publish-gen` 发布新世代 → `M2 generation_compat_map` 在 `BEGIN IMMEDIATE` 事务中验证乐观锁并推进 `lock_version` 与 `active_checksum`。
2. 紧接着触发 `M3 cache_ttl_invalidator.evict_on_generation_switch()` → 递增 `cache_epoch` 并把旧世代/旧校验和下的活跃缓存置为 `evicted`，写入 `cache_eviction_log`。
3. 后续 `POST /api/profile/assemble` 穿透旧缓存，由 `M1` 校验半开 TTL、`M2` 沿最短路径投影、`M4` 用因果 Welford 基线拦截 OOD、`M5` 执行三级降级路由、`M6` 以掩码批拼装输出新世代特征包并回填新纪元缓存。
4. `M7 degrade_telemetry_db` 汇总上述事件与驱逐审计，在 `GET /api/telemetry` 输出降级分布、P95 陈旧度、校验和历史及超限告警。

## 4. 配置文件与样例数据

- `configs/profile_tiers.json`: 目标世代、融合权重、OOD 阈值、群体先验表、静态热榜快照与告警阈值。
- `sample_data/community_profile_shards.json`: 正常多代分片与历史基线向量样本。
- `sample_data/generation_upgrade_fixture.json`: `gen_v1`/`gen_v2`/`gen_v3` 投影图及 `gen_v4` 升级样例。
- `sample_data/degraded_edge_shards.json`: 半开边界过期、大偏置向量、未来时间泄漏陷阱、OOD 突刺、零方差塌缩、变长标签 padding 与过期乐观锁写入样例。
