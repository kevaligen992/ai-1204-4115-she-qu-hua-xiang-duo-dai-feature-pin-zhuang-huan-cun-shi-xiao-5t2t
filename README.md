> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# user_profile_fallback

内容社区用户画像多代特征兼容拼装、过期缓存失效与静态热榜兜底引擎（纯 Python 3.11 标准库，CLI + HTTP JSON API）。

## 业务定位

- **核心业务对象**：社区用户长短期画像分片（long-term / short-term shards）与特征世代元数据（`gen_v1` / `gen_v2` / `gen_v3` / `gen_v4`）。
- **核心业务产出**：经过半开时效校验、跨世代矩阵投影、Welford 分布健康检查与三级降级保护的用户画像特征包（`AssembledPersonaBundle`）。
- **运行约束**：仅依赖 Python 3.11 标准库（`http.server.ThreadingHTTPServer`、`sqlite3`、`dataclasses`、`argparse`、`unittest`），零第三方包安装，兼容 Apple Silicon (arm64) 与 Linux x86_64 容器。

## 模块架构（7 个物理独立业务子包）

| 编号 | 子包 | 职责 |
|---|---|---|
| M1 | `profile_shard_loader` | 长短期画像分片读写与半开区间 `[issued_at, expires_at)` 时效窗口扫描 |
| M2 | `generation_compat_map` | SQLite WAL 多代特征映射表、最短路径投影与乐观锁世代发布 |
| M3 | `cache_ttl_invalidator` | SQLite WAL 缓存纪元（epoch）与上游配置哈希变更即时失效 |
| M4 | `stale_vector_detector` | Welford 抗大偏置方差计算、因果时间截断基线与 OOD/损坏向量隔离 |
| M5 | `hotlist_fallback_tier` | 三级优雅降级路由：实时双分片 → 单分片/群体先验 → 类目多样性静态热榜 |
| M6 | `persona_bundle_merger` | 动态标签 padding 掩码批拼装，保证批处理与单用户输出数值一致 |
| M7 | `degrade_telemetry_db` | SQLite WAL 降级比例、缓存驱逐与活跃世代校验和审计库 |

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

# 持久化数据库模式：按用户拼装 / 驱逐缓存 / 查看遥测
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 assemble --users u_1001 u_1002
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 evict-cache --reason ops_flush
PYTHONPATH=src python3 -m user_profile_fallback.cli --db /tmp/upf.sqlite3 telemetry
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
- `POST /api/generations/publish`：带乐观锁版本号发布新特征世代并触发缓存驱逐
- `POST /api/cache/evict`：按用户或全局纪元递增执行缓存清理
- `GET /api/telemetry`：查询降级分布、P95 陈旧度、缓存驱逐与世代校验和审计
