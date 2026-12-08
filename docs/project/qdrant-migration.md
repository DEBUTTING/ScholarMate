# Qdrant 索引迁移

当前检索后端改为 Qdrant，PostgreSQL 仍保存论文状态、父块正文和研究会话。上层工具、指代消解、证据补检、引用范围校验和独立 Grounding 审核沿用原实现。

## 检索设计

子块使用同一 collection 的 `dense`、`sparse` 两个命名向量。BGE-M3 稠密向量使用 Cosine，配置 HNSW `m=16`、`ef_construct=200`，查询 `hnsw_ef>=64`。HNSW 仍然存在，但小集合或小分段可能由 Qdrant 选择全量扫描；不能仅凭配置宣称实际使用了近似检索。

BM25 使用 FastEmbed `Qdrant/bm25` 生成文档词频/长度权重，查询使用 `query_embed`，IDF 由 Qdrant 的 `Modifier.IDF` 计算。默认英语分词、停用词和词干处理适用于目前的英文论文；中文问题继续由问答链路提供英文 sparse query。它与原 Milvus standard analyzer 的语义并不完全相同，所以需要重新评测，不能直接迁移旧效果数字。

`bm25K=1.2`、`bm25B=0.75`、`bm25AvgLen=256` 是明确的初始参数，后者是固定长度归一化参数，不是自动统计当前语料平均长度。后续可用分词后的语料统计选择参数，再重建索引。FastEmbed 版本、BM25 参数、集合和目标地址共同组成 `index_signature`；修改它们后应重建目标索引，避免混用编码规则。IDF 按 Qdrant 分片内数据统计，不是每次按用户过滤后的子集重新计算；权限由过滤保证，不能声称各知识库有独立的 IDF 统计。

稠密与稀疏 prefetch 均应用同一 `library + active_generation` 过滤，最终融合再次应用过滤。论文范围由 PostgreSQL 转换为当前有效 generation；RRF 明确设置 `k=60`，保留原融合尺度。子块命中后按父块 ID 保序去重并回读 PostgreSQL，再执行可选 Rerank。

BM25 编码异常、空稀疏查询或混合接口服务端错误时可尝试同范围稠密检索；连接故障直接报错，整个 Qdrant 故障不宣称存在另一套独立兜底。Rerank 失败继续保留原召回顺序和降级记录。普通请求默认超时 15 秒；建集合、索引和等待落盘的写入使用独立 120 秒预算，首次初始化完成后不重复创建已有 payload 索引。

## 部署与迁移

默认 Compose 仅运行 PostgreSQL 16 和 Qdrant 1.20.3，不再需要 Milvus 的 etcd/MinIO。首次 BM25 使用会下载分词资源，BGE-M3 模型保持不变。默认依赖为 `.[scholar]`；只有迁移和旧后端对照需要 `.[scholar,scholar-migration]`。

FastEmbed 0.9 的 Hugging Face Hub 版本要求与原环境中的 Transformers 5.26 冲突，项目将 Transformers 限定为兼容的 4.x 系列。BGE-M3 权重和 revision 不变；复测记录以实际安装版本为准。请按整个 `scholar` extra 安装，不单独升级其中一项。

```bash
python -m pip install -e ".[scholar,scholar-migration]"
docker compose -f deploy/compose.yml up -d
python -m scripts.scholar_migrate_qdrant --config scholar.local.json
```

迁移前备份 PostgreSQL、配置和代码，并保持旧 Milvus 在线。工具读取匹配当前模型、分块参数和集合的 active generations；可用 `--library` 限制到一个知识库。原 Milvus 密钥如有需要通过 `SCHOLAR_MILVUS_TOKEN` 提供，不写入命令行。不同配置的旧集合应分别迁移。

迁移复用原 BGE 向量与子块正文，不重新解析 PDF、不重新分块。原 64 位哈希 ID 保存在 payload；Qdrant 点 ID 使用包含 library 的确定性 UUID 映射。父块、generation、会话和既有引文 ID 均保持不变。

PostgreSQL 增加可空 `index_signature`，旧代次初始为 NULL。迁移持有原有论文导入锁，先清除目标就绪标记，分批 upsert、回读验证原 ID/正文/父块关系、核对总数，最后在 PostgreSQL 事务中发布签名。失败的目标不会进入 Qdrant 检索范围，重跑会覆盖同一 UUID，不产生重复子块。收藏同一 PDF 时也校验目标签名与实际数量，修复“数据库显示 ready，但索引丢失仍被误认为可复用”的情况。

旧 Milvus 集合和卷保留用于回滚。旧版本代码不会读取新增签名列，因此切回旧代码和旧配置即可访问原索引；迁移后的新收藏不会自动同步回旧 Milvus，回滚前须另行处理这些新增论文。迁移后不要使用 `docker compose down -v` 删除卷。

本机对照完成后停止 `scholarmate-milvus-1`、`scholarmate-etcd-1`、`scholarmate-minio-1`，保留原容器和数据卷，后续真实问答仅依赖 PostgreSQL/Qdrant。如需再次对照或回滚，先 `docker start scholarmate-etcd-1 scholarmate-minio-1 scholarmate-milvus-1` 并等待 Milvus 健康。默认 Compose 的孤立容器提示对应这三个保留的旧容器，不要为消除提示而删除备份数据。

## 验证入口与结果范围

```bash
# 启用 SCHOLAR_INTEGRATION=1 后执行真实存储测试
python -m pytest tests/scholar tests/agent/test_runner_direct_result.py tests/config/test_tool_config_boundaries.py -q
python -m scripts.scholar_backend_eval --repeats 3
python -m scripts.scholar_rerank_eval --repeats 1
```

后端对照使用已有 20 条固定问题和父块标签、共享真实 BGE-M3 查询向量，交替执行 Milvus/Qdrant 的 dense/hybrid 四组。该脚本计时范围是预热后的索引检索与 PostgreSQL 父块组装，不包含 embedding 和远程精排。Rerank 对照另用完整 `service.search`；真实问答复测保留独立审核及引用范围校验。原始结果存放本地忽略目录，历史 Milvus 报告保留原样。

### 2026-12-08 实测

环境：Qdrant 1.20.3、qdrant-client 1.20.0、FastEmbed 0.9.1、sentence-transformers 5.7.0、Transformers 4.57.6、Hugging Face Hub 0.36.2；BGE-M3 使用原 revision `5617a9f61b028005a4858fdac845db406aefb181`。迁移了当前配置的两个知识库副本，共 48 个父块、170 个子块，均为 `2005.11401v4` 这同一篇论文；不同配置的历史测试库不在此次迁移范围。原始迁移记录为 `scholar-workspace/qdrant-migration/results.json`。

180 项领域、适配与配置回归通过，其中 14 项使用真实 PostgreSQL/Qdrant，覆盖迁移中断与重跑、索引丢失后重建、跨库/跨代次过滤、多轮状态、压缩和检索降级；独立补跑精排失败保序用例也通过。类型检查、Ruff、导入边界、依赖兼容检查与 wheel 构建通过。测试替身验证的是流程契约，不计入真实模型成功率。

检索对照固定单库的 24 个父块、85 个子块，20 条问题各重复 3 次，每组 60 次，共 240 次查询，无错误或降级。标签文件 SHA256 为 `723871669fb86580037fb6067876c8f31ffda2af23a43f877986ac8f59b8a4d4`，明细与汇总位于 `scholar-workspace/qdrant-migration/backend-eval/`。

现有标签中的父块 ID 绑定原工作区和索引代次；更换工作区重建语料后，需要核对原文证据并适配标签。脚本会拒绝缺失或过期标签，不会把缺失证据算成命中。原始运行数据不随 GitHub 源码发布。

| 检索链路 | Recall@5 | Hit@1 | nDCG@5 | 中位耗时 | P95 |
| --- | --- | --- | --- | --- | --- |
| Milvus 纯稠密 | 95% | 55% | 0.7652 | 275.64 ms | 410.11 ms |
| Qdrant 纯稠密 | 95% | 55% | 0.7652 | 38.41 ms | 68.00 ms |
| Milvus 混合检索 | 100% | 70% | 0.8787 | 260.52 ms | 403.78 ms |
| Qdrant 混合检索 | 100% | 75% | 0.8906 | 43.51 ms | 69.24 ms |

这证明当前语料的迁移没有降低所测召回，且本机部署下检索适配层延迟降低；它不是数据库产品的通用性能排名。Milvus 沿用原 Strong 读取配置，Qdrant 使用单机服务和同步完成的写入，两者服务端实现、分词和调度不同。20 条问题只有一篇论文且不含全量负例，三次重复也不是 60 条独立问题，100% Recall 不能外推到大库或跨论文任务。表中时间不包含 embedding、模型生成、审核或 Rerank；首次导入依赖、模型加载和网络重试不计入预热后样本。

另外对 Qdrant 完整 `service.search` 做了 20 对真实远程 Reranker 开关对照，各问题运行一对，采用 4 个 CPU 计算线程并复用本地模型缓存。Hit@1 从 75% 提高到 100%，Recall@5 均为 100%；包含 embedding 的调用中位耗时从 160.37 ms 增至 4783.57 ms，配对增加耗时的中位数为 4625.07 ms。两组均无降级，说明接口正常接入、首位排序在当前样本上改善，但远程精排约增加 4.6 秒，不能描述为免费收益。明细位于 `scholar-workspace/qdrant-migration/rerank-eval/20261208-181428/`。这是端到端开关对照，不是固定有序候选下的独立精排评分实验。

20 对调用的候选父块集合全部相同，其中 17 对的候选顺序也相同，3 对顺序不同。因此上述结果只解释实际检索链路开关后的表现，不把变化全部归因于同一有序输入上的 Reranker。

真实聊天模型沿用 `DeepSeek_CSU` 预设的 `DeepSeek` 别名，固定历史回放“首问、指代追问、指定引用追问”各 3 次，9/9 通过，每轮均为 3 次聊天模型调用，远程精排请求另计。所有回答通过独立 Grounding 审核、逐字引文与来源页码校验；三次引用追问均只返回原来的指定引文，最终展示与已审核工具答案一致。整轮耗时中位数 27.38 秒、最大 49.18 秒，模型生成/审核与精排仍是主要等待来源，不能把检索层的毫秒级收益直接描述为整轮问答加速。回放日志为 `scholar-workspace/live-e2e/events-20261208-181637.jsonl`，逐项校验汇总为 `scholar-workspace/qdrant-migration/live-replay-summary.json`。回放用既有成功历史分别初始化各题，不将其冒充九轮连续对话；没有启动真实渠道或创建启用的定时任务。

在旧 Milvus/etcd/MinIO 均停止后，另开一个无历史的新会话，实际连续完成同样三问（不预置答案），耗时分别为 33.92、15.88、13.55 秒。3/3 通过独立审核、原文/页码与最终展示校验，第三问准确回读第二问刚生成的第一条引文，没有扩展邻块。每轮 3 次聊天模型调用，远程精排另计。日志为 `scholar-workspace/live-e2e/events-20261208-182227.jsonl`，校验汇总为 `scholar-workspace/qdrant-migration/live-continuous-summary.json`。这是连续对话冒烟验证，不能与固定历史重复样本混算延迟分布。
