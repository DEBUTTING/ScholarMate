# ScholarMate · 科研增强型个人助手

基于 nanobot 扩展论文收藏、多轮研读与研究动态跟进能力。科研业务集中在独立的 `scholarmate/` 包中，复用底座的工具执行、Memory、Dream、Cron 和微信渠道。

## 核心能力

- **论文知识库**：arXiv 发现与收藏、PDF 解析、父子分块；PostgreSQL 保存论文与父块，Qdrant 保存子块向量，结合 BGE-M3、BM25、RRF 和可选 Rerank 检索。
- **证据驱动问答**：多轮指代消解、原文回读、证据补检、逐字引文校验与独立 Grounding 审核；引用追问限定在原引用范围内。
- **研究记忆**：研究偏好、持久任务和会话状态接入 Memory/Dream，依据上下文预算压缩，并保留来源与冲突处理规则。
- **主动简报**：复用 Cron 和渠道 outbox，按研究偏好发现论文、去重、生成并审核简报，投递到已配置渠道。

## 目录

```text
scholarmate/          论文库、检索、问答、记忆、简报等领域实现
nanobot/             nanobot 运行底座及 ScholarMate 工具适配器
configs/             示例配置，不含真实密钥
deploy/              PostgreSQL、Qdrant 等依赖服务的 Compose 配置
tests/scholar/       科研模块的单元与存储集成测试
scripts/scholar_*.py  真实模型联调、复测与统计入口
docs/project/        使用指南、设计与实测记录
webui/、tui/         底座已有交互端
packages/            交互端共享协议
```

`nanobot/agent/tools/scholar*.py` 负责把领域能力注册到现有 Agent。保留 `nanobot` 包名、配置格式与渠道协议，便于复用底座；本项目不是 nanobot 官方发行版。

## 快速开始

需要 Python 3.11+ 和 Docker Compose。首次使用 BGE-M3 需要下载模型；BM25 使用 FastEmbed 的英文分词资源与 Qdrant IDF。

```bash
python -m venv .venv
# 激活虚拟环境后执行
python -m pip install -e ".[scholar]"
docker compose -f deploy/compose.yml up -d --wait
python -m scholarmate --workspace ./scholar-workspace --config configs/scholar.example.json init
python -m scholarmate --workspace ./scholar-workspace --config configs/scholar.example.json collect 2005.11401
python -m scholarmate --workspace ./scholar-workspace --config configs/scholar.example.json search "RAG-Sequence 与 RAG-Token 有何区别？" --sparse-query "RAG Sequence RAG Token differences"
```

安装后也可使用 `scholarmate` 命令。以上论文库命令不依赖聊天模型；问答、记忆整合和简报需要配置真实模型。微信渠道还需登录并配置投递目标，默认不会自动启用推送。完整步骤见[使用指南](docs/project/usage.md)，配置说明见 [configs](configs/README.md)。

开发安装默认跳过 WebUI 构建；如需使用，按 [WebUI 说明](webui/README.md)构建。源码更新使用本仓库的 Git 提交与本地安装，不使用底座的官方发行版更新入口覆盖定制代码。

## 验证与效果范围

```bash
python -m pip install -e ".[scholar,dev]"
python -m pytest tests/scholar tests/agent/test_runner_direct_result.py tests/config/test_tool_config_boundaries.py -q
python -m scripts.check_import_boundaries
# 启动依赖服务后，设置 SCHOLAR_INTEGRATION=1 再运行存储集成测试
python -m pytest tests/scholar/test_integration.py -q
```

以下为迁移前 Milvus 版本的历史实测，不能直接视为当前 Qdrant 版本的指标。Qdrant 的迁移与复测见[迁移说明](docs/project/qdrant-migration.md)。

路由与 NLU 合并的小样本真实模型对照中，同 3 个问题各重复 3 次，每轮模型调用数中位数从 **4 次降为 3 次**，整轮耗时中位数从 **36.76 秒降为 25.03 秒**，保留独立证据审核。该结果不是大规模准确率或生产性能承诺，详见[对照记录](docs/project/merged-routing.md)。远程精排改善了小语料上的首位排序，但带来额外延迟，详见[精排评测](docs/project/rerank-evaluation.md)。

## 文档与来源

- [项目文档索引](docs/project/README.md) · [底座文档](docs/README.md)
- [代码来源与复用边界](docs/PROVENANCE.md)
- [贡献与验证](CONTRIBUTING.md) · [发布准备](docs/PUBLISHING.md)

保留 nanobot 的许可证和第三方声明，见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
