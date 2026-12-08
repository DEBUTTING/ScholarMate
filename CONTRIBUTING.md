# 开发 ScholarMate

领域功能优先放入 `scholarmate/`；接入 Agent 的工具、配置和上下文边界位于 `nanobot/agent/tools/`。不把论文业务直接写入 Agent 执行循环。修改前阅读 [AGENTS.md](AGENTS.md) 和 [.agent/design.md](.agent/design.md)。

```bash
python -m pip install -e ".[scholar,dev]"
python -m pytest tests/scholar tests/agent/test_runner_direct_result.py tests/config/test_tool_config_boundaries.py -q
python -m scripts.check_import_boundaries
```

真实 PostgreSQL/Milvus 集成通过 `SCHOLAR_INTEGRATION=1` 显式启用；真实模型脚本需要自己的配置并产生供应商费用。不得把脚本化模型测试写成模型准确率评测，也不删除失败样本来改善统计结果。

保持领域逻辑、持久化和工具边界的现有覆盖；涉及记忆、调度或渠道时补跑对应底座用例。不要整体格式化上游代码。提交前检查凭据、运行产物、文档链接和来源声明。交互端开发方式见各目录 README。
