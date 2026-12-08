# ScholarMate 项目文档

| 主题 | 文档 |
| --- | --- |
| Qdrant 迁移与复测 | [索引迁移](qdrant-migration.md) |
| 安装、配置与实现 | [使用指南](usage.md) |
| 真实模型完整链路 | [联调记录](live-validation.md) |
| 精排质量与延迟 | [Rerank 对照](rerank-evaluation.md) |
| 生成、审核与引用 | [问答优化](answer-optimization.md) |
| 长尾与超时 | [长尾延迟](tail-latency.md)、[重复对照](repeated-latency.md) |
| 外层路由与引用范围 | [路由优化](routing-focus.md) |
| 路由与 NLU 合并 | [调用与延迟对照](merged-routing.md) |

## 证据范围

保留阶段性设计、实测结果及样本限制。原始模型响应、论文原文、会话状态与运行日志留在本地忽略的 `scholar-workspace/` 中，没有随源码发布。报告内的运行文件名用于定位实验，不能据此认为 GitHub 包含全部原始材料。目录重组不代表重新测量效果指标；重跑需固定语料、模型配置与问题集，并保留失败样本。
