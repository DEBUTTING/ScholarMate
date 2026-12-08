# 代码来源与复用边界

| 来源 | 复用范围 |
| --- | --- |
| [HKUDS/nanobot](https://github.com/HKUDS/nanobot) | Agent 执行、工具、渠道、Memory/Dream、Cron、WebUI/TUI 等底座；保留原包名和许可证 |
| [PaperAgent](https://github.com/DaoshanGui/PaperAgent) | PDF 解析、arXiv 发现、分块、多轮问答与引用验证代码的领域化改编；具体来源保留在模块注释中 |
| [EchoMind](https://github.com/Dreamt0511/EchoMind) | 父子块混合检索与检索降级的设计参考 |

nanobot 本地开发起点为 `25ed91ffe`。ScholarMate 增强集中在 `scholarmate/`、`nanobot/agent/tools/scholar*.py` 及 Memory、Cron、渠道 outbox 的扩展位置，包含收藏恢复、证据范围校验、研究记忆、简报投递与路由合并。

底座及依赖的版权和授权声明见 [LICENSE](../LICENSE)、[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。此处区分复用与项目增强，不将上游实现描述为从零开发。
