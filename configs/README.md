# 配置

`scholar.example.json` 是独立论文库 CLI 的平铺配置。复制到根目录的 `scholar.local.json` 后修改，该本地文件已被 Git 忽略。它不是完整的 nanobot 配置，不能直接替换个人助手配置。

接入助手时，将对应字段放到 nanobot 配置的 `tools.scholar` 中，模型凭据仍由底座管理。完整示例见[使用指南](../docs/project/usage.md)。不要提交个人配置、渠道凭据、论文原文或会话数据库；示例数据库密码仅用于本机演示。
