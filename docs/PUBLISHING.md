# GitHub 源码发布

本地开发仓库保留底座历史、领域实现和验证过程。公开发布副本以当前已审查源码建立独立 `main` 初始提交，不携带运行日志、个人配置、论文数据或本地开发历史。来源与许可证仍保留，详见 [PROVENANCE](PROVENANCE.md)。这不是向 PyPI 或 nanobot 上游发布发行版。

## 发布内容

- 包含 `scholarmate/`、底座与适配器、测试、示例配置、部署文件和文档。
- 排除 `.venv/`、依赖目录、`scholar-workspace/`、`scholar.local.json`、模型缓存、构建产物和原始模型响应。
- 原始指标来源范围见[项目文档](project/README.md#证据范围)，不把本次代码回归描述为新的效果评测。
- GitHub Actions 只做验证，不推送镜像、不发布 PyPI 包、不向上游提交内容。

准备好空 GitHub 仓库后，在发布副本中设置你自己的远端，再推送 `main`。不要把 `upstream` 或本地 nanobot 参考仓库当成发布目标。首次公开前确认仓库可见性与源代码授权范围。

```bash
git remote add origin https://github.com/YOUR_ACCOUNT/ScholarMate.git
git push -u origin main
```

`YOUR_ACCOUNT` 是占位符，必须替换成实际账户。私有密钥和渠道登录信息只在运行环境配置，不写入 GitHub Actions 日志或源码。
