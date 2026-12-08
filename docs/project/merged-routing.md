# ScholarMate 外层路由与 NLU 合并

本轮把论文问答的结构化理解放到 nanobot 原有工具选择请求中，复用 `ask_library`、`QuestionPlan`、补检循环、一次内容修复和独立 Grounding 审核。正常路径由“外层选择工具 → NLU → Reflect/生成 → Grounding”变为“外层选择工具并生成 route → 服务端解析计划 → Reflect/生成 → Grounding”，目标是每题少一次模型请求。没有修改 Agent 核心循环、模型配置或审核策略。

## 实现与边界

- `AgentRoute` 是工具参数边界，只有意图、独立查询、英文检索词、历史版本/轮次、引文编号和澄清问题。服务端从当前会话记录还原论文和段落 ID，再复用现有 `QuestionPlan`；外层不复制长证据 ID，也不决定证据是否足够。
- 通过现有 `runtime_context_provider` 提供有版本的精简会话索引，最多 6000 字符，只包含问题、主题、引用编号和标题。全文引文、旧答案和证据哈希不再复制到该索引。历史依旧是数据，不能作为证据或授权。投影只读 PostgreSQL，不初始化 Milvus 或加载嵌入模型；读取等待最多 2 秒，失败时不阻塞通用助手继续处理。临时会话不读取持久历史。
- 按当前 workspace、session key 和 generation 隔离历史。依赖历史的 route 需要匹配当前数据库 revision；没有计划、历史版本过期、所选轮次引用超过现有计划容量或缺少必要独立查询时，复用原有 NLU。非法类型或字段组合由工具边界拒绝。显式 `[n]` 与计划编号集合不一致时回到原有 NLU，避免外层擅自扩大或丢弃引用范围。
- 多论文比较保留所选历史轮次的全部相关论文/段落；独立问题不继承旧论文过滤。引用编号在指定历史轮次内解析，后续回读当前原文、原引文允许集合、禁止扩展相邻证据、语义审核和直接交付规则均保留。
- 合并计划在原始历史轮次上执行，完成后才复用原有 Memory 压缩并保存，避免四轮历史轮转改变 `history_turn` 的含义。未合并路径保持原有压缩顺序；版本冲突仍拒绝保存。
- 直接工具调用、旧客户端和没有可用历史投影的请求仍支持原有内部 NLU。多任务子问题或后续注入消息可显式指定 `question`；普通问题保留原始用户消息，结构化改写只放在 route 中。

追踪中 `NLU.status=merged` 表示复用了外层计划，内部 NLU 模型调用数为零；`Route.status=fallback` 表示退回原有 NLU。报告增加 `merged_nlu_turns`、`native_nlu_requests` 与 `median_understanding_seconds`，后者统计外层加内部 NLU 的总耗时，避免把外层承接 NLU 后的较大请求单独误判为退化。

## 验证方式

同三题每题重复三次，历史来自 `scholar-workspace/live-e2e/events-20261206-234115.jsonl`，每题使用独立会话并预置相同成功历史。第一题比较 RAG-Sequence/RAG-Token，第二题代词追问，第三题询问上一轮 `[1]` 的出处和支持结论。模型为 `DeepSeek_CSU` / `DeepSeek`，精排为 `Reranker`，阶段超时 45 秒，独立审核始终启用。严格通过要求完整回答、引用与语料匹配、独立审核通过、外层原样交付；第三题还要求仅有原指定引文。所有失败和超时计入总体耗时。

基线预热期间本机 Milvus 正在重启，约 157 秒后恢复健康；恢复后的检索预热成功，才开始计时样本。预热单独记录，不计入问答延迟；这不是服务冷启动性能比较。两组串行执行，不互相争用 API 并发。没有启动微信渠道、推送消息或创建启用的 Cron 任务。

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
.venv/Scripts/python.exe -m scripts.scholar_live_smoke --replay-source scholar-workspace/live-e2e/events-20261206-234115.jsonl --repeats 3 --label merged_route --capture-structured --warm-retrieval
```

## 真实模型结果

| 指标 | 合并前 | 合并后 |
| --- | ---: | ---: |
| 严格通过 | 8/9 | 9/9 |
| 全样本平均整轮耗时 | 39.31 秒 | 28.47 秒 |
| 全样本中位整轮耗时 | 36.76 秒 | 25.03 秒 |
| 全样本最大整轮耗时 | 81.04 秒 | 37.82 秒 |
| 成功样本平均整轮耗时 | 34.09 秒 | 28.47 秒 |
| 路由 + NLU 模型耗时中位值 | 12.971 秒 | 6.888 秒 |
| 单看外层模型耗时中位值 | 5.207 秒 | 6.888 秒 |
| 每题模型调用数中位值 | 4 | 3 |
| 全组模型请求数 | 38 | 27 |
| 内部 NLU 请求数 | 9 | 0 |
| 成功采用合并计划的题数 | 0 | 9 |
| API 报告输入 Token 合计 | 86,482 | 75,612 |
| API 报告输出 Token 合计 | 12,652 | 7,999 |

合并后全部 9 题均实际走合并计划，每题恰好 3 次模型请求，没有 NLU 回退、Generate 修复或超时；9 次独立 Grounding 全部执行。17 条最终引用均通过语料快照核验，最终交付与工具审定答案一致。三次引用追问各只有原指定引文，未补检相邻段落。对比问题的三次答案也均说明了 RAG-Sequence 的序列级文档选择与 RAG-Token 的逐 token 文档选择。

基线一次初始草稿包含非逐字引文，进入修复后超时，耗时 81.04 秒；另一次引用追问的章节位置断言被独立审核否决，修复后重新审核通过，耗时 51.46 秒。两者都计入统计。全样本平均下降约 27.6%，只比较完整成功样本平均值则下降约 16.5%；路由与 NLU 合计的模型耗时中位值下降约 46.9%。外层本身承接了结构化理解工作，耗时略升，收益来自省掉内部重复理解和一次串行模型请求。

“路由 + NLU”列统计模型调用耗时，未包含会话索引数据库读取；整轮计时包含该部分及检索、审核、状态保存。Token 为 API 已返回的 usage，取消请求可能没有最终 usage，因此不能当成完整账单核算。总耗时变化同时包含生成长度、修复次数和服务波动，不能全部归因于省掉 NLU；结构上少一次调用则已经逐题验证。

| 问题 | 合并前三次耗时 | 合并后三次耗时 |
| --- | --- | --- |
| RAG-Sequence / RAG-Token 区别 | 81.04 / 38.02 / 38.05 秒 | 31.75 / 36.77 / 37.82 秒 |
| 代词追问 | 30.53 / 27.71 / 26.64 秒 | 23.28 / 23.69 / 21.77 秒 |
| 上一轮 `[1]` 的出处与含义 | 36.76 / 23.59 / 51.46 秒 | 25.03 / 19.44 / 36.68 秒 |

长尾仍有剩余：合并后的最后一次引用追问中，Reflect 用时 22.16 秒、Grounding 用时 8.23 秒；首次主题检索也可能受远程 Reranker 延迟影响。本轮 9 个样本没有超时，不代表生产环境长尾已消除，也不能据此估计稳定 P95。

## 自动化验证与记录

- Scholar、配置边界和直接交付回归：163 passed、11 skipped。新增覆盖合并路径跳过 NLU 但审核仍可否决、相邻引文修复/拒答、多论文比较、独立问题不继承历史过滤、过期版本回退、非法计划、会话/项目/临时请求隔离、显式编号不能被扩大或丢失，以及先执行历史引用再压缩。
- 真实 PostgreSQL/Milvus 集成：3 passed、8 deselected。五轮问答的原始和合并路径均通过，包括偏好、持久化和原生压缩；内部模型调用由 15 次降到 10 次。该项模型为测试替身，与上面的真实模型实测分开统计。
- 路由投影后来取消了字段级截断，过长历史会整体回到原有 NLU，防止截掉指代条件；相关 72 项问答测试再次通过。这不改变本次固定种子的投影：问题、主题、标题均低于原截断阈值，真实模型测量输入未因此改变。
- Ruff、BasedPyright、导入边界和 `git diff --check` 通过。

基线日志 `scholar-workspace/live-e2e/events-20261207-111031.jsonl`，新版日志 `scholar-workspace/live-e2e/events-20261207-111913.jsonl`，机器报告 `scholar-workspace/live-e2e/replay-comparison-merged-routing-20261207.json`。原始日志包含每次模型/精排调用、外层工具参数、阶段输出、耗时和安全状态。以下命令重新计算两组已保存的结果：

```powershell
.venv/Scripts/python.exe -m scripts.scholar_replay_report --baseline scholar-workspace/live-e2e/events-20261207-111031.jsonl --candidate scholar-workspace/live-e2e/events-20261207-111913.jsonl --corpus scholar-workspace/rerank-eval/20261206-162902/corpus.json --seed scholar-workspace/live-e2e/events-20261206-234115.jsonl --output scholar-workspace/live-e2e/replay-comparison-merged-routing-20261207.json
```
