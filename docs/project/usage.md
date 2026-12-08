# ScholarMate：论文库与多轮证据问答

第一阶段实现论文发现、收藏、PDF 解析、父子块索引与检索；第二阶段加入多轮指代消解、证据回读与补检、回答级引用校验；第三阶段接入用户研究偏好、持久任务、Dream 增量整合与研究上下文压缩；第四阶段复用原生 Cron 和微信渠道实现个性化论文简报。新能力通过默认关闭的 ScholarMate 领域工具接入，第三阶段为原生 MemoryStore 增加受限 Dream 扩展接口，第四阶段为 Cron 增加领域执行器注册、为渠道 outbox 增加幂等键和状态查询。阅读界面尚未实现。

外层低延迟预设、引用追问的严格范围约束及重复实测见 [外层路由与引用范围优化](routing-focus.md)。

后续通过工具参数合并外层路由与内部 NLU，设计、回退边界及重复测试见 [外层路由与 NLU 合并](merged-routing.md)。

## 安装和启动

需要 Python 3.11+、Docker、约 3 GB 模型缓存空间及足够的 CPU 内存。首次使用 BGE-M3 会下载模型；模型加载和 CPU 索引可能耗时数分钟。论文库 CLI 无需 LLM；第二阶段问答使用 nanobot 当前请求选定的模型，按该模型的实际计费方式产生调用开销。

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml --extra scholar
docker compose -f deploy/compose.yml up -d --wait --wait-timeout 180
.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace --config configs/scholar.example.json init
```

使用 Docker Compose 启动依赖服务；容器仅绑定本机回环地址。

复制 `configs/scholar.example.json` 为被忽略的 `scholar.local.json`，按需要设置 `modelCache`、`device` 和连接地址。可将 `modelCache` 指向 `<model-cache>` 复用已有模型缓存；也可将 `embeddingModel` 指向已下载的具体模型快照目录。默认 BGE-M3 维度为 1024，切换模型必须同步修改维度，并使用新的 collection。`embeddingRevision` 可固定模型版本；生产评测应记录具体 revision。`rerankerModel` 默认未设置，需要精排时可指定 `BAAI/bge-reranker-base`。

也支持远程 `/rerank` 接口。当前中南大学接口已验证支持模型名 `Reranker`；可在 ScholarConfig 中配置如下字段，或放到 nanobot 配置的 `tools.scholar` 中：

```json
{
  "rerankerModel": "Reranker",
  "rerankerPreset": "DeepSeek_CSU",
  "rerankerTimeoutSeconds": 10
}
```

`rerankerPreset` 仅复用已配置 preset 的连接地址、密钥、请求头及代理，实际请求模型为 `rerankerModel`，不会更改问答模型。默认从 nanobot 当前配置路径读取；独立联调或多实例运行可用 `rerankerConfigPath` 指定原始 nanobot 配置的绝对路径，避免测试实例切换 home 后找不到凭据。凭据不复制进 ScholarMate 配置或报告。不设置 `rerankerPreset` 时继续使用本地 CrossEncoder 模型。

远程精排对 RRF 合并后的父块候选完整评分，再返回 top_k。响应索引必须完整、唯一且分数有限；接口超时、错误、重定向或响应校验失败时保留原召回顺序，并记录 rerank 降级。新接口使用原有 URL guard，拒绝转发重定向请求中的凭据，响应大小限制为 1 MiB。切换精排模型不改变向量指纹，不需要重新入库。

## 从 CLI 跑通

```powershell
# 搜索 arXiv 的标题、摘要和身份；不下载，也不当作全文证据。
.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace discover 'ti:"retrieval augmented generation"'

# 自动查询元数据，解析为明确的 arXiv 版本，再下载、解析和入库。
.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace --config scholar.local.json collect 2005.11401

# 本地文件必须位于工作区或 nanobot 明确允许的媒体上传目录中。
.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace --config scholar.local.json collect paper.pdf --local

.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace --config scholar.local.json search '如何利用检索证据回答问题？' --sparse-query 'retrieval evidence for question answering' --top-k 3
.venv/Scripts/python.exe -m scholarmate --workspace ./scholar-workspace --config scholar.local.json status 'arxiv:2005.11401'
```

第一阶段的 collect 会等待入库结束；它在工具线程中执行，避免阻塞 Agent 事件循环，但不是持久化后台任务队列。若调用方取消等待，工作线程可能仍在执行，应先查询状态再重试。进程崩溃后允许重新提交同一来源恢复，不会自动重新调度历史任务。

## 接入 nanobot

在独立的 ScholarMate nanobot 配置中合并以下片段，不覆盖原有模型和渠道配置。CLI 的 scholar 配置是扁平对象，nanobot 配置则嵌套在 `tools.scholar`。

```json
{
  "tools": {
    "scholar": {
      "enable": true,
      "postgresDsn": "postgresql://scholarmate:scholarmate@127.0.0.1:55432/scholarmate",
      "qdrantUrl": "http://127.0.0.1:6333",
      "collection": "scholarmate_chunks",
      "embeddingModel": "BAAI/bge-m3",
      "embeddingDimension": 1024,
      "device": "cpu"
    }
  }
}
```

启用后自动注册 `search_papers`、`collect_paper`、`get_import_status`、`ask_library` 和 `research_memory`；具有 Cron、MessageBus 和模型运行时的环境还会注册 `scholar_briefing`。原始证据工具 `search_library`、`retrieve_passage` 默认不暴露给外层 Agent，调试时可设置 `tools.scholar.rawEvidenceTools=true`；这是为了避免模型绕过 `ask_library` 直接用原始检索结果解释引用，导致跳过审核及研究状态更新。问答内部照常检索、回读和补检，CLI 也可直接检查原始检索结果。主循环向工具上下文传入已有 MemoryStore 和模型加载方法，领域行为仍在工具和 scholar 模块中。数据库和模型在第一次使用入库或检索工具时初始化，未启用时无需安装 scholar 可选依赖。论文库按当前工作区绝对路径隔离；该边界是同一可信个人助手内的逻辑隔离，不是数据库多租户认证。移动工作区会产生新的 library 标识，旧数据不会被隐式并入。

## 第二阶段：在 nanobot 中连续研读

将上面的 `tools.scholar` 配置并入 nanobot，使用已经配置好模型的 CLI 或 Gateway 会话。务必让当前工作区与入库时的 `--workspace` 一致，并保持模型、revision、分块和 collection 配置一致，否则会检索到另一套库或索引配置。新代码启动时自动创建 `scholar_research_sessions` 表，已有论文不需要重新入库。

可以在同一会话依次提出：“根据已收藏的 RAG 论文，解释它如何组合检索器与生成器。”“它在生成过程中如何使用检索结果？”“上一条回答的 [1] 在原文哪里？如果证据不够请继续查。”“比较这篇论文与另一篇已收藏论文的训练方式。”内置 `scholar` skill 和工具描述会引导 Agent 使用 `ask_library`；工具输出保留 `status`、`answer`、`references`、`validation` 和阶段 `trace`。第三阶段启用后，研究上下文达到预算或四轮窗口时会压缩旧轮次，保留最近一轮原文和最多八个旧引用身份；普通聊天不自动导入该问答状态，对象不明确时应重新提供论文标题。

| 环节 | 实现与边界 |
| --- | --- |
| 问题理解 | 复用 PaperAgent 的独立问题/追问分流、Query 改写和英文稀疏查询契约；模型产生结构化输出，已知论文 ID 和历史引用 ID 必须来自本会话或显式选择。独立问题不继承上一篇论文的过滤条件，歧义返回澄清。 |
| 证据补检 | 已引用的追问先回读当前有效版本的父块，再由模型决定是否展开相邻父块或针对缺失事实重新搜索。默认最多 4 次证据调用，重复请求和超预算请求停止。只引用本轮实际读取的证据，历史回答不作为事实依据。 |
| 引用校验 | 先检查论文/父块配对、引文是否为原文连续片段，再单独调用模型逐条审核论断支持关系。所有论断都必须接受审核；失败最多重写一次，仍不通过则拒答。页码、标题和引用编号由服务端生成。 |
| 会话隔离 | PostgreSQL 持久化最近四轮研究上下文，以工作区、nanobot session key 和 session generation 隔离；重启工具可继续追问，重置会话不会读取旧 generation。revision 条件更新防止并发旧结果覆盖新状态；临时请求不读写研究状态。 |
| 运行预算 | 使用当前请求的 nanobot provider/model，不另建 nano-cc Agent。结构化输出只允许一次格式修复；每次模型请求检查上下文预算，最多传入 12 个父块、48,000 字符原文，默认整轮超时 180 秒。取消向上传播，失败不输出未校验的回答正文。 |

可在 `tools.scholar` 中设置 `qaMaxEvidenceCalls`（默认 4，范围 2–6）和 `qaTimeoutSeconds`（默认 180，范围 10–600）。普通成功问题通常需要 NLU、Reflect（证据判断与首稿）、Grounding 三次内部模型调用，外层工具选择另算一次。Reflect 证据不足时仍补检；Generate 只在首稿校验失败时修复一次，修复后重新独立审核。适合能稳定输出 JSON 的模型。首次冷启动模型可先用第一阶段 CLI 检索预热，避免加载时间占用问答预算。

外层可用 `ask_library({})` 复用 RequestContext 中发起本轮的原始用户消息，避免模型重新输出整段问题；缩小提问范围或处理后来注入的消息时必须显式传 `question`。空白、缺失或超过 4000 字符的原始问题会在 I/O 前拒绝。Reflect 包含首稿生成，因此与修复 Generate 共用 `generationReasoningEffort`；独立 Grounding 的 `auditReasoningEffort` 不变。

`qaStageTimeoutSeconds` 默认 45 秒（5–120），限制一次逻辑阶段，包括原生 provider 重试、Retry-After 等待及最多一次 JSON 格式修复；补检触发的新 Reflect 是新的逻辑阶段，仍受整轮预算限制。超时取消当前请求，审核未完成则不发布草稿、不保存本轮研究状态。独立问答直接显示工具提供的安全失败提示，保留工具错误状态，不再额外调用外层模型解释失败。整轮预算不含外层首次决定调用工具的时间，因此不是用户从发消息开始的严格 180 秒 SLA。

问答内部使用 nanobot 原生流式 provider 与重试，完整响应保留在内部，流式草稿和审核中间内容不推送给用户。观察器记录首字等待与后续生成耗时；没有通过额外重试循环叠加请求。生成阶段用临时短编号表示父块，服务端恢复真实证据 ID 后再进行引用校验及独立审核；正文、数值、否定、来源和证据完整性不因编号缩短而截断。

`retrieve_passage` 接收 `evidence_id` 和 `context=0|1`，可回读原文或前后各一个父块；旧版本、其他工作区或指定论文范围外的 ID 返回空。保留的历史状态不会把旧 ID 当作有效证据。旧 generation 的研究状态暂时保留在数据库中，不自动清理。

引用存在与引文匹配是确定性检查；“引文是否支持结论”、指代消解和证据充分性仍是模型判断，需要人工评测。单独调用 `ask_library` 时，通过既有 `final_content` 协议复用主循环的持久化和投递，保留已审核正文与引用编号；混合工具调用和中途注入继续走主循环，不能把该协议理解为绕过执行权限。

## 第三阶段：会话、画像与持久任务

`tools.scholar.enable=true` 时，`memoryEnable` 默认开启。可以在普通 nanobot 会话中说：“记住我主要研究 RAG 和 coding agent，不关注生物应用。”“记录任务：比较两篇论文的训练方式，目前缺少第二篇的实验结果。”“比较任务已完成。”“忘记我的研究方向。”Agent 使用 `research_memory` 先读取 revision 与已有 key，再提交当前用户原话支持的更新；同一事实更正时复用同一 key。记录的任务不会自动执行，也不会自动创建 Cron。新会话中的记忆通过原生 runtime context 扩展按需注入；`ask_library` 也会把任务目标作为显式续接请求的语境，把偏好作为回答风格提示，而不当作论文证据。

| 层次 | 存储与复用方式 |
| --- | --- |
| 原始会话与通用长期记忆 | 继续由 nanobot 的 sessions.sqlite3、MemoryStore、USER.md、MEMORY.md 与原生压缩流程管理。 |
| 研究工作上下文 | PostgreSQL `scholar_research_sessions` 保存近期问答、压缩摘要与独立引用身份。达到 `researchContextTokens` 或四轮窗口时，调用原生 `MemoryArchiver.archive`；压缩模型失败时复用其有界原始片段回退。最近一轮完整保留，旧引用最多保留八个，摘要最多 1,024 tokens。 |
| 用户研究画像与持久任务 | 原生 Agent 工作区的 `memory/scholar/RESEARCH.json` 保存类型化记录、用户原话来源、会话来源哈希、更新时间、状态和可选过期时间。数据不依赖 PostgreSQL/Qdrant，即使论文检索服务停止，记忆工具仍可用。 |
| Dream 增量整合 | 对上述 JSON 的更新先成为有序事件，读取时立即应用；原生 `/dream` 或已启用的 Dream 定时任务调用受限 `consolidate_research_memory`，折叠同 key 的更新、保留最新更正、处理遗忘并清理过期记录。即使没有新的普通历史摘要，待处理事件也能触发 Dream；原生 Git 审计纳入该文件。 |

研究记忆按“当前项目路径 + 渠道 + 可信 sender_id（缺失时使用稳定私聊 ID；本地 CLI/WebUI 有本地回退身份）”分区。同一身份的新会话可以复用偏好与任务，重置会话只清除对应问答上下文，不清除长期研究记忆；不同项目、不同外部身份和不同渠道不会自动合并。临时会话不读取或修改这些记录。这是个人助手内的逻辑隔离，不替代多租户权限系统；nanobot 原有通用长期记忆仍遵循其原来的作用域。

写入需携带最新 revision，跨实例文件锁和原子替换保证并发写入不会静默覆盖；冲突要求重新读取后再更新。完全重复的同 key 更新不增加事件。任务支持 `active`、`blocked`、`done`、`cancelled`，状态更新保留原任务目标和用户最新说明。过期记录立即停止注入；Dream 物理清理过期条目，以及关闭超过 30 天的任务。`forget` 立即从有效视图移除记录，下次 Dream 折叠删除事件；它不抹除已有 Git 审计历史。

压缩摘要只用于消解指代和续接工作，不写入长期研究画像，也不作为回答证据；压缩后的引用追问仍需重新读取当前有效论文版本。画像更新只接受当前用户原话中存在的片段，不从模型回答或论文内容自动抽取偏好。原话片段是否表达了适合保存的偏好、任务，以及其语义范围，仍依赖外层 Agent 的判断；确定性校验保证的是来源存在、字段结构、版本与存储边界。

可在 `tools.scholar` 中调整：

```json
{
  "memoryEnable": true,
  "memoryContextChars": 4000,
  "researchContextTokens": 6000,
  "researchCompactTimeoutSeconds": 15,
  "routingReasoningEffort": "none",
  "generationReasoningEffort": "none",
  "auditReasoningEffort": "none"
}
```

`memoryContextChars` 限制每轮注入的有效记忆正文，按整条记录选择，不截断否定或条件，未选中的数量以 `omitted` 返回，可通过 `research_memory(action="read")` 查询。研究状态的模型输入去除重复引文，只保留引用身份；模型请求仍由第二阶段的上下文预算检查兜底。压缩发生时 trace 增加 `MemoryCompact` 阶段及实际耗时。单个长期记忆文件最多容纳 200 条有效记录、100 条未整合事件，达到限额时明确提示整合或遗忘旧内容，不会无限膨胀。

`routingReasoningEffort` 通过 nanobot 原生 provider 参数控制 NLU、简报查询规划和研究摘要的推理强度；`generationReasoningEffort`、`auditReasoningEffort` 分别控制论文问答 Generate 和 Grounding。三项默认 `"none"`，可设 `"low"` 或 `null`（继承请求配置）；实际支持程度取决于模型接口。没有缩减输出预算，截断仍报错，精确引文校验、独立审核和有界修复始终保留。Reflect、简报生成与简报审核仍沿用请求的推理配置。上下文投影保留完整父块正文，移除重复命中子块及论文摘要；简报审核仅接收入选论文的完整摘要与用户偏好，不再重复读取全部候选。

研究摘要仍复用 MemoryArchiver，输入按轮保留有界的问题、消解后的主题及旧回答片段，去除参考文献尾部，避免旧长回答挤掉后续纠正。如果只是达到四轮窗口上限、实际上下文仍在预算内，直接使用原生有界原始检查点，trace 标记 `bounded_checkpoint`，不等待模型。实际超出上下文预算时仍调用模型摘要；`researchCompactTimeoutSeconds` 默认 15 秒，超时取消摘要调用并通过同一原生零输入预算路径回退，trace 标记 `timeout_fallback`。最新一轮与引用身份单独保留。模型截断、异常和空摘要继续使用原生回退。外部取消不会被吞掉；摘要不写入长期画像，旧回答片段不作为论文证据。检查点有长度上限，不能保证保留任意长历史的所有细节。

引用以“论文、父块、规范化引文”去重编号，同一父块的不同引文分别编号；同一引文再次使用时复用编号。回答尾部展示各编号对应的原文、页码与来源，结构化 references 保留证据 ID 供回读。历史路由只复用结论与编号关系，完整引文仍以本轮原文校验为准。

编号追问由 NLU 指明历史轮次与原引用编号，服务端从 ResearchState 取出原句及对应论断，重新读取当前父块后再送入 Reflect、Generate 和 Grounding。原论断仅用于定位，不作为证据；不存在的编号要求澄清，当前版本中无法匹配原句则拒答。生成必须复用被追问的原引文，并围绕它说明位置与含义，不把整块原文作为新的泛化总结对象。

独立 `ask_library` 调用通过 ToolResult 的 `final_content` 返回已审核正文，复用 runner 的最终消息持久化、渠道投递和中途消息处理，不再让外层模型改写引用编号。仅当它是该批次唯一且显式携带用户正文的调用时直接结束；受控错误也可携带安全失败说明，同时保留 `is_error`、错误码与工具事件状态。混合工具批次仍继续执行流程，工具描述要求先完成其他任务、最后单独调用论文问答。该协议同样直接展示澄清/拒答，不把内部 Trace 当作用户答案。

引文校验对 PDF 的行尾英文断词做限定处理：如模型复制 `compare`、原文为 `com-\npare`，通过字符位置映射恢复原文片段，再交给独立审核并展示。仅允许行尾英文连字符与空白差异，不做模糊匹配，不接受数字、否定或用词变化；来源、父块身份和论断支持关系仍需校验。

有限补检后，还检查问题中含数字的英文标识符（例如 `GPT-5`）是否出现在本轮原文或论文身份中。缺失时返回证据不足，避免生成关于未覆盖模型/版本的肯定或否定结论；标识符存在仍必须通过引文与语义审核。这是限定的字面覆盖检查，不做语义别名推断，也不是通用实体识别或论文全文不存在证明。

Dream 只获得无参数的增量整合工具，不能通过该工具新增画像、擅自完成任务或执行命令；原生 Dream 文件编辑工具也不能直接修改研究 JSON。研究记录不会同步复制成 USER.md/MEMORY.md 的第二份真值，Dream 提示中持续保留这一约束。

## 第四阶段：定时发现与微信论文简报

先启用 ScholarMate、配置可用模型，并按 nanobot 原有微信渠道流程登录和启动 Gateway。在目标微信会话里依次发送：

1. “记住我关注 RAG 和 coding agent，暂不关注生物应用。”
2. “预览一份符合我研究偏好的论文简报。”
3. “每天北京时间 09:00，把个性化论文简报发到这个微信会话。”

第一条由 `research_memory` 保存用户原话；第二条使用 `scholar_briefing(action="preview")`，不发送消息、不占用去重记录；第三条使用 `subscribe`，参数为 `time="09:00"`、`timezone="Asia/Shanghai"`。默认时区来自 Agent 配置，确认订阅时应展示时区。也可要求“查询论文简报状态”“暂停论文简报”“恢复论文简报”，分别对应 `status`、`pause`、`resume`。只创建每日任务，不自动订阅；保存研究偏好或持久任务本身不构成推送授权。

订阅只允许来自持久化微信会话（含 `weixin.<实例名>`），目标用户、渠道、源会话和 session generation 均取自当前请求，工具没有任意收件人参数。CLI 可预览，但不能代替微信会话创建推送订阅。每个项目/渠道身份最多一个订阅，重复订阅更新原任务时间；订阅保存中断后再次订阅会复用已创建的 Cron job。重置源会话后，旧 generation 的消息可能被原生投递校验拒绝，应在目标会话重新订阅以刷新绑定。

每次 Cron 触发重新读取该订阅所属用户的有效偏好和活动任务，使用 nanobot 当前默认模型，而不是以 `cron` 身份读取记忆。模型生成最多两个 arXiv 查询，每条取最新 30 条元数据，再限制为最近 7 天、最多 20 篇候选；双主题分配候选预算，默认选择最多 3 篇生成中文简报。当前实现是有界候选推荐，不保证覆盖 arXiv 窗口内的全部论文。没有新相关论文时静默结束；不自动下载全文或加入论文库。收藏与全文问答仍使用已有工具。

| 环节 | 实现与边界 |
| --- | --- |
| 发现与个性化 | 复用已有 arXiv 客户端的 URL guard、节流、请求限额与 Atom 解析，按提交日期倒序查询。用户偏好参与查询规划、相关性筛选及推荐理由生成，每次触发重新读取更正与遗忘后的有效记忆。 |
| 摘要校验 | 简报只依据标题/摘要，展示“未经全文核验”；论文身份和引文需对应当前候选，摘要和相关性理由再经过独立模型审核。不支持的内容最多修复一次，失败不发送、不标记已推荐；语义正确性仍依赖模型判断。 |
| 去重与并发 | arXiv 基础 ID 消除版本重复，归一化标题消除同题重复；按订阅所属用户/项目保存 90 天推荐记录。SQLite 事务在简报审核通过后同时保存正文和论文占用记录，10 分钟构建租约及令牌校验阻止过期执行者覆盖新结果。 |
| 调度与恢复 | 复用 Cron 的 jobs.json、调度和运行记录，领域执行器直连简报服务；启动时若执行器未注册，任务明确失败，不转交普通 Agent 随意执行。每日运行身份固定，已生成正文可复用，发送前再次检查订阅是否暂停或变更。 |
| 微信投递 | 复用 MessageBus → ChannelManager → DeliveryOutbox → WeixinChannel。稳定幂等键用于覆盖“渠道已接收、简报状态尚未落盘”的重试窗口；保留 `queued`、`sent`、`failed`、`unknown` 区分，入队不代表送达。 |

简报订阅、运行状态和去重记录位于原生 Agent 工作区的 `memory/scholar/briefings.sqlite3`；调度仍由原生 Cron 保存，实际发送和回执仍由原生渠道 `delivery/outbox.sqlite3` 管理。简报链路不依赖 PostgreSQL/Qdrant 在线，也不新增第二套调度器或 Agent 循环。

微信未登录或上下文令牌失效等“确定未发送”的情况沿用渠道 outbox 重试：每 30 秒检查，最长 1 小时。发送结果不确定时标记 `unknown`，不会盲目重发；确定失败后释放对应论文的占用，允许未来日期重新推荐。生成失败可以通过原生 Cron 手动重跑，下一次定时触发也会重新发现；同一天已经完成或入队的简报不会重新生成。超过 24 小时仍未完成入队确认的旧正文会标记过期，避免在渠道回执清理后盲目补发。此机制不承诺跨所有崩溃情况的 exactly-once 投递。

暂停订阅停止后续生成及尚未入队的正文；已经进入 outbox 的消息仍由渠道继续处理。停用研究记忆会阻止后续简报执行。若通过通用 Cron 编辑器改变任务的目标会话，简报执行会拒绝不一致的绑定，应在原目标微信会话修复或重新订阅。

可在 `tools.scholar` 中调整：

```json
{
  "briefLookbackDays": 7,
  "briefMaxPapers": 3,
  "briefTimeoutSeconds": 180
}
```

默认成功生成需要查询规划、摘要生成、摘要审核三次模型调用；格式修复或内容修复会增加调用。预览使用当前请求模型，定时任务使用触发时的默认模型，均复用已有上下文预算检查。首次运行需使用真实账号验证微信登录、有效对话上下文和实际模型质量；本次开发未为真实账号创建订阅或发送微信。

## 数据与发布约定

- PaperAgent 的 arXiv ID 解析、下载限额、请求节流和双栏 PDF 阅读顺序被复用；下载请求额外经过 nanobot URL guard，重定向也重新校验。扫描 PDF 不做 OCR，返回明确错误。
- 父块不跨页或已识别章节，子块滑动分割。页码和起止偏移对应 NFKC 归一化后的页面阅读文本；PDF 公式中提取出的 NUL 用等长替代字符表示，以兼容 PostgreSQL JSONB。这些偏移不是 PDF 字节偏移或直接可用的高亮坐标。
- 论文使用 arXiv 基础 ID，元数据保留版本；本地文件以内容哈希识别。generation 包含工作区、论文身份、版本、文件哈希及分块/模型/索引配置，父子块 ID 可重复生成。
- PostgreSQL 保存论文状态、索引代次和父块；Qdrant 保存子块、位置、稠密向量及 FastEmbed BM25 稀疏向量（Qdrant 计算 IDF）。每篇论文的 PG advisory lock 防止并发导入。每批向量 upsert 支持重试，同步写入（wait=true）并验证子块总数后，在 PG 事务中发布 active_generation。
- 检索仅使用当前配置下已经发布的 generation。新版本处理失败时保留上一代可用证据。失败状态与“旧版本仍可检索”分别返回；不会把未发布向量当作可用结果。
- 旧代次和失败代次暂时保留，便于恢复及避免并发读取期间删除数据；自动垃圾回收不在本阶段范围。重试同一输入覆盖相同主键，不继续新增重复块。
- EchoMind 的双路召回、RRF 和父块保序去重被迁移为独立检索模块；父块回查后仍按召回顺序排列。返回父块正文、命中子块、论文元数据与位置，供问答引用校验使用。
- 混合检索服务异常时尝试稠密检索，若稠密检索也失败则返回错误；Embedding 或整个 Qdrant 不可用时不存在独立 BM25 兜底。可选 Reranker 失败时保留召回顺序，并返回降级阶段与原因类型。第一阶段不做自动 Query 翻译，中文问题可由 Agent 提供保真的英文 sparse_query。

## 验证

2026-12-06 的真实 DeepSeek、arXiv、BGE-M3 与数据库联调、故障修复及性能边界见 [真实模型联调记录](live-validation.md)。自动化测试与真实模型验证分别记录，不混为准确率指标。

后续阶段预算、流式重试、错误直接返回及短历史 checkpoint 的实现和真实复测见 [长尾延迟与超时优化](tail-latency.md)。独立审核始终保留，报告同时记录成功问答和仍存在的审核超时。

2026-12-07 的外层参数复用、证据判断与首稿合并，以及固定历史下每题重复三次的对照见 [固定问题重复联调](repeated-latency.md)。

```powershell
uv pip install --python .venv/Scripts/python.exe pytest pytest-asyncio ruff
.venv/Scripts/python.exe -m pytest tests/scholar/test_core.py -q
.venv/Scripts/python.exe -m pytest tests/scholar/test_qa.py -q
.venv/Scripts/python.exe -m pytest tests/scholar/test_memory.py tests/scholar/test_compaction.py -q
.venv/Scripts/python.exe -m pytest tests/scholar/test_briefing.py -q
$env:SCHOLAR_INTEGRATION = '1'
.venv/Scripts/python.exe -m pytest tests/scholar/test_integration.py -q
.venv/Scripts/python.exe -m scripts.check_import_boundaries
```

集成测试使用真实 PostgreSQL 与 Qdrant、独立的 `scholarmate_test_d8` collection 和临时工作区，覆盖重复收藏、部分写入失败后的重试、版本发布、工作区隔离、降级与并发锁。使用确定性测试向量验证存储/控制流，不代表 BGE-M3 的检索质量。测试只清理自己的 library 数据。

评测集和简历中的 Recall、意图准确率不属于本阶段验证结果，不能由这些通过的测试推导。真实语义检索应另外使用固定模型、语料与人工核验的问题集。

以下为迁移前的历史验证记录；当前后端及复测范围见 [Qdrant 迁移说明](qdrant-migration.md)。

本次本机验证（2026-12-04）：配置、工具加载及核心测试共 201 项通过、1 项跳过；真实 PostgreSQL/Milvus 集成测试 6 项通过；修改模块的 BasedPyright 严格检查、Ruff 和导入边界检查通过。使用缓存中的 BGE-M3（revision `5617a9f61b028005a4858fdac845db406aefb181`）从 arXiv 获取 `2005.11401v4`，生成 24 个父块、85 个子块并完成发布；英文检索返回带页码与子块位置的结果，模式为 `hybrid_rrf`，未触发降级。完整本机输出保存在被 Git 忽略的 `scholar-workspace/smoke-result.json`。这是一篇论文的链路验证，不是准确率评测。

第二阶段本机验证（2026-12-05）：`test_qa.py` 的 25 项问答契约测试通过；真实 PostgreSQL/Milvus 集成测试扩展为 10 项并全部通过，包含 nanobot 工具入口经当前请求模型适配器完成两轮问答、跨实例状态恢复、临时会话不持久化、并发版本检查和旧论文引用失效。另一次配置、工具加载、第一阶段核心及当时 20 项问答测试的组合回归为 221 项通过、1 项跳过；之后新增的 5 项问答测试随完整 25 项问答集通过。修改模块的 BasedPyright 严格检查、Ruff 与导入边界检查通过。

这些测试使用脚本化模型响应，集成测试向量仍为确定性测试向量，验证的是编排、隔离、故障处理与引用校验规则，不是模型对指代或论断的真实判断质量。本阶段没有调用真实付费 LLM，也没有重新测得简历中的意图准确率、Recall@5 或提升百分点。下一步需要固定真实模型版本和论文集，人工标注独立问题、追问、歧义、跨论文比较及证据不足用例后再进行效果评测。

第三阶段本机验证（2026-12-05）：新增 25 项记忆/压缩测试，覆盖偏好更正、同 key 去重、任务阻塞与完成、过期清理、遗忘后不复活、并发 revision 冲突、原子写失败、来源校验、用户/项目/临时会话隔离、Dream 受限工具与新旧 Git 工作区审计、压缩阈值、原生摘要失败回退和压缩引用回读。开发中的相关组合回归为 426 项通过、1 项跳过；Dream/Git/Consolidator 的补充回归为 168 项通过、1 项跳过，两组存在重叠，不相加统计。真实 PostgreSQL/Milvus 的 10 项集成测试通过后，将其中的连续问答用例扩展为五轮，单独复跑通过：第四轮前不压缩，第五轮调用一次原生 MemoryArchiver，持久化摘要和引用，仍执行当轮原文取证并使用用户偏好。最终修改模块通过 BasedPyright、Ruff、导入边界和 diff 检查。

上述压缩和问答模型响应仍由固定脚本提供；没有测得真实模型的摘要保真度、画像抽取准确率或 Token 节省比例。测试证明来源、状态和调用路径的工程约束，不替代语义质量评测。

第四阶段本机验证（2026-12-05）：简报新增 22 项测试，覆盖原生 Cron 触发与重启、重复订阅、双主题候选预算、偏好即时更新、论文版本/标题去重、不同用户隔离、无新论文静默、引文/语义审核失败、arXiv 故障恢复、租约失效、订阅写入中断恢复、暂停与恢复、路由变更拒绝、入队确认中断和回执区分。Cron、公共投递及四阶段 ScholarMate 的组合回归共 327 项通过；原生微信渠道及 hardening 回归 102 项通过；真实 PostgreSQL/Milvus 集成回归 10 项通过。BasedPyright（0 errors / 0 warnings）、Ruff、导入边界和 diff 检查通过。

额外调用真实 arXiv `recent("all:retrieval", 2)`，成功返回两篇论文的基础身份、UTC 提交时间及摘要，验证最新论文查询和时间字段解析。微信投递测试执行原生 `WeixinChannel` 发送逻辑，但在 HTTP 边界使用模拟响应；覆盖未登录时进入待重试、恢复后发送及收件人绑定，没有登录真实微信或给真实账号发消息。模型响应仍为脚本化响应，尚未进行真实 LLM 个性化推荐质量评测。

## 复用来源

| 来源 | 迁移内容 | 本次调整 |
| --- | --- | --- |
| `13_nanobot` | 工具接口、配置、工作区权限、URL guard | opt-in 工具与独立科研模块，保持核心循环不变 |
| `13_nanobot/agent/memory.py`、`runtime_context.py` | MemoryStore、Dream 工具权限与 Git 审计、MemoryArchiver 的摘要及回退、runtime context 的展示剥离 | 增加类型化 Dream 扩展接口，研究偏好/任务通过受限工具整合；研究摘要独立保留引用身份 |
| `13_nanobot/cron`、`channels/weixin`、`channels/outbox.py` | Cron 持久化和调度、微信登录/发送、可靠投递状态机 | 领域执行器注册、稳定投递幂等键及回执查询；偏好发现、去重和简报状态留在 scholar 模块 |
| `24_PaperAgent/corpus/pdf_text.py` | PDF 双栏阅读顺序 | 保留实现，分块层增加逐页偏移 |
| `24_PaperAgent/retrieval/literature.py` | arXiv 检索、版本解析、有限下载 | 受控网络请求、实体安全 XML、明确版本 |
| `24_PaperAgent/retrieval/chunking.py` | 章节识别、确定性切分思想 | 页内父子块、精确文本偏移、版本化 ID |
| `24_PaperAgent/pipeline/stages.py`、`prompt_context.py` | NLU 契约、有限格式修复、独立问题与追问上下文隔离、逐论断审核 | Pydantic 边界校验、异步 nanobot 当前模型调用、上下文预算 |
| `24_PaperAgent/pipeline/evidence_loop.py` | 引用追问先读原文、围绕证据缺口有限补检、只选择当轮已读取 ID | 领域工具内部循环、PostgreSQL 当前版本父块回读与相邻段落展开 |
| `24_PaperAgent/pipeline/citations.py`、`stages.validate_citations` | 论文/块配对校验、按出现顺序生成参考文献 | 结构化论断与精确引文、元数据从已取证父块读取 |
| `15_EchoMind/backend/knowledeg_base_manager.py` | Milvus BM25/HNSW/RRF、父块保序 | 去除 LangChain/LangGraph 耦合，加入代次过滤和幂等 upsert |
| `15_EchoMind/backend/postgresql_client.py` | 父块正文回查、保留候选顺序 | 独立 schema、事务发布、失败保留旧索引 |

源项目作者与现有许可声明保持不变；本阶段不导入源目录的密钥、私人对话或用户画像。
