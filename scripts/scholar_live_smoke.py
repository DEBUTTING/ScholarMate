"""Opt-in live Agent smoke run; uses configured paid model, never starts a channel.

Run with python -m scripts.scholar_live_smoke --config <nanobot config>.
All sessions, memory, Cron and reports live under the selected isolated run root.
Provider credentials are read in memory and never copied to the reports.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from nanobot.agent.hook import AgentHook
from nanobot.agent.loop import AgentLoop
from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.scholar_briefing import ScholarBriefingTool
from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.agent.tools.scholar_memory import ResearchMemoryTool
from nanobot.bus.queue import MessageBus
from nanobot.channels.outbox import DeliveryOutbox
from nanobot.config.home import set_home_path
from nanobot.config.loader import load_config
from nanobot.config.schema import ToolsConfig
from nanobot.cron.service import CronService
from nanobot.providers.factory import build_provider_snapshot
from scholarmate import reranking
from nanobot.session.manager import SessionManager


class Recorder(AgentHook):
    def __init__(self, path: Path):
        super().__init__()
        self.path, self.step = path, "startup"
        self.failed_steps: set[str] = set()

    def record(self, kind: str, **data):
        event = {"time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "step": self.step, "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        visible = {k: v for k, v in event.items() if k not in {"result", "content", "arguments", "usage"}}
        if isinstance(event.get("usage"), dict):
            visible["output_tokens"] = event["usage"].get("output_tokens")
            visible["ttft_ms"] = event["usage"].get("ttft_ms")
            visible["generation_ms"] = event["usage"].get("generation_ms")
        print(json.dumps(visible, ensure_ascii=False), flush=True)

    async def before_execute_tool(self, context, tool_call, tool, params):
        self.record("tool_start", tool=tool_call.name, arguments=params)

    async def after_execute_tool(self, context, tool_call, tool, params, result):
        try:
            value = json.loads(str(result))
        except ValueError:
            value = str(result)
        self.record("tool_result", tool=tool_call.name, arguments=params, result=value,
                    is_error=bool(getattr(result, "is_error", False)))

    async def on_execute_tool_error(self, context, tool_call, tool, params, error):
        self.failed_steps.add(self.step)
        try:
            value = json.loads(str(error))
        except ValueError:
            value = str(error)
        self.record("tool_error", tool=tool_call.name, arguments=params, result=value)


async def main(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / "workspace"
    workspace.mkdir(exist_ok=True)
    # Preserve the user's config as a read-only credential source, isolate all runtime state.
    config = load_config(args.config.resolve())
    set_home_path(root / "instance")
    snapshot = build_provider_snapshot(config, preset_name=args.model_preset)
    scholar = ScholarConfig.model_validate_json(args.scholar_config.read_text(encoding="utf-8"))
    if args.stage_timeout is not None:
        scholar = ScholarConfig.model_validate({**scholar.model_dump(), "qa_stage_timeout_seconds": args.stage_timeout})
    scholar.enable = True
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    recorder = Recorder(root / f"events-{stamp}.jsonl")
    snapshot.provider.set_llm_call_observer(lambda call: recorder.record("model_call", **asdict(call)))
    original_rerank = reranking.remote_scores

    def recorded_rerank(settings, query, documents):
        started = time.monotonic()
        try:
            scores = original_rerank(settings, query, documents)
        except Exception as error:
            recorder.record("rerank_call", seconds=round(time.monotonic()-started, 3),
                            documents=len(documents), error=type(error).__name__)
            raise
        recorder.record("rerank_call", seconds=round(time.monotonic()-started, 3),
                        documents=len(documents), scores=len(scores))
        return scores

    reranking.remote_scores = recorded_rerank
    if args.capture_structured:
        from nanobot.agent.tools import scholar_briefing
        from scholarmate import qa_provider

        class CapturedCompletion(qa_provider.RuntimeCompletion):
            async def complete(self, stage, instruction, payload):
                recorder.record("structured_input", stage=stage, instruction_chars=len(instruction),
                                payload_chars=len(payload))
                raw = await super().complete(stage, instruction, payload)
                recorder.record("structured_output", stage=stage, result=raw)
                return raw

        qa_provider.RuntimeCompletion = CapturedCompletion
        scholar_briefing.RuntimeCompletion = CapturedCompletion
    logger.remove()
    logger.add(root / f"runtime-{stamp}.log", level="INFO")
    recorder.record("environment", model=snapshot.model, model_preset=snapshot.model_preset,
                    outer_reasoning_effort=snapshot.generation.reasoning_effort,
                    embedding_model=scholar.embedding_model, embedding_revision=scholar.embedding_revision,
                    qa_timeout=scholar.qa_timeout_seconds, brief_timeout=scholar.brief_timeout_seconds,
                    qa_stage_timeout=scholar.qa_stage_timeout_seconds,
                    routing_reasoning_effort=scholar.routing_reasoning_effort,
                    generation_reasoning_effort=scholar.generation_reasoning_effort,
                    audit_reasoning_effort=scholar.audit_reasoning_effort,
                    compact_timeout=scholar.research_compact_timeout_seconds,
                    reranker_model=scholar.reranker_model, reranker_preset=scholar.reranker_preset)
    bus = MessageBus()
    cron = CronService(root / "instance/cron/jobs.json")
    agent = AgentLoop(bus, snapshot.provider, workspace, model=snapshot.model,
        context_window_tokens=snapshot.context_window_tokens, max_iterations=8,
        cron_service=cron, restrict_to_workspace=True, timezone="Asia/Shanghai",
        tools_config=ToolsConfig(scholar=scholar),
        session_manager=SessionManager(workspace, sessions_root=root / "instance/sessions"))
    allowed = {"read_file", "search_papers", "collect_paper", "get_import_status", "search_library",
               "retrieve_passage", "ask_library", "research_memory", "scholar_briefing"}
    for name in agent.tools.tool_names:
        if name not in allowed:
            agent.tools.unregister(name)

    async def turn(step, content, session="main", **kwargs):
        recorder.step = step
        recorder.record("turn_start", content=content)
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(agent.process_direct(content,
                session_key=f"cli:scholar-live-{session}", hooks=[recorder], **kwargs), timeout=600)
            recorder.record("turn_end", seconds=round(time.monotonic()-started, 2),
                            content=response.content if response else None,
                            metadata=response.metadata if response else {}, domain_error=step in recorder.failed_steps)
            return step not in recorder.failed_steps
        except Exception as error:
            recorder.record("turn_error", error=type(error).__name__, seconds=round(time.monotonic()-started, 2))
            return False

    async def scheduled():
        # A synthetic WeChat identity exercises binding and native Cron without any channel connection.
        recorder.step = "scheduled_briefing"
        memory_tool = agent.tools.get("research_memory")
        brief_tool = agent.tools.get("scholar_briefing")
        assert isinstance(memory_tool, ResearchMemoryTool) and isinstance(brief_tool, ScholarBriefingTool)
        outbox = DeliveryOutbox(root / "instance/delivery/outbox.sqlite3")
        bus.outbound_recorder, bus.delivery_status = outbox.record, outbox.status
        source = "我关注 coding agent 的工具调用与长期记忆，不关注生物医学应用。每天北京时间09:00推送论文简报。"
        recipient = f"scholarmate-test-{stamp}"
        request = RequestContext("weixin", recipient, sender_id=recipient,
            session_key=f"weixin:{recipient}", session_generation="test-only",
            workspace=workspace, runtime=agent.llm_runtime(), original_user_text=source)
        job_id = None
        await cron.start()
        try:
            with request_context(request):
                state = json.loads(str(await memory_tool.execute(action="read")))
                updated = await memory_tool.execute(action="preference", key="research_focus", value=source.split("。")[0],
                    source_quote=source, expected_revision=state["revision"])
                assert not updated.is_error, str(updated)
                subscribed = await brief_tool.execute(action="subscribe", time="09:00", timezone="Asia/Shanghai")
                assert not subscribed.is_error, str(subscribed)
                sub = json.loads(str(subscribed))
                job_id = sub["job_id"]
            await cron.run_job(sub["job_id"])
            with request_context(request):
                status = json.loads(str(await brief_tool.execute(action="status")))
            recorder.record("scheduled_status", result=status)
            if not status["runs"] or status["runs"][0]["status"] != "queued":
                recorder.record("scheduled_incomplete", reason="No audited briefing reached the outbox")
                return
            before = len(outbox.ready())
            await cron.run_job(sub["job_id"])
            recorder.record("scheduled_repeat", pending_before=before, pending_after=len(outbox.ready()),
                            last_status=cron.get_job(sub["job_id"]).state.last_status)
            for message in outbox.ready():
                recorder.record("captured_delivery", channel=message.channel, chat_id=message.chat_id,
                                content=message.content, delivery_id=message.delivery_id)
                # No send is attempted. Mark the test-only capture as a definite cancellation.
                outbox.finish(message, "failed", "live_smoke_capture_only")
        finally:
            if job_id:
                cron.enable_job(job_id, False)
            cron.stop()

    scenarios = {
        "setup": [
            ("preference_initial", "请记住：我关注检索增强生成（RAG）和 coding agent，暂不关注生物医学应用；阅读时先给出简短结论，再列原文证据。"),
            ("collect", "请收藏 arXiv 2005.11401 这篇 RAG 论文，下载原文并加入论文知识库，完成后告诉我入库状态。"),
        ],
        "qa": [
            ("qa_1", "根据已收藏的 Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks 论文，RAG-Sequence 和 RAG-Token 的主要区别是什么？请给出原文引用。"),
            ("qa_2", "它们在生成同一个答案时，是整段使用同一个文档，还是每个 token 可以使用不同文档？"),
            ("qa_3", "上一轮回答的 [1] 在原文哪里？请回读原文，说明它支持的是哪项结论。"),
            ("qa_4", "这篇论文的检索器和生成器是怎么训练的？文档编码器会随训练更新吗？"),
            ("qa_5", "继续刚才的问题，为什么固定文档编码器？请重新查原文，不要用之前的回答当证据。"),
            ("qa_missing", "这篇 2020 年论文有没有报告在 GPT-5 上的实验？请严格根据该论文原文回答。"),
        ],
        "memory": [
            ("preference_correct", "更正研究偏好：我现在主要关注 coding agent 的工具调用与长期记忆，不再跟进通用 RAG 综述，仍不关注生物医学应用。请更新原有研究方向，不要保留冲突的旧偏好。"),
            ("task_create", "请记住一个待办任务：比较 coding agent 的记忆压缩方案，当前缺少评测指标，状态为阻塞。只记录，不执行。"),
            ("memory_new_session", "我目前关注什么研究方向，有什么未完成任务？请从持久记忆读取。"),
            ("task_complete", "我已经完成比较 coding agent 的记忆压缩方案这个任务，请将它标记为完成。"),
        ],
        "briefing": [("brief_preview", "根据我目前的研究偏好，预览一份近期论文简报，给出每篇论文的推荐理由和链接。只预览，不订阅、不发送。")],
    }
    scenarios["citation"] = [scenarios["qa"][0], scenarios["qa"][2]]
    scenarios["evidence"] = [("qa_supplement", "继续这篇 RAG 论文：作者使用哪个时间版本的 Wikipedia，如何划分检索文本块，检索语料规模大约多少？请查原文并给出引用。")]
    scenarios["supplement"] = [scenarios["qa"][0], *scenarios["evidence"]]
    scenarios["missing"] = [scenarios["qa"][-1]]
    scenarios["citation"] = [scenarios["qa"][2]]
    try:
        if args.warm_retrieval:
            from nanobot.agent.tools.scholar import get_service

            recorder.step = "warmup"
            started = time.monotonic()
            service = await asyncio.to_thread(get_service, workspace, scholar)
            result = await asyncio.to_thread(service.search, "retrieval", sparse_query="retrieval", top_k=1)
            recorder.record("warmup", seconds=round(time.monotonic()-started, 2),
                            degradations=result["degradations"])
        if args.replay_source:
            # Offline seeding of fresh, test-owned sessions. Each case has the same
            # successful historical context regardless of preceding run failures.
            from nanobot.agent.tools.scholar import get_service
            from scholarmate.qa import remember
            from scholarmate.qa_models import Answer, ResearchState
            from scholarmate.qa_store import ResearchStore, session_identity

            events = [json.loads(line) for line in args.replay_source.read_text(encoding="utf-8").splitlines()]
            seeds = {event["step"]: Answer.model_validate(event["result"]) for event in events
                     if event["kind"] == "tool_result" and event.get("tool") == "ask_library"
                     and event["step"] in {"qa_1", "qa_2"}}
            assert all(seeds[key].status == "answer" for key in ("qa_1", "qa_2"))
            service = await asyncio.to_thread(get_service, workspace, scholar)
            store = ResearchStore(service.repository)
            recorder.record("replay_manifest", label=args.label, repeats=args.repeats,
                            source=str(args.replay_source), questions=scenarios["qa"][:3])
            prepared = []
            for repeat in range(args.repeats):
                for index, (case, question) in enumerate(scenarios["qa"][:3]):
                    name = f"replay-{stamp}-{args.label}-{repeat+1}-{case}"
                    session = agent.sessions.get_or_create(f"cli:scholar-live-{name}")
                    state = ResearchState()
                    for prior_case, prior_question in scenarios["qa"][:index]:
                        answer = seeds[prior_case]
                        state = remember(state, prior_question, answer)
                        session.add_message("user", prior_question)
                        session.add_message("assistant", answer.answer)
                    agent.sessions.save(session)
                    identity = session_identity(session.key, session.generation)
                    assert await asyncio.to_thread(store.save, identity, 0, state)
                    prepared.append((f"{args.label}_r{repeat+1}_{case}", question, name))
            # Seed every offline snapshot before the first runtime turn starts
            # SessionState ownership; never mutate live sessions synchronously.
            for step, question, name in prepared:
                await turn(step, question, session=name)
            return
        for scenario in args.scenarios.split(","):
            if scenario == "scheduled":
                await scheduled()
                continue
            if scenario == "dream":
                built = agent.context.memory.build_dream_prompt()
                if built:
                    prompt, cursor = built
                    await turn("dream", prompt, session="dream", ephemeral=True,
                               tools=agent.context.memory.build_dream_tools())
                    recorder.record("dream_state", pending=agent.context.memory.build_dream_prompt() is not None,
                                    input_cursor=cursor)
                continue
            selected = scenarios[scenario][:args.qa_count] if scenario == "qa" else scenarios[scenario]
            for step, content in selected:
                success = await turn(step, content, session="fresh" if step in {"memory_new_session", "task_complete", "brief_preview"} else args.session)
                if not success and args.stop_on_error:
                    recorder.record("scenario_stop", reason="failed_turn_has_no_valid_followup_context")
                    return
    finally:
        reranking.remote_scores = original_rerank
        recorder.record("safety", live_channels_started=False, enabled_native_jobs=len(cron.list_jobs()))
        await agent.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / ".nanobot/config.json")
    parser.add_argument("--model-preset", help="Use a native nanobot preset without changing the default")
    parser.add_argument("--scholar-config", type=Path, default=Path("scholar.local.json"))
    parser.add_argument("--output", type=Path, default=Path("scholar-workspace/live-e2e"))
    parser.add_argument("--scenarios", default="setup,qa,memory,dream,briefing")
    parser.add_argument("--session", default="main")
    parser.add_argument("--qa-count", type=int, default=6)
    parser.add_argument("--capture-structured", action="store_true", help="Save raw model JSON for local debugging only")
    parser.add_argument("--warm-retrieval", action="store_true", help="Record retrieval warm-up separately before timed turns")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop instead of following up on a failed answer")
    parser.add_argument("--stage-timeout", type=float, help="Override this run's model-stage budget (5-120 seconds)")
    parser.add_argument("--replay-source", type=Path, help="Replay three fixed questions with successful qa_1/qa_2 log history")
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--label", default="benchmark", help="Label repeated replay results")
    asyncio.run(main(parser.parse_args()))
