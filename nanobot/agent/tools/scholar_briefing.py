"""Daily ScholarMate subscriptions using native Cron and channel delivery outbox."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from nanobot.agent.tools.base import Tool, ToolResult, tool_parameters
from nanobot.agent.tools.context import ToolContext, current_request_context
from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.bus.delivery import DeliveryRequest
from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.cron.service import CronJobSkippedError, CronService
from nanobot.cron.session_turns import is_cron_turn
from nanobot.cron.types import CronJob, CronRunResult, CronSchedule
from scholarmate.brief_models import EXECUTOR, BriefRun, Subscription, render_brief
from scholarmate.brief_store import BriefStore
from scholarmate.briefing import BriefEngine
from scholarmate.literature import ArxivClient
from scholarmate.memory import ResearchMemory, memory_scope
from scholarmate.qa_provider import RuntimeCompletion
from nanobot.utils.llm_runtime import LLMRuntime


class BriefingService:
    def __init__(self, root: Path, config: ScholarConfig, cron: CronService, bus: MessageBus,
                 runtime_loader: Callable[[], LLMRuntime]):
        self.root, self.config, self.cron, self.bus = root, config, cron, bus
        self.runtime_loader = runtime_loader
        self.store, self.memory = BriefStore(root), ResearchMemory(root)
        self.discovery = ArxivClient()

    def engine(self, runtime: LLMRuntime) -> BriefEngine:
        return BriefEngine(self.discovery, RuntimeCompletion(runtime,
                           routing_reasoning_effort=self.config.routing_reasoning_effort), days=self.config.brief_lookback_days,
                           max_papers=self.config.brief_max_papers)

    def refresh(self, sub: Subscription) -> list[BriefRun]:
        if self.bus.delivery_status:
            for run in self.store.runs(sub.id):
                if run.status == "queued" and run.delivery_id:
                    status = self.bus.delivery_status(run.delivery_id)
                    if status in {"sent", "failed", "unknown"}:
                        self.store.outcome(run, status)
                    elif status is None and time.time()-run.created > 7*86400:
                        self.store.outcome(run, "unknown")
        return self.store.runs(sub.id)

    async def dispatch(self, sub: Subscription, run: BriefRun) -> None:
        current = self.store.subscription(sub.id)
        job = self.cron.get_job(sub.job_id)
        if current != sub or not sub.enabled or not job or not job.enabled:
            raise CronJobSkippedError("Briefing subscription changed or paused before delivery")
        if not self.bus.outbound_recorder or not self.bus.delivery_status:
            raise RuntimeError("Durable channel delivery is not configured")
        if time.time() - run.created > 86400:
            # A lost queue acknowledgement may hide a successful send. Never replay old content blindly.
            self.store.outcome(run, "expired")
            return
        msg = OutboundMessage(channel=sub.channel, chat_id=sub.chat_id, content=run.content,
            delivery=DeliveryRequest(run.id, sub.session_key, sub.session_generation, idempotency_key=run.id))
        await self.bus.publish_outbound(msg)
        if not msg.delivery_id:
            raise RuntimeError("Channel did not persist the briefing delivery")
        self.store.queued(run, msg.delivery_id)

    async def execute_job(self, job: CronJob) -> CronRunResult:
        if not self.config.enable or not self.config.memory_enable:
            raise CronJobSkippedError("ScholarMate or research memory is disabled")
        identity = job.payload.origin_metadata.get("scholar_subscription")
        if not isinstance(identity, str):
            raise ValueError("Missing briefing subscription identity")
        sub = self.store.subscription(identity)
        if not sub or not sub.enabled or sub.job_id != job.id:
            raise CronJobSkippedError("Briefing subscription is unavailable or paused")
        # Cron's generic binding editor must not silently redirect this domain subscription.
        if (job.payload.origin_channel, job.payload.origin_chat_id, job.payload.session_key) != (sub.channel, sub.chat_id, sub.session_key):
            raise CronJobSkippedError("Briefing route changed; recreate from the intended WeChat chat")
        for old in self.refresh(sub):
            if old.status == "prepared":
                await self.dispatch(sub, old)
                return CronRunResult(old.id, "briefing delivery reconciled")
        # A schedule edited with native Cron remains authoritative for its timezone.
        day = datetime.now(ZoneInfo(job.schedule.tz or sub.timezone)).date().isoformat()
        run = self.store.claim(sub, day)
        if run is None:
            raise CronJobSkippedError("Today's briefing is already reserved or completed")
        try:
            async with asyncio.timeout(self.config.brief_timeout_seconds):
                preferences = await asyncio.to_thread(self.memory.context, sub.scope, max_chars=self.config.memory_context_chars)
                engine = self.engine(self.runtime_loader())
                papers = await engine.discover(preferences)
                papers = self.store.unseen(sub.scope, papers)
                items = await engine.summarize(preferences, papers)
                prepared = self.store.prepare(sub, run, items)
                if prepared.status == "prepared":
                    await self.dispatch(sub, prepared)
                return CronRunResult(run.id, "briefing queued" if prepared.status == "prepared" else "no new relevant papers")
        except (Exception, asyncio.CancelledError) as error:
            self.store.build_failed(run, type(error).__name__)
            if isinstance(error, asyncio.CancelledError):
                raise
            raise RuntimeError(f"Scholar briefing failed ({type(error).__name__})") from None


@tool_parameters({"type": "object", "properties": {
    "action": {"type": "string", "enum": ["preview", "subscribe", "status", "pause", "resume"]},
    "time": {"type": "string", "pattern": r"^(?:[01]\d|2[0-3]):[0-5]\d$"},
    "timezone": {"type": "string", "minLength": 1, "maxLength": 64}},
    "required": ["action"], "additionalProperties": False})
class ScholarBriefingTool(Tool):
    config_key = "scholar"

    def __init__(self, service: BriefingService, default_timezone: str):
        self.service, self.default_timezone = service, default_timezone

    @classmethod
    def config_cls(cls):
        return ScholarConfig

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return bool(ctx.config.scholar.enable and ctx.config.scholar.memory_enable
                    and ctx.cron_service and ctx.bus and ctx.runtime_loader)

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        if not ctx.cron_service or not ctx.bus or not ctx.runtime_loader:
            raise ValueError("Briefings require Cron, MessageBus and a runtime loader")
        root = ctx.memory_store.workspace if ctx.memory_store else Path(ctx.workspace)
        service = BriefingService(root, ctx.config.scholar, ctx.cron_service, ctx.bus, ctx.runtime_loader)
        ctx.cron_service.register_executor(EXECUTOR, service.execute_job)
        return cls(service, ctx.timezone)

    @property
    def name(self) -> str:
        return "scholar_briefing"

    @property
    def description(self) -> str:
        return ("Preview or manage a DAILY personalized arXiv abstract briefing using saved research memory. "
                "subscribe requires an explicit user request for recurring WeChat delivery and a HH:MM time; "
                f"timezone defaults to {self.default_timezone}; show it in the confirmation. Call from the intended WeChat chat: destination "
                "and owner come only from that request, never tool arguments. preview never sends or marks papers "
                "seen. status reports queued/sent/failed/unknown separately; queued is not delivered. pause stops "
                "future generation (already queued delivery belongs to the channel outbox). resume requires user intent. "
                "Do not subscribe from a scheduled job. At most one subscription per project/channel owner.")

    async def execute(self, **kwargs: Any) -> ToolResult:
        errors = self.validate_params(kwargs)
        if errors:
            return ToolResult.error("; ".join(errors))
        request = current_request_context()
        if not request or not request.persist_session or is_cron_turn(request.metadata):
            return ToolResult.error("Briefings require a persistent user request, not a scheduled or transient turn.")
        if not self.service.config.memory_enable:
            return ToolResult.error("Enable research memory before using personalized briefings.")
        workspace = request.workspace or self.service.root
        identity = memory_scope(workspace, request)
        action = kwargs["action"]
        try:
            if action == "preview":
                if not request.runtime:
                    return ToolResult.error("Preview requires the current request's model.")
                async with asyncio.timeout(self.service.config.brief_timeout_seconds):
                    preferences = await asyncio.to_thread(self.service.memory.context, identity,
                                                         max_chars=self.service.config.memory_context_chars)
                    engine = self.service.engine(request.runtime)
                    papers = self.service.store.unseen(identity, await engine.discover(preferences))
                    items = await engine.summarize(preferences, papers)
                    return ToolResult(render_brief(datetime.now().date().isoformat(), items) if items else "暂无新的相关论文；请检查研究方向偏好。")
            sub = self.service.store.subscription(identity)
            if action == "status":
                return ToolResult(json.dumps({"subscription": sub.model_dump() if sub else None,
                    "runs": [r.model_dump(exclude={"token", "content"}) for r in self.service.refresh(sub)] if sub else []}, ensure_ascii=False))
            if action == "subscribe":
                if request.channel.split(".", 1)[0] != "weixin" or not request.chat_id or not request.session_key or not request.session_generation:
                    return ToolResult.error("Create the subscription from the intended logged-in WeChat conversation.")
                if not request.original_user_text:
                    return ToolResult.error("Subscription requires a current user request.")
                at, tz = kwargs.get("time"), kwargs.get("timezone", self.default_timezone)
                if not isinstance(at, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", at):
                    return ToolResult.error("Supply the user's requested daily time as HH:MM.")
                ZoneInfo(tz)
                if not self.service.memory.context(identity)["items"]:
                    return ToolResult.error("Save the user's research interests with research_memory first.")
                if sub and (sub.channel, sub.chat_id) != (request.channel, request.chat_id):
                    return ToolResult.error("Manage this subscription from its original WeChat chat.")
                existing_jobs = [j for j in self.service.cron.list_jobs(include_disabled=True)
                    if j.payload.executor == EXECUTOR and j.payload.origin_metadata.get("scholar_subscription") == identity]
                hour, minute = at.split(":")
                schedule = CronSchedule(kind="cron", expr=f"{int(minute)} {int(hour)} * * *", tz=tz)
                if existing_jobs:
                    if len(existing_jobs) != 1:
                        return ToolResult.error("Multiple native jobs match this subscription; inspect Cron before resubscribing.")
                    job = existing_jobs[0]
                    if (job.payload.origin_channel, job.payload.origin_chat_id, job.payload.session_key) != (request.channel, request.chat_id, request.session_key):
                        return ToolResult.error("Native Cron binding changed; repair it before subscribing again.")
                    self.service.cron.update_job(job.id, schedule=schedule)
                    self.service.cron.enable_job(job.id, True)
                    sub = Subscription(id=identity, job_id=job.id, scope=identity, workspace=str(workspace.resolve()),
                        channel=request.channel, chat_id=request.chat_id, session_key=request.session_key,
                        session_generation=request.session_generation, time=at, timezone=tz)
                    self.service.store.save_subscription(sub)
                    return ToolResult(sub.model_dump_json())
                sub = Subscription(id=identity, scope=identity, workspace=str(workspace.resolve()), channel=request.channel,
                    chat_id=request.chat_id, session_key=request.session_key, session_generation=request.session_generation,
                    time=at, timezone=tz)
                # Save intent before adding the job. A failed add leaves a recoverable no-job subscription.
                self.service.store.save_subscription(sub)
                job = self.service.cron.add_job("ScholarMate 每日论文简报", schedule,
                    message="Generate the user's personalized arXiv abstract briefing.", session_key=sub.session_key,
                    origin_channel=sub.channel, origin_chat_id=sub.chat_id, origin_metadata={"scholar_subscription": sub.id}, executor=EXECUTOR)
                sub.job_id = job.id
                self.service.store.save_subscription(sub)
            else:
                if not sub or not sub.job_id:
                    return ToolResult.error("No active briefing subscription for this user/project.")
                sub.enabled = action == "resume"
                self.service.store.save_subscription(sub)
                if not self.service.cron.enable_job(sub.job_id, sub.enabled):
                    return ToolResult.error("The native Cron job is missing; recreate the subscription.")
            return ToolResult(json.dumps(sub.model_dump(), ensure_ascii=False))
        except Exception as error:
            return ToolResult.error(f"Briefing operation failed ({type(error).__name__}); inspect native Cron and delivery status.")
