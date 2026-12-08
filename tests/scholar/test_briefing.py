"""Real Cron/SQLite/outbox; deterministic arXiv and model boundaries, no real sends."""
import asyncio
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nanobot.agent.tools.context import RequestContext, ToolContext, request_context
from nanobot.agent.tools.scholar_briefing import ScholarBriefingTool
from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.bus.queue import MessageBus
from nanobot.channels.manager import ChannelManager
from nanobot.channels.outbox import DeliveryOutbox
from nanobot.config.schema import Config, ToolsConfig
from nanobot.cron.service import CronService
from scholarmate.brief_models import EXECUTOR, BriefItem
from scholarmate.brief_store import BriefStore
from scholarmate.memory import MemoryChange, memory_scope
from scholarmate.models import Paper


def paper(identity="arxiv:2401.12345", title="Retrieval for Agents", version="v1", days=0):
    return Paper(identity, title, "https://arxiv.org/abs/" + identity.removeprefix("arxiv:") + version, version,
                 "We use retrieval to improve factual accuracy in agents.", [],
                 (datetime.now(timezone.utc)-timedelta(days=days)).isoformat())


class Discovery:
    def __init__(self):
        self.papers, self.calls = [paper()], []

    def recent(self, query, limit=30):
        self.calls.append(query)
        return self.papers


class Model:
    def __init__(self):
        self.calls = []
        self.bad_quote = False
        self.unsupported = False
        self.no_topic = False

    async def chat_with_retry(self, **kwargs):
        instruction = kwargs["messages"][0]["content"]
        data = json.loads(kwargs["messages"][1]["content"])
        self.calls.append((instruction, data))
        if instruction.startswith("Derive"):
            value = {"queries": [] if self.no_topic else ['all:"retrieval augmented generation"']}
        elif instruction.startswith("Select"):
            p = data["papers"][0]
            value = {"items": [{"paper_id": p["paper_id"], "summary": "用检索改善 Agent 的事实准确性。",
                "reason": "与你关注的 RAG 研究相关。", "quote": "Invented quotation text" if self.bad_quote else p["abstract"]}]}
        else:
            assert instruction.startswith("Independently")
            value = {"claims": [{"index": 0, "supported": not self.unsupported, "reason": "abstract support check"}]}
        return SimpleNamespace(content=json.dumps(value), finish_reason="stop", tool_calls=[])


@pytest.fixture
async def app(tmp_path):
    bus = MessageBus()
    outbox = DeliveryOutbox(tmp_path / "delivery/outbox.sqlite3")
    bus.outbound_recorder, bus.delivery_status = outbox.record, outbox.status
    cron = CronService(tmp_path / "cron/jobs.json")
    await cron.start()
    model = Model()
    runtime = SimpleNamespace(provider=model, model="test", generation=SimpleNamespace(max_tokens=2048, reasoning_effort=None),
                              context_window_tokens=32000)
    tool = ScholarBriefingTool.create(ToolContext(ToolsConfig(scholar=ScholarConfig(enable=True)), str(tmp_path),
        bus=bus, cron_service=cron, runtime_loader=lambda: runtime, timezone="Asia/Shanghai"))
    service = tool.service
    service.discovery = Discovery()
    request = RequestContext("weixin", "wx-user", sender_id="wx-user", session_key="weixin:wx-user",
        session_generation="g1", original_user_text="每天九点给我推送论文简报", workspace=tmp_path, runtime=runtime)
    scope = memory_scope(tmp_path, request)
    service.memory.change(scope, MemoryChange(action="preference", key="topics", value="关注 RAG", source_quote="关注 RAG"),
        expected_revision=0, user_text="关注 RAG", session_key=request.session_key)
    yield SimpleNamespace(bus=bus, cron=cron, tool=tool, service=service, request=request, scope=scope,
                          model=model, outbox=outbox, root=tmp_path)
    cron.stop()
    await asyncio.sleep(0)


async def subscribe(app):
    with request_context(app.request):
        result = await app.tool.execute(action="subscribe", time="09:00")
    assert not result.is_error, str(result)
    return app.service.store.subscription(app.scope)


def item(p=None):
    p = p or paper()
    return BriefItem(paper_id=p.paper_id, title=p.title, source=p.source, published=p.published,
                     summary="检索改善事实准确性", reason="相关 RAG", quote=p.abstract)


async def test_cron_generation_dedup_and_receipt_are_distinct(app):
    sub = await subscribe(app)
    job = app.cron.get_job(sub.job_id)
    assert job.payload.executor == EXECUTOR and job.schedule.tz == "Asia/Shanghai"
    assert await app.cron.run_job(sub.job_id)
    msg = await app.bus.consume_outbound()
    assert msg.channel == "weixin" and msg.chat_id == "wx-user" and "未经全文核验" in msg.content
    assert app.outbox.status(msg.delivery_id) == "pending"
    assert app.service.refresh(sub)[0].status == "queued"
    assert await app.cron.run_job(sub.job_id)
    assert app.bus.outbound_size == 0 and len(app.model.calls) == 3
    assert app.outbox.claim(msg)
    app.outbox.finish(msg, "sent")
    assert app.service.refresh(sub)[0].status == "sent"


async def test_repeat_subscribe_updates_one_native_job_and_preview_never_reserves(app):
    first = await subscribe(app)
    with request_context(app.request):
        again = await app.tool.execute(action="subscribe", time="10:30", timezone="Asia/Shanghai")
        preview = await app.tool.execute(action="preview")
    assert not again.is_error and "ScholarMate" in preview
    assert len(app.cron.list_jobs()) == 1
    assert app.cron.get_job(first.job_id).schedule.expr == "30 10 * * *"
    assert app.bus.outbound_size == 0 and app.service.store.unseen(app.scope, [paper()])


async def test_versions_duplicate_titles_and_owner_isolation(app):
    sub = await subscribe(app)
    await app.cron.run_job(sub.job_id)
    assert app.service.store.unseen(app.scope, [paper(version="v2"), paper("arxiv:2401.99999")]) == []
    assert app.service.store.unseen("another-owner", [paper()])
    foreign = RequestContext("weixin", "wx-other", sender_id="wx-other", session_key="other", workspace=app.root)
    with request_context(foreign):
        result = await app.tool.execute(action="status")
        assert json.loads(result)["subscription"] is None
        assert (await app.tool.execute(action="pause")).is_error


@pytest.mark.parametrize("bad_quote,unsupported", [(True, False), (False, True)])
async def test_failed_audit_never_queues_or_marks_papers_seen(app, bad_quote, unsupported):
    app.model.bad_quote, app.model.unsupported = bad_quote, unsupported
    sub = await subscribe(app)
    await app.cron.run_job(sub.job_id)
    assert app.cron.get_job(sub.job_id).state.last_status == "error"
    assert app.service.store.runs(sub.id)[0].status == "error" and app.bus.outbound_size == 0
    assert app.service.store.unseen(app.scope, [paper()])


@pytest.mark.parametrize("reason", ["empty_feed", "old_paper", "no_topic"])
async def test_no_relevant_new_papers_is_silent(app, reason):
    if reason == "empty_feed":
        app.service.discovery.papers = []
    elif reason == "old_paper":
        app.service.discovery.papers = [paper(days=30)]
    else:
        app.model.no_topic = True
    sub = await subscribe(app)
    await app.cron.run_job(sub.job_id)
    assert app.service.store.runs(sub.id)[0].status == "empty" and app.bus.outbound_size == 0


async def test_brief_audit_reads_only_selected_complete_abstracts(app):
    papers = [paper(f"arxiv:2401.{i:05d}", title=f"Candidate {i}") for i in range(20)]
    app.service.discovery.papers = papers
    with request_context(app.request):
        result = await app.tool.execute(action="preview")
    assert not result.is_error
    generation = app.model.calls[1][1]
    audit_payload = app.model.calls[2][1]
    assert len(generation["papers"]) == 20 and len(audit_payload["papers"]) == 1
    selected = audit_payload["papers"][0]
    assert selected["paper_id"] == papers[0].paper_id and selected["abstract"] == papers[0].abstract
    assert audit_payload["preferences"] == generation["preferences"]


async def test_preferences_are_loaded_again_on_each_run(app):
    sub = await subscribe(app)
    revision = app.service.memory.read(app.scope)["revision"]
    app.service.memory.change(app.scope, MemoryChange(action="preference", key="topics", value="关注 coding agent", source_quote="关注 coding agent"),
        expected_revision=revision, user_text="关注 coding agent", session_key="other-session")
    await app.cron.run_job(sub.job_id)
    assert app.model.calls[0][1]["preferences"]["items"][0]["value"] == "关注 coding agent"


async def test_discovery_budget_keeps_candidates_from_both_interests():
    from scholarmate.briefing import BriefEngine

    class Client:
        async def complete(self, *args):
            return json.dumps({"queries": ["rag", "coding"]})

    class MultiDiscovery:
        def recent(self, query, limit):
            return [paper(f"arxiv:{query}-{i}", title=f"{query} paper {i}", days=1) for i in range(limit)]

    results = await BriefEngine(MultiDiscovery(), Client()).discover({"items": ["rag", "coding"]})
    assert len(results) == 20
    assert sum("rag" in p.title for p in results) == 10
    assert sum("coding" in p.title for p in results) == 10


async def test_queue_commit_crash_gap_replays_same_delivery_id_without_regeneration(app, monkeypatch):
    sub = await subscribe(app)
    original = app.service.store.queued
    monkeypatch.setattr(app.service.store, "queued", lambda *args: (_ for _ in ()).throw(OSError("simulated crash")))
    await app.cron.run_job(sub.job_id)
    first = await app.bus.consume_outbound()
    assert app.outbox.claim(first)
    app.outbox.finish(first, "sent")
    assert app.service.store.runs(sub.id)[0].status == "prepared"
    monkeypatch.setattr(app.service.store, "queued", original)
    await app.cron.run_job(sub.job_id)
    again = await app.bus.consume_outbound()
    assert first.delivery_id == again.delivery_id and not app.outbox.claim(again)
    assert len(app.model.calls) == 3
    assert app.service.refresh(sub)[0].status == "sent"


async def test_definite_failure_releases_reservation_but_unknown_does_not(app):
    sub = await subscribe(app)
    await app.cron.run_job(sub.job_id)
    msg = await app.bus.consume_outbound()
    assert app.outbox.claim(msg)
    app.outbox.finish(msg, "failed", "delivery_rejected")
    assert app.service.refresh(sub)[0].status == "failed"
    assert app.service.store.unseen(app.scope, [paper()])
    later = app.service.store.claim(sub, "2027-01-02")
    prepared = app.service.store.prepare(sub, later, [item()])
    await app.service.dispatch(sub, prepared)
    msg = await app.bus.consume_outbound()
    assert app.outbox.claim(msg)
    app.outbox.finish(msg, "unknown", "timeout_after_send")
    assert app.service.refresh(sub)[0].status == "unknown"
    assert app.service.store.unseen(app.scope, [paper()]) == []


async def test_pause_during_generation_prevents_enqueue_and_resume_reuses_prepared(app):
    sub = await subscribe(app)
    chat = app.model.chat_with_retry

    async def pause(**kwargs):
        result = await chat(**kwargs)
        if kwargs["messages"][0]["content"].startswith("Independently"):
            with request_context(app.request):
                assert not (await app.tool.execute(action="pause")).is_error
        return result

    app.model.chat_with_retry = pause
    await app.cron.run_job(sub.job_id)
    assert app.bus.outbound_size == 0
    with request_context(app.request):
        assert not (await app.tool.execute(action="resume")).is_error
    await app.cron.run_job(sub.job_id)
    assert app.bus.outbound_size == 1 and len(app.model.calls) == 3


async def test_job_restart_uses_registered_executor_or_fails_closed(app):
    sub = await subscribe(app)
    restarted = CronService(app.cron.store_path, on_job=AsyncMock())
    await restarted.run_job(sub.job_id)
    restarted.on_job.assert_not_awaited()
    assert restarted.get_job(sub.job_id).state.last_status == "error"
    restarted.register_executor(EXECUTOR, app.service.execute_job)
    await restarted.run_job(sub.job_id)
    assert app.bus.outbound_size == 1


async def test_failed_subscription_save_recovers_existing_native_job(app, monkeypatch):
    original = app.service.store.save_subscription
    calls = 0

    def fail_after_job(sub):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("crash after cron commit")
        return original(sub)

    monkeypatch.setattr(app.service.store, "save_subscription", fail_after_job)
    with request_context(app.request):
        assert (await app.tool.execute(action="subscribe", time="09:00")).is_error
    monkeypatch.setattr(app.service.store, "save_subscription", original)
    sub = await subscribe(app)
    assert sub.job_id and len(app.cron.list_jobs()) == 1


async def test_arxiv_outage_is_retryable_without_reserved_papers(app, monkeypatch):
    sub = await subscribe(app)
    recent = app.service.discovery.recent
    monkeypatch.setattr(app.service.discovery, "recent", lambda *args: (_ for _ in ()).throw(TimeoutError("arxiv offline")))
    await app.cron.run_job(sub.job_id)
    assert app.service.store.runs(sub.id)[0].status == "error"
    assert app.bus.outbound_size == 0 and app.service.store.unseen(app.scope, [paper()])
    monkeypatch.setattr(app.service.discovery, "recent", recent)
    await app.cron.run_job(sub.job_id)
    assert app.bus.outbound_size == 1


async def test_disabled_memory_and_edited_route_do_not_send(app):
    sub = await subscribe(app)
    app.service.config.memory_enable = False
    await app.cron.run_job(sub.job_id)
    assert app.cron.get_job(sub.job_id).state.last_status == "skipped"
    app.service.config.memory_enable = True
    job = app.cron.get_job(sub.job_id)
    job.payload.origin_chat_id = "different-recipient"
    with pytest.raises(Exception, match="route changed"):
        await app.service.execute_job(job)
    assert app.bus.outbound_size == 0 and not app.model.calls


def test_build_lease_fences_stale_worker_and_preparation_is_atomic(tmp_path):
    from scholarmate.brief_models import Subscription

    store = BriefStore(tmp_path)
    sub = Subscription(id="one", scope="one", workspace=str(tmp_path), channel="weixin", chat_id="x",
        session_key="s", session_generation="g", time="09:00", timezone="Asia/Shanghai")
    first = store.claim(sub, "2026-12-05")
    assert store.claim(sub, "2026-12-05") is None
    with store.connect() as db:
        db.execute("UPDATE runs SET lease_until=0 WHERE id=?", (first.id,))
    second = store.claim(sub, "2026-12-05")
    with pytest.raises(ValueError, match="lease"):
        store.prepare(sub, first, [item()])
    assert store.unseen("one", [paper()])
    assert store.prepare(sub, second, [item()]).status == "prepared"


@pytest.mark.parametrize("channel,persistent,metadata", [("cli", True, {}), ("weixin", False, {}),
    ("weixin", True, {"_cron_trigger": {"job_id": "job", "run_id": "r"}})])
async def test_subscribe_rejects_untrusted_or_transient_route(app, channel, persistent, metadata):
    request = RequestContext(channel, "target", session_key="s", session_generation="g", persist_session=persistent,
                             metadata=metadata, original_user_text="push daily")
    with request_context(request):
        assert (await app.tool.execute(action="subscribe", time="09:00")).is_error
    assert not app.cron.list_jobs()


async def test_native_weixin_adapter_receives_brief_and_outbox_retries_only_before_send(app, monkeypatch):
    from nanobot.channels.weixin.runtime import WeixinChannel, WeixinConfig

    manager = ChannelManager(Config.model_validate({"channels": {"websocket": {"enabled": False}}}), app.bus,
                             config_path=app.root / "config.json")
    channel = WeixinChannel(WeixinConfig(enabled=True, allow_from=["*"], state_dir=str(app.root / "weixin")), app.bus)
    sub = await subscribe(app)
    await app.cron.run_job(sub.job_id)
    msg = await app.bus.consume_outbound()
    # Logged-out native adapter guarantees no part was sent, so the outbox parks it.
    await manager._send_scheduled(channel, msg)
    assert app.bus.delivery_status(msg.delivery_id) == "pending"
    with sqlite3.connect(manager._outbox.path) as db:
        db.execute("UPDATE deliveries SET next_attempt=0")
    channel._client, channel._token = object(), "synthetic-test-token"
    channel._context_tokens["wx-user"] = "test-context"
    channel._context_token_at["wx-user"] = time.time()
    channel._typing_tickets["wx-user"] = {"ticket": "", "next_fetch_at": time.time()+3600}
    channel._api_post = AsyncMock(return_value={"ret": 0})
    await manager._send_scheduled(channel, msg)
    assert app.bus.delivery_status(msg.delivery_id) == "sent"
    bodies = [call.args[1] for call in channel._api_post.await_args_list if call.args[0] == "ilink/bot/sendmessage"]
    assert bodies and all(b["msg"]["to_user_id"] == "wx-user" for b in bodies)
    assert "ScholarMate" in bodies[0]["msg"]["item_list"][0]["text_item"]["text"]
    assert len(app.model.calls) == 3  # channel retry did not rediscover or regenerate
