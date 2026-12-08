"""Exercise the real nanobot MemoryArchiver with deterministic provider responses."""
import asyncio
import json

import pytest

from nanobot.agent.memory import MemoryStore
from nanobot.providers.base import GenerationSettings, LLMResponse
from scholarmate.compaction import compact_research_state
from scholarmate.qa import QuestionEngine, remember
from scholarmate.qa_models import (
    Answer,
    Reference,
    ResearchState,
    ResearchTurn,
    routing_context,
)
from nanobot.utils.llm_runtime import LLMRuntime


class Provider:
    def __init__(self, response="- [ephemeral] Compare p1 and p2; retain the missing baseline question.", fail=False):
        self.response, self.fail, self.calls = response, fail, []

    async def chat_stream_with_retry(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("test provider unavailable")
        return LLMResponse(content=self.response)


def runtime(provider):
    return LLMRuntime(provider=provider, model="scripted", generation=GenerationSettings(max_tokens=2048),
                      context_window_tokens=32000)


def state(count=4):
    return ResearchState(turns=[ResearchTurn(question=f"question-{i}", standalone_query=f"paper-{i}",
        answer=f"answer-{i} [1]", references=[Reference(number=1, paper_id=f"p{i}", evidence_id=f"c{i}",
            title=f"Paper {i}", page=i+1, source="local", quote=f"verbatim source text {i}")]) for i in range(count)])


@pytest.mark.asyncio
async def test_archive_reuses_nanobot_and_pins_latest_turn_and_reference_ids(tmp_path):
    original = state()
    original.turns[0].answer *= 10000
    before = original.model_copy(deep=True)
    provider = Provider()
    store = MemoryStore(tmp_path)
    compacted = await compact_research_state(original, runtime=runtime(provider), store=store,
                                             session_key="cli:research", budget=6000)
    assert len(provider.calls) == 1
    assert "compact replacement checkpoint" in provider.calls[0]["messages"][-1]["content"]
    assert provider.calls[0]["max_tokens"] == 2048
    assert provider.calls[0]["messages"][0]["role"] == "system"
    assert compacted.turns == original.turns[-1:]
    assert {r.evidence_id for r in compacted.summary_references} == {"c0", "c1", "c2"}
    assert "Compare p1" in compacted.summary
    assert original == before  # caller only publishes after a successful question
    assert not store.history_file.exists()  # paper conclusions do not become Dream profile input
    resumed = ResearchState.model_validate_json(compacted.model_dump_json())
    updated = remember(resumed, "new question", Answer(status="refuse", answer="missing evidence"))
    assert updated.summary == compacted.summary and updated.summary_references == compacted.summary_references


@pytest.mark.asyncio
async def test_under_budget_does_not_spend_a_summary_call(tmp_path):
    provider = Provider()
    original = state(2)
    assert await compact_research_state(original, runtime=runtime(provider), store=MemoryStore(tmp_path),
                                        session_key="one", budget=6000) is original
    assert not provider.calls


@pytest.mark.asyncio
async def test_four_short_turns_rotate_using_native_checkpoint_without_model_wait(tmp_path):
    provider = Provider()
    original = state()
    trace = []
    result = await compact_research_state(original, runtime=runtime(provider), store=MemoryStore(tmp_path),
                                         session_key="one", budget=6000, trace=trace)
    assert not provider.calls
    assert result.turns == original.turns[-1:]
    assert all(f"question-{i}" in result.summary for i in range(3))
    assert {r.evidence_id for r in result.summary_references} == {"c0", "c1", "c2"}
    assert trace[0].status == "bounded_checkpoint"


@pytest.mark.asyncio
async def test_budget_triggers_before_four_turns(tmp_path):
    provider = Provider()
    original = state(2)
    original.turns[0].answer = "Important condition, not a universal claim. " * 500
    compacted = await compact_research_state(original, runtime=runtime(provider), store=MemoryStore(tmp_path),
                                             session_key="one", budget=1000)
    assert provider.calls and len(compacted.turns) == 1 and compacted.summary_references[0].evidence_id == "c0"


@pytest.mark.asyncio
async def test_archive_failure_uses_native_raw_checkpoint_without_long_term_pollution(tmp_path):
    provider = Provider(fail=True)
    store = MemoryStore(tmp_path)
    original = state()
    original.summary = "previous research constraint"
    original.turns[0].answer *= 10000
    compacted = await compact_research_state(original, runtime=runtime(provider), store=store,
                                             session_key="one", budget=6000)
    assert "previous research constraint" in compacted.summary
    assert "question-" in compacted.summary
    assert compacted.summary_references and not store.history_file.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["length", "timeout"])
async def test_bounded_raw_recovery_keeps_later_corrections_and_every_archived_question(tmp_path, failure):
    class IncompleteProvider(Provider):
        async def chat_stream_with_retry(self, **kwargs):
            self.calls.append(kwargs)
            if failure == "timeout":
                await asyncio.Event().wait()
            return LLMResponse(content="UNFINISHED SUMMARY", finish_reason="length")

    provider = IncompleteProvider()
    original = state()
    original.summary = "Previous comparison constraint."
    original.turns[0].answer = "An excessively long early answer. " * 4000
    original.turns[2].question = "Correction: compare only p1 and p2, exclude p0."
    trace = []
    store = MemoryStore(tmp_path)
    compacted = await compact_research_state(original, runtime=runtime(provider), store=store,
        session_key="one", budget=6000, timeout_seconds=0.01, trace=trace)
    assert len(provider.calls) == 1  # recovery never requests another model completion
    for text in (original.summary, "question-0", "question-1", original.turns[2].question):
        assert text in compacted.summary
    assert "UNFINISHED SUMMARY" not in compacted.summary
    assert compacted.turns == original.turns[-1:]
    assert {r.evidence_id for r in compacted.summary_references} == {"c0", "c1", "c2"}
    assert len(compacted.summary) < 5000 and not store.history_file.exists()
    if failure == "timeout":
        assert trace[0].status == "timeout_fallback"


@pytest.mark.asyncio
async def test_external_cancellation_does_not_publish_a_compacted_state(tmp_path):
    entered = asyncio.Event()

    class PendingProvider(Provider):
        async def chat_stream_with_retry(self, **kwargs):
            entered.set()
            await asyncio.Event().wait()

    original = state()
    original.turns[0].answer *= 10000
    before = original.model_copy(deep=True)
    task = asyncio.create_task(compact_research_state(original, runtime=runtime(PendingProvider()),
        store=MemoryStore(tmp_path), session_key="one", budget=6000))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert original == before


def test_routing_projection_preserves_citation_identity_without_duplicate_quotes():
    original = state()
    projection = routing_context(original)
    assert "quote" not in projection["turns"][0]["references"][0]
    assert projection["turns"][0]["references"][0]["evidence_id"] == "c0"
    assert original.turns[0].references[0].quote


@pytest.mark.asyncio
async def test_followup_to_compressed_reference_must_re_read_evidence(tmp_path):
    compacted = await compact_research_state(state(), runtime=runtime(Provider()), store=MemoryStore(tmp_path),
                                             session_key="one", budget=6000)
    reads = []

    class Library:
        def passages(self, cid, **kwargs):
            reads.append((cid, kwargs))
            return []  # stale evidence; summary itself may never satisfy the question

        def search(self, query, **kwargs):
            return {"results": [], "degradations": []}

    class Client:
        async def complete(self, stage, instruction, payload):
            data = json.loads(payload)
            if stage == "NLU":
                assert data["history"]["summary_references"][0]["evidence_id"] == "c0"
                return json.dumps({"intent": "follow_up", "standalone_query": "Verify paper p0's claim",
                    "paper_ids": ["p0"], "prior_evidence_ids": ["c0"]})
            assert stage == "Reflect" and data["passages"] == []
            return json.dumps({"action": "refuse", "evidence_ids": []})

    result = await QuestionEngine(Library(), Client()).run("前面第一篇的依据呢？", compacted)
    assert result.status == "refuse" and not result.references
    assert reads == [("c0", {"context": 0, "paper_ids": ["p0"]})]
