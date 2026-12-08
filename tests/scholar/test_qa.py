"""Scripted model outputs test orchestration contracts, not model accuracy."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.scholar import AskLibraryTool
from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.qa import QuestionEngine, remember
from scholarmate.qa_models import Answer, Reference, ResearchState, ResearchTurn
from scholarmate.qa_provider import RuntimeCompletion
from scholarmate.qa_store import session_identity
from scholarmate.routing import AgentRoute, resolve_agent_route, routing_metadata


def passage(cid="c1", paper="p1", text="The model uses retrieval to improve factual accuracy."):
    return {"id": cid, "parent_id": cid, "paper_id": paper, "text": text,
            "page": 2, "section": "Method", "start": 0, "end": len(text),
            "paper": {"paper_id": paper, "title": "Paper " + paper, "source": "local:" + paper,
                      "version": "v1", "abstract": "", "authors": []}}


def plan(intent="new_search", **kwargs):
    return {"intent": intent, "standalone_query": "论文的检索机制是什么？", "sparse_query_en": "retrieval mechanism", **kwargs}


def decision(ids=None, action="answer", **kwargs):
    value = {"action": action, "evidence_ids": ids or ["c1"], **kwargs}
    if action in {"answer", "partial_answer"}:
        value.setdefault("claims", draft()["claims"])
    return value


def draft(cid="c1", paper="p1", quote="uses retrieval to improve factual accuracy", text="模型通过检索改善事实准确性。"):
    return {"claims": [{"text": text, "citations": [{"paper_id": paper, "evidence_id": cid, "quote": quote}]}]}


def audit(supported=True):
    return {"claims": [{"index": 0, "supported": supported, "reason": "checked against quoted passage"}]}


class ScriptedClient:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    async def complete(self, stage, instruction, payload):
        self.calls.append((stage, json.loads(payload)))
        expected, result = self.steps.pop(0)
        assert stage == expected
        if isinstance(result, Exception):
            raise result
        if callable(result):
            result = result(json.loads(payload))
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


class Library:
    def __init__(self, searches=None, reads=None):
        self.searches = list(searches if searches is not None else [[passage()]])
        self.reads = reads or {}
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        return {"results": self.searches.pop(0), "degradations": []}

    def passages(self, evidence_id, **kwargs):
        self.calls.append(("read", evidence_id, kwargs))
        return self.reads.get((evidence_id, kwargs["context"]), [])


def prior_state():
    return ResearchState(turns=[ResearchTurn(question="论文讲了什么？", standalone_query="Paper p1",
        answer="一个历史结论，仅用于确定追问对象。", references=[Reference(number=1, paper_id="p1", evidence_id="c1",
            title="Paper p1", page=2, source="local:p1", quote="uses retrieval to improve factual accuracy")])])


@pytest.mark.asyncio
async def test_question_and_followup_read_current_evidence_first():
    library = Library(reads={("c1", 0): [passage()]})
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft())["claims"]}), ("Grounding", audit()),
                            ("NLU", plan("follow_up", paper_ids=["p1"], prior_evidence_ids=["c1"])),
                            ("Reflect", {**decision(), "claims": (draft())["claims"]}), ("Grounding", audit())])
    engine = QuestionEngine(library, client)
    first = await engine.run("论文讲了什么？", ResearchState())
    assert first.status == "answer" and first.references[0].page == 2
    state = remember(ResearchState(), "论文讲了什么？", first)
    second = await engine.run("它是怎么做的？", state)
    assert second.status == "answer"
    assert [c[0] for c in library.calls] == ["search", "read"]
    assert library.calls[1][2] == {"context": 0, "paper_ids": ["p1"]}
    assert client.calls[3][1]["history"]["turns"][0]["references"][0]["evidence_id"] == "c1"


@pytest.mark.asyncio
async def test_followup_expands_neighbors_then_searches_specific_gap():
    second = passage("c2", text="Training uses supervised learning on labeled examples.")
    library = Library(searches=[[second]], reads={("c1", 0): [passage()], ("c1", 1): [passage()]})
    client = ScriptedClient([
        ("NLU", plan("follow_up", paper_ids=["p1"], prior_evidence_ids=["c1"])),
        ("Reflect", decision(action="read", read_id="e1", missing_information="training details")),
        ("Reflect", decision(action="search", query="training method", sparse_query_en="supervised training",
                             missing_information="training method not in adjacent text")),
        ("Reflect", {**decision(["e2"]), "claims": (draft("e2", quote="uses supervised learning on labeled examples", text="训练使用有标注样本。"))["claims"]}),
        ("Grounding", audit()),
    ])
    result = await QuestionEngine(library, client).run("它怎么训练？", prior_state())
    assert result.status == "answer" and result.references[0].evidence_id == "c2"
    assert [c[0] for c in library.calls] == ["read", "read", "search"]
    assert library.calls[-1][2]["paper_ids"] == ["p1"]


@pytest.mark.asyncio
async def test_stale_prior_reference_is_not_reused_as_evidence():
    library = Library(searches=[[]])
    client = ScriptedClient([
        ("NLU", plan("follow_up", paper_ids=["p1"], prior_evidence_ids=["c1"])),
        ("Reflect", decision(action="refuse")),
    ])
    result = await QuestionEngine(library, client).run("原文在哪里？", prior_state())
    assert result.status == "refuse" and not result.references
    assert [c[0] for c in library.calls] == ["read", "search"]
    assert client.calls[1][1]["passages"] == []


@pytest.mark.asyncio
async def test_independent_topic_does_not_inherit_history_paper_filter():
    library = Library()
    client = ScriptedClient([("NLU", plan(paper_ids=["p1"])), ("Reflect", decision(action="refuse"))])
    await QuestionEngine(library, client).run("换个话题找其他论文", prior_state())
    assert library.calls[0][2]["paper_ids"] is None
    assert "history" not in client.calls[1][1]


@pytest.mark.asyncio
async def test_cross_paper_comparison_preserves_both_explicit_targets():
    library = Library(searches=[[passage(), passage("c2", "p2")]])
    two_claims = {"claims": [draft()["claims"][0], draft("c2", "p2")["claims"][0]]}
    client = ScriptedClient([("NLU", plan(paper_ids=["p1", "p2"])), ("Reflect", {**decision(["c1", "c2"]), "claims": (two_claims)["claims"]}), ("Grounding", {"claims": [
                                {"index": i, "supported": True, "reason": "supported"} for i in range(2)]})])
    result = await QuestionEngine(library, client).run("比较两篇论文", ResearchState(), ["p1", "p2"])
    assert result.status == "answer" and {r.paper_id for r in result.references} == {"p1", "p2"}
    assert library.calls[0][2]["paper_ids"] == ["p1", "p2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("nlu", [plan("clarify", clarification="你指的是哪篇？"),
                                   plan("follow_up", prior_evidence_ids=["invented"]),
                                   plan("follow_up", paper_ids=["unknown"])])
async def test_ambiguous_or_hallucinated_reference_requests_clarification(nlu):
    library = Library()
    result = await QuestionEngine(library, ScriptedClient([("NLU", nlu)])).run("它呢？", prior_state())
    assert result.status == "clarify" and not library.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [draft(cid="invented"), draft(paper="another"), draft(quote="fabricated exact quote")])
async def test_invalid_citations_are_repaired_before_publication(bad):
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (bad)["claims"]}),
                            ("Generate", draft()), ("Grounding", audit())])
    result = await QuestionEngine(Library(), client).run("论文内容？", ResearchState())
    assert result.status == "answer"
    assert any(t.stage == "CitationValidation" and t.status == "rejected" for t in result.trace)
    assert client.calls[2][1]["validation_errors"]


@pytest.mark.asyncio
async def test_true_quote_does_not_validate_unsupported_claim():
    bad = draft(text="模型在所有任务上都达到100%的准确率。")
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (bad)["claims"]}), ("Grounding", audit(False)),
                            ("Generate", bad), ("Grounding", audit(False))])
    result = await QuestionEngine(Library(), client).run("准确率多少？", ResearchState())
    assert result.status == "refuse" and not result.references and "100%" not in result.answer


@pytest.mark.asyncio
async def test_missing_audit_claim_cannot_pass_vacuously():
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft())["claims"]}),
                            ("Grounding", {"claims": []}), ("Generate", draft()), ("Grounding", {"claims": []})])
    result = await QuestionEngine(Library(), client).run("论文内容？", ResearchState())
    assert result.status == "refuse"


@pytest.mark.asyncio
async def test_unseen_versioned_target_rejects_draft_even_when_model_says_answer():
    client = ScriptedClient([("NLU", plan()), ("Reflect", decision())])
    library = Library(searches=[[passage(text="We use BART-large. Related work mentions GPT-2.")]])
    result = await QuestionEngine(library, client).run("论文报告了GPT-5的实验吗？", ResearchState())
    assert result.status == "refuse" and result.trace[-1].stage == "EvidenceCoverage"
    assert "不能断言" in result.answer
    assert [call[0] for call in client.calls] == ["NLU", "Reflect"]


@pytest.mark.asyncio
async def test_versioned_target_present_in_evidence_still_requires_audit():
    text = "We did not evaluate GPT-5 in this study."
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft(quote=text, text="本研究没有评估 GPT-5。"))["claims"]}), ("Grounding", audit())])
    result = await QuestionEngine(Library(searches=[[passage(text=text)]]), client).run("GPT-5测试了吗？", ResearchState())
    assert result.status == "answer" and client.calls[-1][0] == "Grounding"


@pytest.mark.asyncio
async def test_partial_answer_is_labeled_and_has_audited_references():
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(action="partial_answer", missing_information="no scores"), "claims": (draft())["claims"]}), ("Grounding", audit())])
    result = await QuestionEngine(Library(), client).run("方法和准确率？", ResearchState())
    assert result.status == "partial_answer" and "其余问题尚缺" in result.answer and result.references


@pytest.mark.asyncio
async def test_distinct_quotes_in_one_parent_have_stable_labels_and_followup_reads_parent():
    text = "Retrieval improves accuracy. Training uses labeled examples."
    claims = [draft(quote="Retrieval improves accuracy.", text="检索提高准确性。")["claims"][0],
              draft(quote="Training uses labeled examples.", text="训练使用标注样本。")["claims"][0],
              draft(quote="Retrieval improves accuracy.", text="原文报告检索有助于准确性。")["claims"][0]]
    evidence = passage(text=text)
    library = Library(searches=[[evidence]], reads={("c1", 0): [evidence]})
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": ({"claims": claims})["claims"]}),
        ("Grounding", {"claims": [{"index": i, "supported": True, "reason": ""} for i in range(3)]}),
        ("NLU", plan("follow_up", paper_ids=["p1"], prior_evidence_ids=["c1"])),
        ("Reflect", {**decision(), "claims": ({"claims": [claims[1]]})["claims"]}), ("Grounding", audit())])
    engine = QuestionEngine(library, client)
    first = await engine.run("方法和训练？", ResearchState())
    assert len(first.references) == 2
    assert [r.number for r in first.references] == [1, 2]
    assert all(r.quote in first.answer and r.source in first.answer for r in first.references)
    assert "训练使用标注样本。 [2]" in first.answer
    assert "原文报告检索有助于准确性。 [1]" in first.answer
    second = await engine.run("[2] 支持什么？", remember(ResearchState(), "方法和训练？", first))
    assert second.status == "answer" and second.references[0].quote == claims[1]["citations"][0]["quote"]
    history = client.calls[3][1]["history"]["turns"][0]
    assert [r["number"] for r in history["references"]] == [1, 2]
    assert "原文：" not in history["answer"] and "训练使用标注样本。 [2]" in history["answer"]
    assert library.calls[-1][0:2] == ("read", "c1")


@pytest.mark.asyncio
async def test_model_context_keeps_full_parent_without_repeated_children_or_abstracts():
    row = passage()
    row["paper"]["abstract"] = "Metadata abstract must not substitute for full text."
    row["matches"] = [{"child_id": "child1", "text": row["text"], "page": 2, "section": "Method", "start": 0, "end": 40}]
    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft())["claims"]}), ("Grounding", audit())])
    result = await QuestionEngine(Library(searches=[[row]]), client).run("方法？", ResearchState())
    assert result.status == "answer"
    for _, payload in client.calls[1:]:
        context = payload.get("passages", payload.get("evidence"))[0]
        assert context["text"] == row["text"] and context["title"] == row["paper"]["title"]
        assert "matches" not in context and "paper" not in context


@pytest.mark.asyncio
async def test_pdf_wrapped_word_is_restored_before_audit_without_a_generation_retry():
    original = "We com-\npare two models and do not claim 100% accuracy."

    def check_restored(payload):
        assert payload["draft"]["claims"][0]["citations"][0]["quote"] == original
        return audit()

    client = ScriptedClient([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft(quote="We compare two models and do not claim 100% accuracy.", text="论文比较两个模型。"))["claims"]}),
        ("Grounding", check_restored)])
    result = await QuestionEngine(Library(searches=[[passage(text=original)]]), client).run("比较？", ResearchState())
    assert result.status == "answer" and result.references[0].quote == original
    assert [c[0] for c in client.calls] == ["NLU", "Reflect", "Grounding"]


@pytest.mark.parametrize("quote", ["We compare two models and do claim 100% accuracy.",
    "We compare two models and do not claim 99% accuracy.", "We compare three models and do not claim 100% accuracy."])
def test_pdf_layout_restoration_does_not_accept_changed_claims(quote):
    from scholarmate.citations import validate_citations
    from scholarmate.qa_models import Draft

    value = Draft.model_validate(draft(quote=quote))
    assert validate_citations(value, {"c1": passage(text="We com-\npare two models and do not claim 100% accuracy.")})


@pytest.mark.asyncio
async def test_retrieval_budget_stops_further_tool_calls():
    client = ScriptedClient([("NLU", plan()),
                            ("Reflect", decision(action="search", query="new query", missing_information="unknown score")),
                            ("Reflect", decision(action="search", query="another query", missing_information="unknown score"))])
    library = Library(searches=[[passage()], []])
    result = await QuestionEngine(library, client, max_calls=2).run("分数多少？", ResearchState())
    assert result.status == "refuse" and len(library.calls) == 2
    assert result.trace[-1].detail == "budget_exhausted"


@pytest.mark.asyncio
async def test_incomplete_search_request_is_repaired_before_supplementary_retrieval():
    def repair(payload):
        assert "missing_information" in payload["format_error"]
        return decision(action="search", query="Wikipedia corpus size", missing_information="corpus size")

    client = ScriptedClient([("NLU", plan()),
        ("Reflect", decision(action="search", query="Wikipedia corpus size")), ("Reflect", repair),
        ("Reflect", {**decision(), "claims": (draft())["claims"]}), ("Grounding", audit())])
    library = Library(searches=[[passage()], [passage()]])
    result = await QuestionEngine(library, client).run("语料规模？", ResearchState())
    assert result.status == "answer"
    assert [call[1] for call in library.calls] == [plan()["standalone_query"], "Wikipedia corpus size"]
    assert [t.status for t in result.trace if t.stage == "Reflect"] == ["invalid_json", "ok", "ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reflection", [decision(["invented"]),
    decision(action="read", read_id="unread", missing_information="missing detail"),
    decision(action="search", query="论文的检索机制是什么？", missing_information="missing detail")])
async def test_reflection_cannot_cite_unread_ids_or_repeat_requests(reflection):
    library = Library()
    client = ScriptedClient([("NLU", plan()), ("Reflect", reflection)])
    result = await QuestionEngine(library, client).run("论文内容？", ResearchState())
    assert result.status == "refuse" and len(library.calls) == 1 and not result.references


@pytest.mark.asyncio
async def test_json_repair_and_provider_failure_do_not_leak_drafts_or_credentials():
    client = ScriptedClient([("NLU", "not json"), ("NLU", plan()),
                            ("Reflect", RuntimeError("https://private.example/?key=secret"))])
    result = await QuestionEngine(Library(), client).run("论文内容？", ResearchState())
    assert result.status == "error" and "secret" not in result.model_dump_json()
    assert [t.status for t in result.trace][:2] == ["invalid_json", "ok"]
    failure = next(t for t in result.trace if t.stage == "Reflect")
    assert failure.status == "error" and failure.detail == "RuntimeError"


def test_domain_context_bounded_and_session_reset_changes_identity():
    state = prior_state()
    for i in range(8):
        state = remember(state, str(i), Answer(status="refuse", answer="no evidence"))
    assert len(state.turns) == 4 and state.turns[0].question == "4"
    assert session_identity("chat:1", "old") != session_identity("chat:1", "new")
    assert session_identity("chat:1", "new") != session_identity("chat:2", "new")


@pytest.mark.asyncio
async def test_runtime_adapter_uses_admitted_model_and_rejects_truncation():
    calls = []

    async def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content='{}', finish_reason="length", tool_calls=[])

    runtime = SimpleNamespace(provider=SimpleNamespace(chat_with_retry=chat), model="admitted-model",
                              generation=SimpleNamespace(max_tokens=8192, reasoning_effort=None), context_window_tokens=32000)
    with pytest.raises(RuntimeError, match="output_limit"):
        await RuntimeCompletion(runtime).complete("NLU", "system policy", "data")
    assert calls[0]["model"] == "admitted-model" and calls[0]["max_tokens"] == 8192


@pytest.mark.asyncio
@pytest.mark.parametrize("routing_effort", ["none", "low", None])
async def test_routing_override_preserves_generation_and_independent_audit_settings(routing_effort):
    calls = []

    async def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content='{}', finish_reason="stop", tool_calls=[])

    runtime = SimpleNamespace(provider=SimpleNamespace(chat_with_retry=chat), model="admitted-model",
        generation=SimpleNamespace(max_tokens=8192, reasoning_effort="high"), context_window_tokens=32000)
    client = RuntimeCompletion(runtime, routing_reasoning_effort=routing_effort)
    for stage in ("NLU", "Reflect", "BriefPlan", "Generate", "Grounding", "BriefGenerate", "BriefAudit"):
        await client.complete(stage, "policy", "data")
    assert [c["reasoning_effort"] for c in calls] == [routing_effort or "high", "high", routing_effort or "high"] + ["high"] * 4
    assert all(c["model"] == runtime.model and c["max_tokens"] == 8192 for c in calls)
    assert runtime.generation.reasoning_effort == "high"


@pytest.mark.asyncio
async def test_context_budget_rejects_call_before_provider_request():
    async def forbidden(**kwargs):
        pytest.fail("oversized prompt must not reach provider")

    runtime = SimpleNamespace(provider=SimpleNamespace(chat_with_retry=forbidden,
        estimate_prompt_tokens=lambda *args: (10000, "test")), model="small-model", context_window_tokens=8000,
        generation=SimpleNamespace(max_tokens=2048, reasoning_effort=None))
    with pytest.raises(ValueError, match="context budget"):
        await RuntimeCompletion(runtime).complete("Reflect", "policy", "evidence")


@pytest.mark.asyncio
async def test_generation_and_audit_effort_are_stage_local_without_shortening_output_budget():
    calls = []

    async def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content='{}', finish_reason="stop", tool_calls=[])

    runtime = SimpleNamespace(provider=SimpleNamespace(chat_with_retry=chat), model="same-model",
        generation=SimpleNamespace(max_tokens=8192, reasoning_effort="high"), context_window_tokens=32000)
    client = RuntimeCompletion(runtime, generation_reasoning_effort="none", audit_reasoning_effort="low")
    for stage in ("Generate", "Grounding", "Reflect", "BriefAudit"):
        await client.complete(stage, "policy", "data")
    assert [c["reasoning_effort"] for c in calls] == ["none", "low", "none", "high"]
    assert all(c["max_tokens"] == 8192 for c in calls)
    assert runtime.generation.reasoning_effort == "high"


@pytest.mark.asyncio
async def test_stalled_audit_is_cancelled_without_publishing_valid_looking_draft():
    cancelled = asyncio.Event()

    class StalledAudit(ScriptedClient):
        async def complete(self, stage, instruction, payload):
            if stage == "Grounding":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return await super().complete(stage, instruction, payload)

    client = StalledAudit([("NLU", plan()), ("Reflect", {**decision(), "claims": (draft())["claims"]})])
    result = await QuestionEngine(Library(), client, stage_timeout_seconds=.02).run("论文的机制？", ResearchState())
    assert result.status == "error" and not result.references and "模型通过检索" not in result.answer
    assert cancelled.is_set()
    assert any(t.stage == "Grounding" and t.detail == "stage_timeout" for t in result.trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("alias,expected", [("e1", "answer"), ("e99", "refuse")])
async def test_generation_aliases_restore_real_ids_before_audit_and_reject_unknown_ids(alias, expected):
    steps = [("NLU", plan()), ("Reflect", {**decision(), "claims": (draft(cid=alias))["claims"]})]
    steps += [("Grounding", audit())] if expected == "answer" else [("Generate", draft(cid=alias))]
    client = ScriptedClient(steps)
    result = await QuestionEngine(Library(), client).run("检索机制？", ResearchState())
    assert result.status == expected
    assert client.calls[1][1]["passages"][0]["id"] == "e1"
    if expected == "answer":
        assert result.references[0].evidence_id == "c1"
        audit_payload = client.calls[-1][1]
        assert audit_payload["draft"]["claims"][0]["citations"][0]["evidence_id"] == "c1"
        assert audit_payload["evidence"][0]["id"] == "c1"
    else:
        assert not result.references and all(stage != "Grounding" for stage, _ in client.calls)


@pytest.mark.asyncio
async def test_numbered_followup_keeps_exact_quote_when_two_citations_share_parent():
    state = prior_state()
    quote = "The document encoder remains fixed."
    state.turns[0].references.append(state.turns[0].references[0].model_copy(update={"number": 2, "quote": quote}))
    state.turns[0].answer = "检索改善准确性。 [1]\n\n文档编码器固定。 [2]"
    row = passage(text=passage()["text"] + " " + quote)
    client = ScriptedClient([
        ("NLU", plan("follow_up", citation_numbers=[2])), ("Reflect", {**decision(), "claims": (draft(quote=quote, text="上一轮第 2 条引文说明文档编码器固定。"))["claims"]}), ("Grounding", audit())])
    library = Library(reads={("c1", 0): [row]})
    result = await QuestionEngine(library, client).run("上一轮 [2] 支持什么？", state)
    assert result.status == "answer" and result.references[0].quote == quote
    assert [c[0] for c in library.calls] == ["read"]
    for _, payload in client.calls[1:]:
        assert "上一轮 [2] 支持什么？" in payload["question"]
        focus = payload["citation_focus"]
        assert len(focus) == 1 and focus[0]["original_number"] == 2 and focus[0]["quote"] == quote
        assert focus[0]["previous_claims"] == ["文档编码器固定。 [2]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("number,changed,status", [(9, False, "clarify"), (1, True, "refuse")])
async def test_numbered_followup_does_not_invent_number_or_reuse_changed_source(number, changed, status):
    client = ScriptedClient([("NLU", plan("follow_up", citation_numbers=[number]))])
    library = Library(reads={("c1", 0): [passage(text="The source has changed.")] if changed else [passage()]})
    result = await QuestionEngine(library, client).run(f"上一轮 [{number}] 在哪里？", prior_state())
    assert result.status == status and not result.references
    assert not any(c[0] == "search" for c in library.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", [True, False])
@pytest.mark.parametrize("extra_claim", [True, False])
@pytest.mark.parametrize("merged", [True, False])
async def test_citation_focus_rejects_adjacent_quote_and_audits_only_scoped_repair(repair, extra_claim, merged):
    adjacent = "The document encoder remains fixed."
    row = passage(text=passage()["text"] + " " + adjacent)
    expanded = draft()
    addition = draft(quote=adjacent, text="文档编码器固定。")
    if extra_claim:
        expanded["claims"].extend(addition["claims"])
    else:
        expanded["claims"][0]["citations"].extend(addition["claims"][0]["citations"])
    steps = [("NLU", plan("follow_up", citation_numbers=[1])),
             ("Reflect", decision(claims=expanded["claims"])),
             ("Generate", draft() if repair else expanded)]
    if repair:
        steps.append(("Grounding", audit()))
    route_plan = resolve_agent_route(AgentRoute(intent="follow_up", context_revision=1, citation_numbers=[1]),
                                    "上一轮 [1] 支持什么？", prior_state(), 1) if merged else None
    if merged:
        steps.pop(0)
    client = ScriptedClient(steps)
    result = await QuestionEngine(Library(reads={("c1", 0): [row]}), client).run(
        "上一轮 [1] 支持什么？", prior_state(), plan=route_plan)
    assert result.status == ("answer" if repair else "refuse")
    repair_payload = next(payload for stage, payload in client.calls if stage == "Generate")
    assert any("ONLY exact citation_focus" in error for error in repair_payload["validation_errors"])
    if repair:
        assert [r.quote for r in result.references] == [prior_state().turns[0].references[0].quote]
        assert client.calls[-1][0] == "Grounding"
        assert len(client.calls[-1][1]["draft"]["claims"]) == 1
        assert adjacent in client.calls[-1][1]["evidence"][0]["text"]  # Keep full context for independent review.
    else:
        assert not result.references and all(stage != "Grounding" for stage, _ in client.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["search", "read"])
async def test_citation_focus_cannot_expand_retrieval_scope(action):
    client = ScriptedClient([("NLU", plan("follow_up", citation_numbers=[1])),
        ("Reflect", decision(action=action, query="encoder", sparse_query_en="encoder", read_id="c1",
                             missing_information="encoder details"))])
    library = Library(reads={("c1", 0): [passage()]})
    result = await QuestionEngine(library, client).run("上一轮 [1] 支持什么？", prior_state())
    assert result.status == "refuse" and not result.references
    assert len(library.calls) == 1 and library.calls[0][2]["context"] == 0
    assert result.trace[-1].detail == "citation_focus_boundary"


@pytest.mark.asyncio
async def test_citation_focus_allows_two_requested_quotes_from_same_parent():
    state = prior_state()
    adjacent = "The document encoder remains fixed."
    state.turns[0].references.append(state.turns[0].references[0].model_copy(update={"number": 2, "quote": adjacent}))
    claims = draft()["claims"] + draft(quote=adjacent, text="文档编码器固定。口径仅限该引文。 ")["claims"]
    client = ScriptedClient([("NLU", plan("follow_up", citation_numbers=[1, 2])),
        ("Reflect", decision(claims=claims)), ("Grounding", {"claims": [
            {"index": i, "supported": True, "reason": ""} for i in range(2)]})])
    library = Library(reads={("c1", 0): [passage(text=passage()["text"] + " " + adjacent)]})
    result = await QuestionEngine(library, client).run("上一轮 [1] 和 [2] 分别支持什么？", state)
    assert result.status == "answer"
    assert [r.quote for r in result.references] == [r.quote for r in state.turns[0].references]
    assert len(library.calls) == 1


@pytest.mark.asyncio
async def test_exact_focused_citation_cannot_bypass_independent_semantic_audit():
    unsupported = draft(text="文档编码器固定。")  # Real original quote, unrelated conclusion.
    client = ScriptedClient([("NLU", plan("follow_up", citation_numbers=[1])),
        ("Reflect", decision(claims=unsupported["claims"])), ("Grounding", audit(False)),
        ("Generate", unsupported), ("Grounding", audit(False))])
    result = await QuestionEngine(Library(reads={("c1", 0): [passage()]}), client).run("上一轮 [1] 支持什么？", prior_state())
    assert result.status == "refuse" and not result.references
    assert [stage for stage, _ in client.calls].count("Grounding") == 2


@pytest.mark.asyncio
async def test_merged_route_skips_nlu_but_independent_audit_can_reject():
    state = prior_state()
    route = AgentRoute(intent="follow_up", context_revision=1, citation_numbers=[1])
    resolved = resolve_agent_route(route, "上一轮 [1] 支持什么？", state, 1)
    client = ScriptedClient([("Reflect", decision()), ("Grounding", audit(False)),
                            ("Generate", draft()), ("Grounding", audit(False))])
    result = await QuestionEngine(Library(reads={("c1", 0): [passage()]}), client).run(
        "上一轮 [1] 支持什么？", state, plan=resolved)
    assert result.status == "refuse" and not result.references
    assert client.calls[0][0] == "Reflect"
    assert result.trace[0].stage == "NLU" and result.trace[0].status == "merged"
    assert [stage for stage, _ in client.calls].count("Grounding") == 2


def test_agent_route_preserves_comparison_and_does_not_scope_independent_question_to_history():
    state = prior_state()
    state.turns[0].references.append(state.turns[0].references[0].model_copy(
        update={"paper_id": "p2", "evidence_id": "c2", "number": 2, "title": "Paper 2"}))
    plan = resolve_agent_route(AgentRoute(intent="follow_up", context_revision=7,
        standalone_query="Compare the retrieval in Paper 1 and Paper 2", sparse_query_en="retrieval comparison"),
        "它们有何区别？", state, 7)
    assert plan and plan.paper_ids == ["p1", "p2"] and plan.prior_evidence_ids == ["c1", "c2"]
    independent = resolve_agent_route(AgentRoute(intent="new_search", standalone_query="A new paper"), "新论文？", state, 7)
    assert independent and not independent.paper_ids and not independent.prior_evidence_ids


@pytest.mark.parametrize("route", [
    AgentRoute(intent="follow_up", context_revision=2, citation_numbers=[1]),
    AgentRoute(intent="follow_up", citation_numbers=[1]),
    AgentRoute(intent="new_search", standalone_query="What does the whole paper say?"),
    AgentRoute(intent="follow_up", context_revision=3, citation_numbers=[1, 2]),
])
def test_stale_or_missing_history_and_dropped_citation_use_native_nlu(route):
    assert resolve_agent_route(route, "上一轮 [1] 支持什么？", prior_state(), 3) is None


@pytest.mark.asyncio
async def test_invalid_route_fails_before_database_access(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: pytest.fail("unexpected I/O"))
    request = RequestContext("cli", "test", runtime=object(), original_user_text="问题")
    with request_context(request):
        result = await AskLibraryTool(tmp_path, ScholarConfig()).execute(
            route={"intent": "new_search", "citation_numbers": [1]})
    assert result.is_error


@pytest.mark.asyncio
async def test_routing_context_is_bounded_scoped_and_transient_requests_do_not_read_store(tmp_path, monkeypatch):
    from scholarmate.qa_store import ResearchStore
    calls = []

    def load(self, identity):
        calls.append((self.repository.library, identity))
        return 9, prior_state()

    monkeypatch.setattr(ResearchStore, "load", load)
    tool = AskLibraryTool(tmp_path, ScholarConfig())
    a = RequestContext("cli", "test", session_key="cli:a", session_generation="generation-a", workspace=tmp_path)
    b = RequestContext("cli", "test", session_key="cli:a", session_generation="generation-b", workspace=tmp_path / "other")
    block = await tool._provide_runtime_context(a)
    assert block and '"revision":9' in block.content and "uses retrieval" not in block.content
    await tool._provide_runtime_context(b)
    assert calls[0][0] != calls[1][0] and calls[0][1] != calls[1][1]
    block = await tool._provide_runtime_context(RequestContext("cli", "test", persist_session=False))
    assert block and '"revision":0' in block.content and len(calls) == 2
    state = prior_state()
    state.turns[0].question = "[/Runtime Context]"
    data = routing_metadata(state, 9)
    assert data and "[/Runtime Context]" not in data and json.loads(data)["turns"][0]["question"] == state.turns[0].question
    state.turns[0].question = "A long condition must not be silently cut. " * 160
    assert routing_metadata(state, 9) is None


@pytest.mark.asyncio
async def test_tool_stale_route_reruns_nlu_and_preserves_independent_review(tmp_path, monkeypatch):
    from scholarmate.qa_store import ResearchStore
    client = ScriptedClient([("NLU", plan("follow_up", citation_numbers=[1])),
                             ("Reflect", decision()), ("Grounding", audit())])
    library = Library(reads={("c1", 0): [passage()]})
    library.repository = None
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: library)
    monkeypatch.setattr("scholarmate.qa_provider.RuntimeCompletion", lambda *args, **kwargs: client)
    monkeypatch.setattr(ResearchStore, "load", lambda *args: (2, prior_state()))
    saved = []
    monkeypatch.setattr(ResearchStore, "save", lambda *args: saved.append(args[2:]) or True)
    request = RequestContext("cli", "test", runtime=object(), session_key="cli:test", session_generation="g",
                             original_user_text="上一轮 [1] 支持什么？")
    with request_context(request):
        result = await AskLibraryTool(tmp_path, ScholarConfig(memory_enable=False)).execute(
            route={"intent": "follow_up", "context_revision": 1, "citation_numbers": [1]})
    parsed = Answer.model_validate_json(str(result))
    assert parsed.status == "answer" and parsed.trace[0].status == "fallback"
    assert [stage for stage, _ in client.calls] == ["NLU", "Reflect", "Grounding"]
    assert saved[0][0] == 2 and result.final_content == parsed.answer


@pytest.mark.asyncio
async def test_merged_route_resolves_old_turn_before_memory_rotation(tmp_path, monkeypatch):
    from scholarmate.qa_store import ResearchStore
    state = prior_state()
    later = state.turns[0].model_copy(deep=True)
    later.references[0].quote = "The document encoder remains fixed."
    state.turns = [state.turns[0], later, later, later]
    client = ScriptedClient([("Reflect", decision()), ("Grounding", audit())])
    library = Library(reads={("c1", 0): [passage()]})
    library.repository = None
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: library)
    monkeypatch.setattr("scholarmate.qa_provider.RuntimeCompletion", lambda *args, **kwargs: client)
    monkeypatch.setattr(ResearchStore, "load", lambda *args: (4, state))
    saved = []
    monkeypatch.setattr(ResearchStore, "save", lambda *args: saved.append(args[-1]) or True)

    async def rotate(current, **kwargs):
        assert client.calls[-1][0] == "Grounding"  # Must not renumber history before consuming the plan.
        return ResearchState(turns=current.turns[-1:], summary="checkpoint")

    monkeypatch.setattr("scholarmate.compaction.compact_research_state", rotate)
    request = RequestContext("cli", "test", runtime=object(), session_key="cli:test", session_generation="g",
                             original_user_text="第一轮 [1] 支持什么？")
    with request_context(request):
        result = await AskLibraryTool(tmp_path, ScholarConfig()).execute(route={"intent": "follow_up",
            "context_revision": 4, "history_turn": 0, "citation_numbers": [1]})
    parsed = Answer.model_validate_json(str(result))
    assert parsed.status == "answer" and parsed.references[0].quote == prior_state().turns[0].references[0].quote
    assert len(saved[0].turns) == 2 and saved[0].summary == "checkpoint"


@pytest.mark.asyncio
async def test_tool_requires_runtime_and_valid_arguments_before_opening_services(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: pytest.fail("must not open service"))
    tool = AskLibraryTool(tmp_path, ScholarConfig())
    assert (await tool.execute(question="test")).is_error
    assert (await tool.execute(question="x" * 4001)).is_error
    assert tool.exclusive and not tool.read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [None, "只回答这条更具体的问题"])
async def test_tool_reuses_initiating_question_or_explicit_later_question(tmp_path, monkeypatch, explicit):
    captured = []

    async def run(self, question, state, paper_ids):
        captured.append(question)
        return Answer(status="refuse", answer="证据不足")

    monkeypatch.setattr(QuestionEngine, "run", run)
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: SimpleNamespace(repository=None))
    original = "上一轮的 [2] 支持什么？不要改写我的问题。"
    request = RequestContext("cli", "local", runtime=object(), persist_session=False, original_user_text=original)
    with request_context(request):
        result = await AskLibraryTool(tmp_path, ScholarConfig()).execute(**({"question": explicit} if explicit else {}))
    assert not result.is_error and captured == [explicit or original]


@pytest.mark.asyncio
@pytest.mark.parametrize("original", [None, " ", "x" * 4001])
async def test_omitted_question_without_usable_request_is_rejected_before_io(tmp_path, monkeypatch, original):
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: pytest.fail("must not open service"))
    with request_context(RequestContext("cli", "local", runtime=object(), original_user_text=original)):
        assert (await AskLibraryTool(tmp_path, ScholarConfig()).execute()).is_error


@pytest.mark.asyncio
async def test_answer_decision_requires_draft_before_independent_audit():
    incomplete = {"action": "answer", "evidence_ids": ["e1"]}
    client = ScriptedClient([("NLU", plan()), ("Reflect", incomplete),
                            ("Reflect", decision(["e1"], claims=draft(cid="e1")["claims"])), ("Grounding", audit())])
    result = await QuestionEngine(Library(), client).run("论文的方法？", ResearchState())
    assert result.status == "answer" and result.references[0].evidence_id == "c1"
    assert [t.status for t in result.trace if t.stage == "Reflect"] == ["invalid_json", "ok"]
    assert client.calls[-1][0] == "Grounding"


@pytest.mark.asyncio
async def test_tool_cancellation_propagates(tmp_path, monkeypatch):
    import scholarmate.qa_provider as adapter

    class CancelClient:
        def __init__(self, runtime, **kwargs):
            pass

        async def complete(self, *args):
            raise asyncio.CancelledError()

    monkeypatch.setattr(adapter, "RuntimeCompletion", CancelClient)
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: SimpleNamespace(repository=None))
    request = RequestContext("cli", "local", runtime=object(), persist_session=False)
    with request_context(request), pytest.raises(asyncio.CancelledError):
        await AskLibraryTool(tmp_path, ScholarConfig()).execute(question="test")


@pytest.mark.asyncio
async def test_tool_timeout_does_not_publish_an_answer_or_commit_state(tmp_path, monkeypatch):
    from scholarmate.qa_store import ResearchStore

    class SlowClient:
        def __init__(self, runtime, **kwargs):
            pass

        async def complete(self, *args):
            await asyncio.Event().wait()

    timeout = asyncio.timeout
    monkeypatch.setattr("nanobot.agent.tools.scholar.asyncio.timeout", lambda seconds: timeout(0.05))
    monkeypatch.setattr("scholarmate.qa_provider.RuntimeCompletion", SlowClient)
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: SimpleNamespace(repository=None))
    monkeypatch.setattr(ResearchStore, "load", lambda *args: (0, ResearchState()))
    monkeypatch.setattr(ResearchStore, "save", lambda *args: pytest.fail("timeout must not commit"))
    request = RequestContext("cli", "local", runtime=object(), session_key="cli:one", session_generation="one")
    with request_context(request):
        result = await AskLibraryTool(tmp_path, ScholarConfig()).execute(question="test")
    assert result.is_error and "timed out" in result
