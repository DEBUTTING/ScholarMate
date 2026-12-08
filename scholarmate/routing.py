"""Compact agent routing input, resolved against server-owned research history."""
from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import Field, model_validator

from scholarmate.qa_models import Contract, QuestionPlan, ResearchState


class AgentRoute(Contract):
    intent: Literal["new_search", "follow_up", "clarify"]
    standalone_query: str = Field(default="", max_length=4000,
        description="Resolve topical pronouns, preserving the user's scope. Omit for numbered citation follow-ups.")
    sparse_query_en: str = Field(default="", max_length=4000,
        description="English retrieval terms for a new or topical question; omit for numbered citations.")
    context_revision: int | None = Field(default=None, ge=0,
        description="Copy revision from scholar_routing metadata for follow_up.")
    history_turn: int | None = Field(default=None, ge=0, le=3,
        description="Index in scholar_routing.turns; omitted means latest research turn, not latest chat message.")
    citation_numbers: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list, max_length=4,
        description="Only specific OLD citations requested by the user; not a request to provide new citations.")
    clarification: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def check_history_selection(self):
        if self.intent != "follow_up" and (self.citation_numbers or self.history_turn is not None):
            raise ValueError("Only follow_up can select historical turns or citation numbers")
        return self


def routing_metadata(state: ResearchState, revision: int) -> str | None:
    """No quotes, answers, hashes or instructions duplicated into the outer prompt."""
    data = {"revision": revision, "turns": [
        {"index": index, "question": turn.question, "topic": turn.standalone_query,
         "citations": [{"number": ref.number, "title": ref.title} for ref in turn.references]}
        for index, turn in enumerate(state.turns)]}
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("[Runtime Context", "\\u005bRuntime Context").replace(
        "[/Runtime Context", "\\u005b/Runtime Context")
    # Do not expose a partial set of citation numbers as if it were the full history.
    return encoded if len(encoded) <= 6000 else None


def resolve_agent_route(route: AgentRoute, question: str, state: ResearchState, revision: int) -> QuestionPlan | None:
    """None means the native NLU must resolve missing/stale history, never guess IDs."""
    explicit_numbers = {int(n) for n in re.findall(r"\[(\d{1,3})\]", question)}
    if state.turns and explicit_numbers and explicit_numbers != set(route.citation_numbers):
        return None  # A route cannot silently turn an explicit numbered question into a broad search.
    query = route.standalone_query.strip() or question
    if route.intent != "follow_up":
        return QuestionPlan(intent=route.intent, standalone_query=query,
                            sparse_query_en=route.sparse_query_en, clarification=route.clarification)
    if route.context_revision != revision:
        return None
    index = route.history_turn if route.history_turn is not None else len(state.turns) - 1
    if not 0 <= index < len(state.turns) or not state.turns[index].references:
        return QuestionPlan(intent="clarify", standalone_query=question,
                            clarification="请说明你指的是哪一轮回答中的论文或引文。")
    if route.citation_numbers:
        return QuestionPlan(intent="follow_up", standalone_query=question,
                            citation_turn=index, citation_numbers=route.citation_numbers)
    if not route.standalone_query.strip():
        return None
    references = state.turns[index].references
    papers = list(dict.fromkeys(r.paper_id for r in references))
    passages = list(dict.fromkeys(r.evidence_id for r in references))
    if len(papers) > 4 or len(passages) > 4:
        return None  # Let existing NLU choose relevant references without truncating a comparison.
    return QuestionPlan(intent="follow_up", standalone_query=query, sparse_query_en=route.sparse_query_en,
                        paper_ids=papers, prior_evidence_ids=passages)
