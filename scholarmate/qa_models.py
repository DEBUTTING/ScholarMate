"""Validated model/DB boundaries for PaperAgent's question/evidence contracts."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class QuestionPlan(Contract):
    intent: Literal["new_search", "follow_up", "clarify"]
    standalone_query: str = Field(min_length=1, max_length=4000)
    sparse_query_en: str = Field(default="", max_length=4000)
    paper_ids: list[str] = Field(default_factory=list, max_length=4)
    prior_evidence_ids: list[str] = Field(default_factory=list, max_length=4)
    citation_numbers: list[int] = Field(default_factory=list, max_length=4)
    citation_turn: int | None = Field(default=None, ge=0, le=3)
    clarification: str = Field(default="", max_length=500)


class EvidenceDecision(Contract):
    action: Literal["answer", "partial_answer", "refuse", "search", "read"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    missing_information: str = Field(default="", max_length=1000, description="Nonempty evidence gap required for search or read.")
    query: str = Field(default="", max_length=4000, description="Nonempty retrieval query required when action is search.")
    sparse_query_en: str = Field(default="", max_length=4000)
    read_id: str = Field(default="", description="Exact passage id required when action is read; not a paper id.")

    @model_validator(mode="after")
    def validate_retrieval_request(self):
        if self.action in {"search", "read"}:
            if not self.missing_information.strip():
                raise ValueError("search/read requires nonempty missing_information describing the evidence gap")
            if self.action == "search" and not self.query.strip():
                raise ValueError("search requires a nonempty query")
            if self.action == "read" and not self.read_id.strip():
                raise ValueError("read requires read_id copied from a supplied passage id")
        return self


class Citation(Contract):
    paper_id: str
    evidence_id: str
    quote: str = Field(min_length=8, max_length=2000)


class Claim(Contract):
    text: str = Field(min_length=1, max_length=1500)
    citations: list[Citation] = Field(min_length=1, max_length=4)


class Draft(Contract):
    claims: list[Claim] = Field(min_length=1, max_length=8)


class EvidenceAnswer(EvidenceDecision):
    """One evidence read produces either a retrieval action or an auditable draft."""

    claims: list[Claim] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_answer(self):
        answering = self.action in {"answer", "partial_answer"}
        if answering != bool(self.claims):
            raise ValueError("answer/partial_answer requires nonempty claims; search/read/refuse must omit claims")
        return self


class ClaimAudit(Contract):
    index: int = Field(ge=0)
    supported: bool
    reason: str = Field(max_length=500)


class Grounding(Contract):
    claims: list[ClaimAudit] = Field(max_length=8)


class Reference(Contract):
    number: int
    paper_id: str
    evidence_id: str
    title: str
    page: int
    source: str
    quote: str


class ResearchTurn(Contract):
    question: str
    standalone_query: str
    answer: str
    references: list[Reference] = Field(default_factory=list)


class ResearchState(Contract):
    turns: list[ResearchTurn] = Field(default_factory=list, max_length=4)
    summary: str = ""
    summary_references: list[Reference] = Field(default_factory=list, max_length=8)


def routing_context(state: ResearchState) -> dict[str, Any]:
    """Model boundary: keep reference identities without repeating original quotes."""
    context = state.model_dump(exclude={
        "turns": {"__all__": {"references": {"__all__": {"quote", "source"}}}},
        "summary_references": {"__all__": {"quote", "source"}},
    })
    for turn in context["turns"]:
        # Exact quotes/URLs are stored in references, not needed for resolving referents.
        turn["answer"] = turn["answer"].split("\n\n参考文献\n", 1)[0]
    return context


class StageTrace(Contract):
    stage: str
    elapsed_ms: int
    status: str = "ok"
    detail: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class Answer(Contract):
    status: Literal["answer", "partial_answer", "refuse", "clarify", "error"]
    answer: str
    standalone_query: str = ""
    references: list[Reference] = Field(default_factory=list)
    trace: list[StageTrace] = Field(default_factory=list)
    # A citation match is deterministic; entailment remains a model judgement.
    validation: str = "not_answered"
