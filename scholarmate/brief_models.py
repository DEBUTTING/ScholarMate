"""Typed subscription, frozen briefing and discovery contracts."""
import re
import unicodedata
from typing import Literal

from pydantic import Field

from scholarmate.models import digest
from scholarmate.qa_models import Contract

EXECUTOR = "scholar_briefing"


class Subscription(Contract):
    id: str
    job_id: str = ""
    scope: str
    workspace: str
    channel: str
    chat_id: str
    session_key: str
    session_generation: str
    time: str
    timezone: str
    enabled: bool = True


class DiscoveryPlan(Contract):
    queries: list[str] = Field(default_factory=list, max_length=2)


class BriefClaim(Contract):
    paper_id: str
    summary: str = Field(min_length=1, max_length=300)
    reason: str = Field(min_length=1, max_length=160)
    quote: str = Field(min_length=12, max_length=800)


class BriefDraft(Contract):
    items: list[BriefClaim] = Field(default_factory=list, max_length=5)


class BriefItem(BriefClaim):
    title: str
    source: str
    published: str


class BriefRun(Contract):
    id: str
    subscription_id: str
    day: str
    status: Literal["building", "prepared", "queued", "sent", "unknown", "failed", "empty", "error", "expired"]
    token: str = ""
    content: str = ""
    delivery_id: str | None = None
    error: str | None = None
    created: float


def title_key(title: str) -> str:
    return digest(re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold()))


def render_brief(day: str, items: list[BriefItem]) -> str:
    lines = [f"ScholarMate 论文简报 · {day}", "基于 arXiv 标题与摘要整理，未经全文核验。"]
    for i, item in enumerate(items, 1):
        lines.append(f"{i}. {item.title}\n要点：{item.summary}\n与你相关：{item.reason}\n"
                     f"提交：{item.published[:10]}\n{item.source}")
    return "\n\n".join(lines)
