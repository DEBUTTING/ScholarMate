"""Adapted from PaperAgent pipeline/citations.py and stages.validate_citations.

Keep paper/evidence pair validation and ordered reference rendering. Structured
claims additionally require an exact quote before the separate support audit.
"""
import re

from scholarmate.models import ParentEvidence
from scholarmate.qa_models import Draft, Reference


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def restore_wrapped_quote(quote: str, source: str) -> str | None:
    """Resolve PDF line-end hyphenation, returning the original span, never a fuzzy match."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    cursor = 0
    for match in re.finditer(r"(?<=[A-Za-z])-\r?\n[ \t]*(?=[a-z])|\s+", source):
        chars.extend(source[cursor:match.start()])
        starts.extend(range(cursor, match.start()))
        ends.extend(range(cursor + 1, match.start() + 1))
        if not match.group().startswith("-"):
            chars.append(" ")
            starts.append(match.start())
            ends.append(match.end())
        cursor = match.end()
    chars.extend(source[cursor:])
    starts.extend(range(cursor, len(source)))
    ends.extend(range(cursor + 1, len(source) + 1))
    target = normalized(quote)
    offset = "".join(chars).find(target)
    if offset < 0 or not target:
        return None
    span = source[starts[offset]:ends[offset + len(target) - 1]]
    return span if len(span) <= 2000 else None


def validate_citations(draft: Draft, evidence: dict[str, ParentEvidence]) -> list[str]:
    errors: list[str] = []
    for i, claim in enumerate(draft.claims):
        # Citation labels belong to the renderer, never to model prose.
        if re.search(r"\[[^\]]+\]", claim.text):
            errors.append(f"claim {i}: remove manually generated citation labels")
        for citation in claim.citations:
            passage = evidence.get(citation.evidence_id)
            if passage is None or passage["paper_id"] != citation.paper_id:
                errors.append(f"claim {i}: unknown paper/evidence pair")
            elif normalized(citation.quote) not in normalized(passage["text"]):
                restored = restore_wrapped_quote(citation.quote, passage["text"])
                if restored is None:
                    errors.append(f"claim {i}: quote is not a verbatim passage span")
                else:
                    citation.quote = restored  # audit and display the actual source, not the model's reconstruction
    return errors


def format_references(draft: Draft, evidence: dict[str, ParentEvidence]) -> tuple[str, list[Reference]]:
    """Render only after validate_citations AND grounding audit have passed."""
    references: dict[tuple[str, str, str], Reference] = {}
    lines: list[str] = []
    for claim in draft.claims:
        labels: list[str] = []
        for citation in claim.citations:
            # A parent can support several claims through different spans. Keep each
            # span addressable instead of silently retaining only the first quote.
            pair = (citation.paper_id, citation.evidence_id, normalized(citation.quote))
            if pair not in references:
                row = evidence[citation.evidence_id]
                references[pair] = Reference(
                    number=len(references) + 1, paper_id=row["paper_id"], evidence_id=row["id"],
                    title=row["paper"]["title"], page=row["page"], source=row["paper"]["source"],
                    quote=citation.quote,
                )
            label = f"[{references[pair].number}]"
            if label not in labels:
                labels.append(label)
        lines.append(claim.text + " " + "".join(labels))
    refs = list(references.values())
    footer = [f"[{r.number}] {r.title}，第 {r.page} 页\n原文：{normalized(r.quote)}\n来源：{r.source}" for r in refs]
    return "\n\n".join(lines) + "\n\n参考文献\n" + "\n".join(footer), refs
