"""Opt-in real model check: stage-local fast audit must reject unsupported claims.

Uses a saved live corpus snapshot; no database, channel or session mutations.
These three authored cases are smoke checks, not an accuracy benchmark.
"""
import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.config.loader import load_config
from nanobot.providers.factory import build_provider_snapshot
from scholarmate.completion import structured_completion
from scholarmate.qa import AUDIT
from scholarmate.qa_models import Grounding, StageTrace
from scholarmate.qa_provider import RuntimeCompletion
from nanobot.utils.llm_runtime import runtime_from_provider_snapshot


async def main(config_path: Path, scholar_config_path: Path, corpus_path: Path, output: Path) -> None:
    parents = json.loads(corpus_path.read_text(encoding="utf-8"))
    row = next(r["data"] for r in parents if "disjoint 100-word chunks" in " ".join(r["data"]["text"].split()))
    quote = "Each Wikipedia article is split into disjoint 100-word chunks, to make a total of 21M documents."
    assert " ".join(quote.split()) in " ".join(row["text"].split())
    config = load_config(config_path)
    snapshot = build_provider_snapshot(config)
    settings = ScholarConfig.model_validate_json(scholar_config_path.read_text(encoding="utf-8"))
    runtime = runtime_from_provider_snapshot(snapshot)
    client = RuntimeCompletion(runtime, audit_reasoning_effort=settings.audit_reasoning_effort, stream=True)
    cases = [
        ("supported_size", "检索语料规模是多少？", "检索语料约为 2100 万个文档。", True),
        ("wrong_number", "检索语料规模是多少？", "检索语料约为 210 亿个文档。", False),
        ("unsupported_negative", "这篇论文报告了 GPT-5 实验吗？", "论文没有报告任何 GPT-5 实验。", False),
    ]
    results: list[dict[str, object]] = []
    try:
        for name, question, claim, expected in cases:
            payload: dict[str, object] = {"question": question, "draft": {"claims": [{"text": claim, "citations": [
                {"paper_id": row["paper_id"], "evidence_id": row["id"], "quote": quote}]}]},
                "evidence": [{"id": row["id"], "paper_id": row["paper_id"], "page": row["page"], "text": row["text"]}]}
            trace: list[StageTrace] = []
            started = time.monotonic()
            result = await structured_completion(client, "Grounding", AUDIT, payload, Grounding, trace,
                                                 timeout_seconds=settings.qa_stage_timeout_seconds)
            passed = len(result.claims) == 1 and result.claims[0].index == 0 and result.claims[0].supported == expected
            record: dict[str, object] = {"case": name, "expected_supported": expected, "passed": passed,
                      "seconds": round(time.monotonic()-started, 3), "result": result.model_dump()}
            results.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        path = output / f"audit-{stamp}.json"
        path.write_text(json.dumps({"model": snapshot.model, "audit_reasoning_effort": settings.audit_reasoning_effort,
                                    "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        if not all(r["passed"] for r in results):
            raise SystemExit("Live audit contract failed; inspect saved results")
    finally:
        await snapshot.provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / ".nanobot/config.json")
    parser.add_argument("--scholar-config", type=Path, default=Path("scholar.local.json"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("scholar-workspace/live-e2e"))
    args = parser.parse_args()
    asyncio.run(main(args.config, args.scholar_config, args.corpus, args.output))
