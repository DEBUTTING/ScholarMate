"""Opt-in paired evaluation with real BGE/Qdrant/PostgreSQL and remote Reranker.

Fixed evidence labels are loaded before calls. No chat model generates queries or
grades relevance. The same live search method executes both arms after warm-up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate import reranking
from scholarmate.service import ScholarService


def metrics(ids: list[str], gold: set[str]) -> dict[str, float]:
    gains = [int(identity in gold) for identity in ids[:5]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(gold))))
    return {
        "hit_at_1": float(bool(gains and gains[0])),
        "recall_at_4": len(set(ids[:4]) & gold) / len(gold),
        "recall_at_5": len(set(ids[:5]) & gold) / len(gold),
        "all_evidence_at_5": float(gold <= set(ids[:5])),
        "mrr_at_5": next((1 / (i + 1) for i, gain in enumerate(gains) if gain), 0.),
        "ndcg_at_5": sum(gain / math.log2(i + 2) for i, gain in enumerate(gains)) / ideal,
    }


def latency(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * .95
    lo, hi = math.floor(pos), math.ceil(pos)
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "p95_ms": ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)}


def main(args):
    settings = ScholarConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    if not settings.reranker_model or not settings.reranker_preset:
        raise ValueError("Configure a remote reranker before running this paid evaluation")
    raw_labels = args.questions.read_bytes()
    questions = json.loads(raw_labels)["questions"]
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output = args.output / stamp
    output.mkdir(parents=True)
    (output / "questions.json").write_bytes(raw_labels)
    off = settings.model_copy(update={"reranker_model": None, "reranker_preset": None})
    svc = ScholarService(args.workspace, settings)
    rows = []
    candidates, rerank_times = [], []
    original_search, original_rerank = svc.index.search, reranking.remote_scores

    def record_search(*values, **kwargs):
        hits, fallback = original_search(*values, **kwargs)
        candidates[:] = list(dict.fromkeys(hit["entity"]["parent_id"] for hit in hits))
        return hits, fallback

    def record_rerank(*values, **kwargs):
        started = time.perf_counter()
        try:
            return original_rerank(*values, **kwargs)
        finally:
            rerank_times.append((time.perf_counter() - started) * 1000)

    svc.index.search = record_search
    reranking.remote_scores = record_rerank
    try:
        generations = svc.repository.active_generations(svc.fingerprint)
        with svc.repository.connect() as db:
            corpus = db.execute("SELECT id,data,generation FROM scholar_parents WHERE library=%s AND generation=ANY(%s)",
                                (svc.library, generations)).fetchall()
        corpus_ids = {row["id"] for row in corpus}
        for q in questions:
            if not q["gold_parent_ids"] or not set(q["gold_parent_ids"]) <= corpus_ids:
                raise ValueError(f"Gold evidence is missing or stale: {q['id']}")
        (output / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        warm = time.perf_counter()
        svc.search(questions[0]["question"], sparse_query=questions[0]["sparse_query"], top_k=5,
                   paper_ids=questions[0]["paper_ids"])
        metadata = {"started": stamp, "labels_sha256": hashlib.sha256(raw_labels).hexdigest(),
            "embedding_model": settings.embedding_model, "embedding_revision": settings.embedding_revision,
            "reranker_model": settings.reranker_model, "candidate_k": settings.candidate_k,
            "parent_count": len(corpus), "generations": generations, "index_fingerprint": svc.fingerprint,
            "warmup_seconds": time.perf_counter() - warm, "repeats": args.repeats,
            "method": "alternating paired full service.search calls; warm-up excluded"}
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for repeat in range(args.repeats):
            for index, q in enumerate(questions):
                pair = []
                for arm in (["off", "on"] if (index + repeat) % 2 == 0 else ["on", "off"]):
                    svc.config = settings if arm == "on" else off
                    rerank_times.clear()
                    started = time.perf_counter()
                    result = svc.search(q["question"], sparse_query=q["sparse_query"], top_k=5, paper_ids=q["paper_ids"])
                    elapsed = (time.perf_counter() - started) * 1000
                    ids = [r["id"] for r in result["results"]]
                    row = {"question_id": q["id"], "repeat": repeat, "arm": arm, "elapsed_ms": elapsed,
                        "rerank_ms": sum(rerank_times), "candidate_ids": candidates.copy(), "ids": ids,
                        "scores": [r.get("rerank_score") for r in result["results"]],
                        "degradations": result["degradations"], "metrics": metrics(ids, set(q["gold_parent_ids"]))}
                    rows.append(row)
                    pair.append(row)
                    with (output / "runs.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps({"repeat": repeat, "question": q["id"],
                    "ms": {r["arm"]: round(r["elapsed_ms"], 1) for r in pair},
                    "same_candidates": pair[0]["candidate_ids"] == pair[1]["candidate_ids"]}), flush=True)
        summary = {}
        for arm in ("off", "on"):
            selected = [r for r in rows if r["arm"] == arm]
            summary[arm] = {"latency": latency([r["elapsed_ms"] for r in selected]),
                "metrics": {key: statistics.mean(r["metrics"][key] for r in selected) for key in selected[0]["metrics"]},
                "degraded_calls": sum(bool(r["degradations"]) for r in selected),
                "calls": len(selected)}
        summary["paired_added_latency"] = latency([next(r["elapsed_ms"] for r in rows if r["repeat"] == repeat and r["question_id"] == q["id"] and r["arm"] == "on")
            - next(r["elapsed_ms"] for r in rows if r["repeat"] == repeat and r["question_id"] == q["id"] and r["arm"] == "off")
            for repeat in range(args.repeats) for q in questions])
        summary["remote_rerank_latency"] = latency([r["rerank_ms"] for r in rows if r["arm"] == "on"])
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(output), "summary": summary}), flush=True)
    finally:
        reranking.remote_scores = original_rerank
        svc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("scholar.local.json"))
    parser.add_argument("--workspace", type=Path, default=Path("scholar-workspace/live-e2e/workspace"))
    parser.add_argument("--questions", type=Path, default=Path("tests/fixtures/scholar_rerank_questions.json"))
    parser.add_argument("--output", type=Path, default=Path("scholar-workspace/rerank-eval"))
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    main(parser.parse_args())
