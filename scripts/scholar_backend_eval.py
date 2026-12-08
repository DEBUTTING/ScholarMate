"""Paired Milvus/Qdrant evaluation on existing, fixed parent-evidence labels.

Queries share cached real embeddings. Timings cover index search + PostgreSQL
parent assembly, excluding model loading, embedding and remote reranking.
"""
import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.service import ScholarService
from scripts.scholar_legacy_milvus import VectorIndex as LegacyIndex
from scripts.scholar_rerank_eval import latency, metrics


def main(args):
    settings = ScholarConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    settings.reranker_model = settings.reranker_preset = None
    raw = args.questions.read_bytes()
    questions = json.loads(raw)["questions"]
    if (args.output / "runs.jsonl").exists():
        raise ValueError("Choose a fresh output directory; do not append a new run to previous samples")
    svc = ScholarService(args.workspace, settings)
    target = svc.index
    source = LegacyIndex(settings, svc.library, args.source_url, os.environ.get("SCHOLAR_MILVUS_TOKEN", ""))
    source.signature = target.signature
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        generations = svc.repository.active_generations(svc.fingerprint, None, target.signature)
        gold = set().union(*(set(q["gold_parent_ids"]) for q in questions))
        if not gold <= set(svc.repository.parents(list(gold), generations)):
            raise ValueError("Gold parent IDs missing from migrated active corpus")
        vectors = svc.embedder.encode([q["question"] for q in questions])
        cache = {q["question"]: v for q, v in zip(questions, vectors, strict=True)}
        svc.embedder = SimpleNamespace(encode=lambda texts: [cache[t] for t in texts])
        methods = {}
        for name, index in (("milvus", source), ("qdrant", target)):
            methods[name + "_hybrid"] = index.search
            methods[name + "_dense"] = lambda q, v, g, k, index=index: (index.dense_search(v, g, k), None)
        # The service only needs signature/search here; both arms keep the same PG
        # parent assembly, parent deduplication and paper filters.
        def execute(arm, question):
            svc.index = SimpleNamespace(signature=target.signature, search=methods[arm])
            return svc.search(question["question"], sparse_query=question["sparse_query"],
                              paper_ids=question["paper_ids"], top_k=5)
        for arm in methods:
            execute(arm, questions[0])
        for repeat in range(args.repeats):
            for i, question in enumerate(questions):
                arms = list(methods)
                if (repeat + i) % 2:
                    arms.reverse()
                for arm in arms:
                    started = time.perf_counter()
                    try:
                        result = execute(arm, question)
                        ids = [p["id"] for p in result["results"]]
                        row = {"repeat": repeat, "question": question["id"], "arm": arm,
                            "ms": (time.perf_counter() - started) * 1000, "ids": ids,
                            "degradations": result["degradations"], "metrics": metrics(ids, set(question["gold_parent_ids"]))}
                    except Exception as error:
                        row = {"repeat": repeat, "question": question["id"], "arm": arm,
                               "ms": (time.perf_counter() - started) * 1000, "error": type(error).__name__}
                    rows.append(row)
                    with (args.output / "runs.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                print(f"repeat={repeat + 1} query={question['id']}", flush=True)
        summary = {}
        for arm in methods:
            selected = [r for r in rows if r["arm"] == arm]
            passed = [r for r in selected if "error" not in r]
            summary[arm] = {"runs": len(selected), "errors": len(selected) - len(passed),
                "degraded": sum(bool(r["degradations"]) for r in passed),
                "latency": latency([r["ms"] for r in selected]),
                "metrics": {key: statistics.mean(r["metrics"][key] for r in passed) for key in passed[0]["metrics"]} if passed else {}}
        document = {"labels_sha256": hashlib.sha256(raw).hexdigest(), "embedding_model": settings.embedding_model,
            "embedding_revision": settings.embedding_revision, "index_signature": target.signature,
            "generations": generations, "queries": len(questions), "repeats": args.repeats,
            "timing": "warm index + SQL parents; embeddings shared/cached, rerank disabled", "results": summary}
        (args.output / "summary.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        svc.index = target
        svc.close()
        source.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("scholar.local.json"))
    parser.add_argument("--workspace", type=Path, default=Path("scholar-workspace/live-e2e/workspace"))
    parser.add_argument("--questions", type=Path, default=Path("tests/fixtures/scholar_rerank_questions.json"))
    parser.add_argument("--source-url", default="http://127.0.0.1:19530")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("scholar-workspace/qdrant-migration/backend-eval"))
    main(parser.parse_args())
