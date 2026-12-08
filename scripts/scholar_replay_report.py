"""Compare fixed-history live replay logs, retaining failed samples in latency statistics."""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scholarmate.citations import normalized


def read_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(path, corpus, target):
    events = read_events(path)
    manifest = next(e for e in events if e["kind"] == "replay_manifest")
    grouped = defaultdict(list)
    for event in events:
        if event["step"].startswith(manifest["label"] + "_r"):
            grouped[event["step"]].append(event)
    samples = []
    for step, rows in grouped.items():
        end = next((r for r in rows if r["kind"] in {"turn_end", "turn_error"}), None)
        if end is None:
            raise ValueError(f"Incomplete sample: {step}")
        tool_results = [r for r in rows if r["kind"] in {"tool_result", "tool_error"}
                        and r.get("tool") == "ask_library" and isinstance(r.get("result"), dict)]
        result = tool_results[-1]["result"] if tool_results else {}
        references = result.get("references", [])
        exact_sources = bool(references) and all(
            r["evidence_id"] in corpus
            and r["paper_id"] == corpus[r["evidence_id"]]["paper_id"]
            and r["page"] == corpus[r["evidence_id"]]["page"]
            and normalized(r["quote"]) in normalized(corpus[r["evidence_id"]]["text"])
            for r in references)
        case = step.rsplit("_qa_", 1)[1]
        focused = case != "3" or (len(references) == 1 and references[0] == target)
        delivered = end.get("content") == result.get("answer") and "answer" in result
        audited = (result.get("status") == "answer" and not end.get("domain_error", True)
                   and result.get("validation") == "exact_quotes_and_model_support_audit"
                   and exact_sources and delivered)
        passed = audited and focused
        calls = [r for r in rows if r["kind"] == "model_call"]
        stage_times = defaultdict(float)
        stage_counts = Counter()
        for trace in result.get("trace", []):
            stage_times[trace["stage"]] += trace["elapsed_ms"] / 1000
            stage_counts[trace["stage"]] += 1
        first_input = next((i for i, r in enumerate(rows) if r["kind"] == "structured_input"), len(rows))
        routing_calls = [r for r in rows[:first_input] if r["kind"] == "model_call"]
        samples.append({"step": step, "case": case, "seconds": end["seconds"], "passed": passed,
                        "audited_answer": audited,
                        "status": result.get("status", "error"), "references": len(references),
                        "exact_sources": exact_sources, "focused_original": focused, "verbatim_delivery": delivered,
                        "stage_seconds": dict(stage_times), "stage_counts": dict(stage_counts),
                        "model_requests": len(calls),
                        "outer_routing_seconds": round(sum(r["duration_ms"] for r in routing_calls) / 1000, 3),
                        "understanding_seconds": round(sum(r["duration_ms"] for r in routing_calls) / 1000
                                                       + stage_times.get("NLU", 0), 3),
                        "merged_nlu": any(t["stage"] == "NLU" and t["status"] == "merged"
                                          for t in result.get("trace", [])),
                        "native_nlu_requests": sum(r["kind"] == "structured_input" and r.get("stage") == "NLU"
                                                   for r in rows),
                        "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in calls),
                        "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in calls),
                        "structured_input_chars": sum(r["instruction_chars"] + r["payload_chars"] for r in rows
                                                      if r["kind"] == "structured_input"),
                        "failure_details": [t for t in result.get("trace", []) if t["status"] in {"error", "rejected"}]})
    if len(samples) != manifest["repeats"] * 3:
        raise ValueError("Replay log does not contain all planned attempts")

    def aggregate(selected):
        times = [r["seconds"] for r in selected]
        successful = [r["seconds"] for r in selected if r["passed"]]
        return {"attempts": len(selected), "passed": len(successful),
                "audited_answers": sum(r["audited_answer"] for r in selected),
                "mean_seconds_all": round(statistics.mean(times), 2),
                "median_seconds_all": round(statistics.median(times), 2), "max_seconds_all": max(times),
                "mean_seconds_success": round(statistics.mean(successful), 2) if successful else None,
                "median_requests": statistics.median(r["model_requests"] for r in selected),
                "median_routing_seconds": statistics.median(r["outer_routing_seconds"] for r in selected),
                "median_understanding_seconds": statistics.median(r["understanding_seconds"] for r in selected),
                "merged_nlu_turns": sum(r["merged_nlu"] for r in selected),
                "native_nlu_requests": sum(r["native_nlu_requests"] for r in selected),
                "median_structured_input_chars": statistics.median(r["structured_input_chars"] for r in selected)}

    return {"log": str(path), "manifest": manifest, "overall": aggregate(samples),
            "by_case": {case: aggregate([r for r in samples if r["case"] == case]) for case in ("1", "2", "3")},
            "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = {r["data"]["id"]: r["data"] for r in json.loads(args.corpus.read_text(encoding="utf-8"))}
    seed = next(r["result"] for r in read_events(args.seed) if r["kind"] == "tool_result" and r["step"] == "qa_2")
    report = {"baseline": summarize(args.baseline, corpus, seed["references"][0]),
              "candidate": summarize(args.candidate, corpus, seed["references"][0])}
    if report["baseline"]["manifest"]["questions"] != report["candidate"]["manifest"]["questions"]:
        raise ValueError("Cannot compare different question sets")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {"overall": v["overall"], "by_case": v["by_case"]} for k, v in report.items()},
                     ensure_ascii=False, indent=2))
