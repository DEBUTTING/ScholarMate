"""Shared PaperAgent-style structured output and bounded format repair."""
import asyncio
import json
from time import perf_counter
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from scholarmate.qa_models import StageTrace

T = TypeVar("T", bound=BaseModel)


class CompletionError(RuntimeError):
    """Safe failure classification; never contains provider response bodies or credentials."""

    def __init__(self, reason: str):
        super().__init__(f"incomplete model response ({reason})")
        self.reason = reason


class CompletionClient(Protocol):
    async def complete(self, stage: str, instruction: str, payload: str) -> str: ...


async def structured_completion(client: CompletionClient, stage: str, instruction: str,
                                payload: dict[str, object], schema: type[T], trace: list[StageTrace],
                                *, timeout_seconds: float | None = None) -> T:
    started = perf_counter()
    try:
        async with asyncio.timeout(timeout_seconds):
            return await _complete_and_repair(client, stage, instruction, payload, schema, trace)
    except TimeoutError as error:
        trace.append(StageTrace(stage=stage, elapsed_ms=int((perf_counter()-started)*1000),
                                status="error", detail="stage_timeout"))
        raise CompletionError("stage_timeout") from error


async def _complete_and_repair(client: CompletionClient, stage: str, instruction: str,
                               payload: dict[str, object], schema: type[T], trace: list[StageTrace]) -> T:
    error = ""
    for _ in range(2):
        started = perf_counter()
        try:
            raw = await client.complete(stage, instruction + "\nReturn only JSON matching: "
                                       + json.dumps(schema.model_json_schema()),
                                       json.dumps({**payload, "format_error": error}, ensure_ascii=False))
        except Exception as failure:
            trace.append(StageTrace(stage=stage, elapsed_ms=int((perf_counter()-started)*1000), status="error",
                                    detail=failure.reason if isinstance(failure, CompletionError) else type(failure).__name__))
            raise
        try:
            text = raw.strip()
            if text.startswith("```") and text.endswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            value = schema.model_validate_json(text)
        except (ValidationError, ValueError) as invalid:
            issues = [{"path": [str(p)[:64] for p in issue["loc"]], "type": issue["type"], "message": issue["msg"][:200]}
                      for issue in invalid.errors(include_input=False, include_url=False)[:4]] if isinstance(invalid, ValidationError) else []
            error = "Regenerate a complete JSON object. Fix these validation errors: " + json.dumps(issues, ensure_ascii=False)
            trace.append(StageTrace(stage=stage, elapsed_ms=int((perf_counter()-started)*1000), status="invalid_json"))
        else:
            trace.append(StageTrace(stage=stage, elapsed_ms=int((perf_counter()-started)*1000)))
            return value
    raise ValueError(f"{stage}: invalid structured output")
