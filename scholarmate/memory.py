"""Structured research memory beside nanobot's MemoryStore, with bounded events.

Explicit user changes are visible immediately. Dream folds the pending events
into canonical records and removes expired/closed entries. Model-generated paper
conclusions and ordinary conversation summaries never become user preferences.
"""
from __future__ import annotations

import json
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import Field

from nanobot.agent.tools.context import RequestContext
from scholarmate.models import digest
from scholarmate.qa_models import Contract
from nanobot.utils.helpers import atomic_write_lines

CONTENT_PATH = "memory/scholar/RESEARCH.json"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def memory_scope(workspace: Path, request: RequestContext) -> str:
    # Local CLI/WebUI are one personal owner; external channels require their
    # trusted sender identity (or stable private chat ID), never an LLM argument.
    principal = request.sender_id or ("local" if request.channel in {"cli", "websocket"} else request.chat_id)
    return digest(json.dumps([str(workspace.resolve()), request.channel, principal], ensure_ascii=False))


class MemoryChange(Contract):
    action: Literal["preference", "task", "status", "forget"]
    key: str = Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")
    value: str = Field(default="", max_length=500)
    source_quote: str = Field(min_length=1, max_length=1000)
    status: Literal["active", "blocked", "done", "cancelled"] = "active"
    expires_at: str | None = None


class MemoryRecord(Contract):
    scope: str
    key: str
    kind: Literal["preference", "task"]
    value: str
    status: Literal["active", "blocked", "done", "cancelled"]
    updated_at: str
    expires_at: str | None = None
    source_quote: str
    source_session: str


class MemoryEvent(Contract):
    sequence: int
    scope: str
    key: str
    record: MemoryRecord | None


class MemoryDocument(Contract):
    version: Literal[1] = 1
    revision: int = 0
    consolidated_through: int = 0
    records: list[MemoryRecord] = Field(default_factory=list, max_length=200)
    pending: list[MemoryEvent] = Field(default_factory=list, max_length=100)


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Expiry must include a timezone, e.g. 2027-01-01T00:00:00+08:00")
    return parsed


def effective(document: MemoryDocument) -> dict[tuple[str, str], MemoryRecord]:
    records = {(r.scope, r.key): r for r in document.records}
    for event in document.pending:
        identity = (event.scope, event.key)
        if event.record is None:
            records.pop(identity, None)
        else:
            records[identity] = event.record
    return records


def expired(record: MemoryRecord, now: datetime) -> bool:
    if record.expires_at and parse_time(record.expires_at) <= now:
        return True
    return record.status in {"done", "cancelled"} and parse_time(record.updated_at) <= now - timedelta(days=30)


class ResearchMemory:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    def _path(self) -> Path:
        path = (self.workspace / CONTENT_PATH).resolve()
        if not path.is_relative_to(self.workspace):
            raise ValueError("Research memory path escapes its workspace")
        return path

    def _read(self) -> MemoryDocument:
        path = self._path()
        if not path.exists():
            return MemoryDocument()
        text = path.read_text(encoding="utf-8")
        # GitStore.init creates an empty tracked file before its first update.
        return MemoryDocument.model_validate_json(text) if text.strip() else MemoryDocument()

    def _write(self, document: MemoryDocument) -> None:
        atomic_write_lines(self._path(), [document.model_dump_json() + "\n"])

    def _lock(self) -> FileLock:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(".lock")
        if lock_path.is_symlink():
            raise ValueError("Research memory lock cannot be a symlink")
        return FileLock(str(lock_path), timeout=5)

    def read(self, scope: str, *, now: datetime | None = None) -> dict[str, object]:
        now = now or utcnow()
        with self._lock():
            document = self._read()
        records = [r for r in effective(document).values() if r.scope == scope and not expired(r, now)]
        return {"revision": document.revision, "records": [r.model_dump(exclude={"scope", "source_session"}) for r in records]}

    def context(self, scope: str, *, max_chars: int = 4000) -> dict[str, object]:
        """Whole-record projection; omit completed tasks and don't cut qualifiers."""
        with self._lock():
            document = self._read()
        records = [r for r in effective(document).values() if r.scope == scope and not expired(r, utcnow())
                   and r.status in {"active", "blocked"}]
        records.sort(key=lambda r: r.updated_at, reverse=True)
        items: list[dict[str, str]] = []
        for record in records:
            item = {"key": record.key, "kind": record.kind, "value": record.value, "status": record.status}
            if record.source_quote != record.value:
                item["source_quote"] = record.source_quote
            if record.expires_at:
                item["expires_at"] = record.expires_at
            if len(json.dumps([*items, item], ensure_ascii=False)) <= max_chars:
                items.append(item)
        return {"items": items, "omitted": len(records) - len(items)}

    def change(self, scope: str, change: MemoryChange, *, expected_revision: int,
               user_text: str, session_key: str, now: datetime | None = None) -> int:
        now = now or utcnow()
        if change.source_quote not in user_text:
            raise ValueError("source_quote must be copied verbatim from the current user's message")
        if change.action in {"preference", "task"} and (not change.value.strip() or change.value not in change.source_quote):
            raise ValueError("Memory value must be a verbatim part of the user's source_quote")
        if change.expires_at and parse_time(change.expires_at) <= now:
            raise ValueError("Expiry must be in the future")
        key = unicodedata.normalize("NFKC", change.key).casefold()
        with self._lock():
            document = self._read()
            if expected_revision != document.revision:
                raise ValueError("Research memory changed; read it again before updating")
            records = effective(document)
            old = records.get((scope, key))
            record = None
            if change.action == "status":
                if old is None or old.kind != "task":
                    raise ValueError("Task does not exist; read task keys before updating")
                record = old.model_copy(update={"status": change.status, "updated_at": now.isoformat(),
                    "source_quote": change.source_quote, "source_session": digest(session_key)})
            elif change.action != "forget":
                if old is not None and old.kind != change.action:
                    raise ValueError("This key already belongs to a different memory kind")
                record = MemoryRecord(scope=scope, key=key, kind=change.action, value=change.value,
                    status=change.status if change.action == "task" else "active", updated_at=now.isoformat(),
                    expires_at=change.expires_at, source_quote=change.source_quote, source_session=digest(session_key))
            if (record is None and old is None) or (record and old and record.model_dump(exclude={"updated_at", "source_session"})
                    == old.model_dump(exclude={"updated_at", "source_session"})):
                return document.revision
            if len(document.pending) >= 100:
                raise ValueError("Pending memory limit reached; run /dream before adding more")
            records.pop((scope, key), None)
            if record:
                records[(scope, key)] = record
            if len(records) > 200:
                raise ValueError("Memory limit reached; forget obsolete entries first")
            document.revision += 1
            document.pending.append(MemoryEvent(sequence=document.revision, scope=scope, key=key, record=record))
            self._write(document)
            return document.revision

    def needs_consolidation(self) -> bool:
        # Read-only probe used by Dream; no directory creation on idle scans.
        document = self._read()
        return bool(document.pending) or any(expired(r, utcnow()) for r in document.records)

    def consolidate(self, *, now: datetime | None = None) -> dict[str, int]:
        now = now or utcnow()
        with self._lock():
            document = self._read()
            records = list(effective(document).values())
            retained = [r for r in records if not expired(r, now)]
            count, removed = len(document.pending), len(records) - len(retained)
            if count or removed:
                document.records = retained
                document.pending = []
                document.revision += 1
                document.consolidated_through = document.revision
                self._write(document)
            return {"merged_events": count, "removed_expired": removed, "revision": document.revision}
