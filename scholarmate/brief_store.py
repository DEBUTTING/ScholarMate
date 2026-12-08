"""Durable discovery runs and paper reservations, separate from channel delivery.

SQLite transactions reserve papers only after generation/audit succeeds. A lease
fences concurrent builders; a prepared, immutable message survives queue failures.
The existing nanobot delivery outbox owns actual send attempts and receipts.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from scholarmate.brief_models import BriefItem, BriefRun, Subscription, render_brief, title_key
from scholarmate.models import Paper, digest


class BriefStore:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    @contextmanager
    def connect(self):
        path = (self.workspace / "memory/scholar/briefings.sqlite3").resolve()
        if not path.is_relative_to(self.workspace):
            raise ValueError("Briefing store must stay in the workspace")
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS subscriptions(id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs(
                    id TEXT PRIMARY KEY, subscription_id TEXT NOT NULL, day TEXT NOT NULL,
                    status TEXT NOT NULL, token TEXT NOT NULL DEFAULT '', lease_until REAL NOT NULL DEFAULT 0,
                    content TEXT NOT NULL DEFAULT '', delivery_id TEXT, error TEXT, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS seen(
                    scope TEXT NOT NULL, paper_id TEXT NOT NULL, title_key TEXT NOT NULL,
                    run_id TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(scope,paper_id), UNIQUE(scope,title_key));
            """)
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def subscription(self, identity: str) -> Subscription | None:
        with self.connect() as db:
            row = db.execute("SELECT data FROM subscriptions WHERE id=?", (identity,)).fetchone()
        return Subscription.model_validate_json(row["data"]) if row else None

    def save_subscription(self, value: Subscription):
        with self.connect() as db:
            db.execute("INSERT INTO subscriptions VALUES (?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                       (value.id, value.model_dump_json()))

    def runs(self, subscription_id: str) -> list[BriefRun]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM runs WHERE subscription_id=? ORDER BY created DESC LIMIT 30",
                              (subscription_id,)).fetchall()
        return [self._run(r) for r in rows]

    @staticmethod
    def _run(row: sqlite3.Row) -> BriefRun:
        data = dict(row)
        data.pop("lease_until")
        return BriefRun.model_validate(data)

    def claim(self, sub: Subscription, day: str) -> BriefRun | None:
        identity, now = digest(f"{sub.id}:{day}"), time.time()
        with self.connect() as db:
            # Retain known delivery outcomes independently of short-lived channel receipts.
            db.execute("DELETE FROM seen WHERE created<?", (now - 90*86400,))
            db.execute("DELETE FROM runs WHERE created<? AND status NOT IN ('prepared','queued','building')", (now-90*86400,))
            row = db.execute("SELECT * FROM runs WHERE id=?", (identity,)).fetchone()
            if row and (row["status"] not in {"building", "error"} or row["lease_until"] > now):
                return None
            token = uuid.uuid4().hex
            if row:
                db.execute("UPDATE runs SET status='building',token=?,lease_until=?,error=NULL WHERE id=?",
                           (token, now+600, identity))
            else:
                db.execute("INSERT INTO runs(id,subscription_id,day,status,token,lease_until,created) VALUES (?,?,?,'building',?,?,?)",
                           (identity, sub.id, day, token, now+600, now))
            row = db.execute("SELECT * FROM runs WHERE id=?", (identity,)).fetchone()
            assert row is not None
            return self._run(row)

    def unseen(self, scope: str, papers: list[Paper]) -> list[Paper]:
        with self.connect() as db:
            rows = db.execute("SELECT paper_id,title_key FROM seen WHERE scope=? AND created>?", (scope, time.time()-90*86400)).fetchall()
        ids, titles = {r["paper_id"] for r in rows}, {r["title_key"] for r in rows}
        result: list[Paper] = []
        for paper in papers:
            key = title_key(paper.title)
            if paper.paper_id not in ids and key not in titles:
                result.append(paper)
                ids.add(paper.paper_id)
                titles.add(key)
        return result

    def prepare(self, sub: Subscription, run: BriefRun, items: list[BriefItem]) -> BriefRun:
        now = time.time()
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=? AND token=? AND status='building' AND lease_until>?",
                             (run.id, run.token, now)).fetchone()
            if row is None:
                raise ValueError("Briefing build lease expired or was replaced")
            selected: list[BriefItem] = []
            for item in items:
                changed = db.execute("INSERT OR IGNORE INTO seen VALUES (?,?,?,?,?)",
                    (sub.scope, item.paper_id, title_key(item.title), run.id, now)).rowcount
                if changed:
                    selected.append(item)
            content = render_brief(run.day, selected) if selected else ""
            db.execute("UPDATE runs SET status=?,content=?,lease_until=0 WHERE id=?",
                       ("prepared" if selected else "empty", content, run.id))
            row = db.execute("SELECT * FROM runs WHERE id=?", (run.id,)).fetchone()
            assert row is not None
            return self._run(row)

    def build_failed(self, run: BriefRun, error: str):
        with self.connect() as db:
            db.execute("UPDATE runs SET status='error',error=?,lease_until=0 WHERE id=? AND token=? AND status='building'",
                       (error, run.id, run.token))

    def queued(self, run: BriefRun, delivery_id: str):
        with self.connect() as db:
            db.execute("UPDATE runs SET status='queued',delivery_id=? WHERE id=? AND status='prepared'", (delivery_id, run.id))

    def outcome(self, run: BriefRun, status: str):
        with self.connect() as db:
            db.execute("UPDATE runs SET status=? WHERE id=?", (status, run.id))
            if status == "failed":
                # Definite failure is eligible for discovery in a future daily briefing.
                db.execute("DELETE FROM seen WHERE run_id=?", (run.id,))
