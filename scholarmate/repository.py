"""PostgreSQL is authoritative; Qdrant is a rebuildable child index.

A session advisory lock serializes imports of the same paper. A crashed process
releases it automatically. New generations are invisible until publish commits.
"""
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any, cast

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from scholarmate.models import (
    Chunk,
    GenerationSummary,
    ImportStatus,
    Paper,
    ParentEvidence,
    digest,
)

DDL = """
CREATE TABLE IF NOT EXISTS scholar_papers (
    library TEXT NOT NULL, paper_id TEXT NOT NULL, metadata JSONB NOT NULL,
    active_generation TEXT, status TEXT NOT NULL, error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (library, paper_id)
);
CREATE TABLE IF NOT EXISTS scholar_generations (
    library TEXT NOT NULL, generation TEXT NOT NULL, paper_id TEXT NOT NULL,
    metadata JSONB NOT NULL, fingerprint TEXT NOT NULL, file_hash TEXT NOT NULL,
    status TEXT NOT NULL, parent_count INTEGER NOT NULL DEFAULT 0,
    child_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (library, generation),
    FOREIGN KEY (library, paper_id) REFERENCES scholar_papers(library, paper_id)
);
CREATE TABLE IF NOT EXISTS scholar_parents (
    library TEXT NOT NULL, generation TEXT NOT NULL, id TEXT NOT NULL, data JSONB NOT NULL,
    PRIMARY KEY (library, generation, id),
    FOREIGN KEY (library, generation) REFERENCES scholar_generations(library, generation)
);
CREATE INDEX IF NOT EXISTS scholar_active ON scholar_papers(library, active_generation);
ALTER TABLE scholar_generations ADD COLUMN IF NOT EXISTS index_signature TEXT;
CREATE TABLE IF NOT EXISTS scholar_research_sessions (
    library TEXT NOT NULL, session_id TEXT NOT NULL, revision BIGINT NOT NULL,
    state JSONB NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (library, session_id)
);
"""


class Repository:
    def __init__(self, dsn: str, library: str):
        self.dsn, self.library = dsn, library

    def connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.Connection[dict[str, Any]].connect(self.dsn, autocommit=True, row_factory=dict_row, connect_timeout=10)

    def initialize(self):
        with self.connect() as db, db.transaction():
            db.execute("SELECT pg_advisory_xact_lock(%s)", (7450381729,))
            db.execute(DDL)

    @contextmanager
    def paper_lock(self, paper_id: str):
        key = int(digest(self.library + ":" + paper_id)[:15], 16)
        with self.connect() as db:
            acquired = db.execute("SELECT pg_try_advisory_lock(%s) AS locked", (key,)).fetchone()
            if acquired is None or not acquired["locked"]:
                raise ValueError("This paper is already being imported; check its status and retry later")
            try:
                yield
            finally:
                db.execute("SELECT pg_advisory_unlock(%s)", (key,))

    def status(self, paper_id: str, index_signature: str | None = None) -> ImportStatus:
        with self.connect() as db:
            row = db.execute("SELECT * FROM scholar_papers WHERE library=%s AND paper_id=%s",
                             (self.library, paper_id)).fetchone()
            if row is None:
                return {"paper_id": paper_id, "status": "not_found", "searchable": False}
            active = None
            if row["active_generation"]:
                active = db.execute(
                    "SELECT metadata, parent_count, child_count FROM scholar_generations "
                    "WHERE library=%s AND generation=%s AND status='ready' "
                    "AND (%s::text IS NULL OR index_signature=%s)",
                    (self.library, row["active_generation"], index_signature, index_signature),
                ).fetchone()
            return {"paper_id": paper_id, "status": row["status"], "error": row["error"],
                    "searchable": active is not None, "active_generation": row["active_generation"],
                    "active": cast(GenerationSummary | None, active)}

    def begin(self, paper: Paper):
        with self.connect() as db:
            db.execute("INSERT INTO scholar_papers(library,paper_id,metadata,status) VALUES (%s,%s,%s,'downloading') "
                       "ON CONFLICT(library,paper_id) DO UPDATE SET metadata=EXCLUDED.metadata, "
                       "status='downloading',error=NULL,updated_at=now()",
                       (self.library, paper.paper_id, Jsonb(asdict(paper))))

    def set_status(self, paper_id: str, status: str, error: str | None = None):
        with self.connect() as db:
            db.execute("UPDATE scholar_papers SET status=%s,error=%s,updated_at=now() WHERE library=%s AND paper_id=%s",
                       (status, error, self.library, paper_id))

    def generation_ready(self, generation: str) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM scholar_generations WHERE library=%s AND generation=%s AND status='ready'",
                              (self.library, generation)).fetchone() is not None

    def ready_child_count(self, generation: str, index_signature: str) -> int | None:
        with self.connect() as db:
            row = db.execute("SELECT child_count FROM scholar_generations WHERE library=%s AND generation=%s "
                             "AND status='ready' AND index_signature=%s",
                             (self.library, generation, index_signature)).fetchone()
        return row["child_count"] if row else None

    def stage(self, paper: Paper, generation: str, fingerprint: str, file_hash: str,
              parents: list[Chunk], child_count: int):
        with self.connect() as db, db.transaction():
            db.execute("INSERT INTO scholar_generations(library,generation,paper_id,metadata,fingerprint,file_hash,status,parent_count,child_count) "
                       "VALUES (%s,%s,%s,%s,%s,%s,'indexing',%s,%s) "
                       "ON CONFLICT(library,generation) DO UPDATE SET status='indexing', "
                       "parent_count=EXCLUDED.parent_count,child_count=EXCLUDED.child_count",
                       (self.library, generation, paper.paper_id, Jsonb(asdict(paper)), fingerprint,
                        file_hash, len(parents), child_count))
            with db.cursor() as cursor:
                cursor.executemany("INSERT INTO scholar_parents(library,generation,id,data) VALUES (%s,%s,%s,%s) "
                                   "ON CONFLICT(library,generation,id) DO UPDATE SET data=EXCLUDED.data",
                                   [(self.library, generation, p.id, Jsonb(asdict(p))) for p in parents])

    def publish(self, paper_id: str, generation: str, index_signature: str | None = None):
        with self.connect() as db, db.transaction():
            db.execute("UPDATE scholar_generations SET status='ready',index_signature=COALESCE(%s,index_signature) "
                       "WHERE library=%s AND generation=%s",
                       (index_signature, self.library, generation))
            db.execute("UPDATE scholar_papers SET active_generation=%s,status='ready',error=NULL,updated_at=now() "
                       "WHERE library=%s AND paper_id=%s", (generation, self.library, paper_id))

    def active_generations(self, fingerprint: str, paper_ids: list[str] | None = None,
                           index_signature: str | None = None) -> list[str]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT p.active_generation FROM scholar_papers p JOIN scholar_generations g "
                "ON p.library=g.library AND p.active_generation=g.generation "
                "WHERE p.library=%s AND g.fingerprint=%s AND g.status='ready' "
                "AND (%s::text IS NULL OR g.index_signature=%s) "
                "AND (%s::text[] IS NULL OR p.paper_id=ANY(%s::text[]))",
                (self.library, fingerprint, index_signature, index_signature, paper_ids, paper_ids),
            ).fetchall()
        return [r["active_generation"] for r in rows]

    def parents(self, ids: list[str], generations: list[str]) -> dict[str, ParentEvidence]:
        if not ids:
            return {}
        with self.connect() as db:
            rows = db.execute(
                "SELECT p.id,p.data,g.metadata FROM scholar_parents p JOIN scholar_generations g "
                "ON p.library=g.library AND p.generation=g.generation "
                "WHERE p.library=%s AND p.generation=ANY(%s::text[]) AND p.id=ANY(%s::text[])",
                (self.library, generations, ids),
            ).fetchall()
        # data/metadata were serialized from Chunk/Paper by this repository's stage().
        return {r["id"]: cast(ParentEvidence, {**r["data"], "paper": r["metadata"]}) for r in rows}

    def passages(self, evidence_id: str, generations: list[str], context: int) -> list[ParentEvidence]:
        # Rank within the same active paper version; neighbors cannot cross papers.
        with self.connect() as db:
            rows = db.execute(
                "WITH ordered AS (SELECT p.id,p.data,p.generation,g.metadata, "
                "row_number() OVER (PARTITION BY p.generation ORDER BY "
                "(p.data->>'page')::int,(p.data->>'start')::int,p.id) AS position "
                "FROM scholar_parents p JOIN scholar_generations g "
                "ON p.library=g.library AND p.generation=g.generation "
                "WHERE p.library=%s AND p.generation=ANY(%s::text[])) "
                "SELECT n.data,n.metadata FROM ordered target JOIN ordered n "
                "ON n.generation=target.generation AND abs(n.position-target.position)<=%s "
                "WHERE target.id=%s ORDER BY n.position",
                (self.library, generations, context, evidence_id),
            ).fetchall()
        return [cast(ParentEvidence, {**r["data"], "paper": r["metadata"]}) for r in rows]
