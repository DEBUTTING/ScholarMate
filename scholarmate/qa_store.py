"""Bounded domain state; nanobot retains ownership of its original transcript.

Workspace library + nanobot session key + generation isolate research context.
Optimistic revision checks reject concurrent stale completions instead of losing
updates. No database connection stays open while waiting for a model.
"""
import json

from psycopg.types.json import Jsonb

from scholarmate.models import digest
from scholarmate.qa_models import ResearchState
from scholarmate.repository import Repository


def session_identity(session_key: str, generation: str) -> str:
    return digest(json.dumps([session_key, generation], ensure_ascii=False))


class ResearchStore:
    def __init__(self, repository: Repository):
        self.repository = repository

    def load(self, session_id: str) -> tuple[int, ResearchState]:
        with self.repository.connect() as db:
            row = db.execute("SELECT revision,state FROM scholar_research_sessions WHERE library=%s AND session_id=%s",
                             (self.repository.library, session_id)).fetchone()
        if row is None:
            return 0, ResearchState()
        return int(row["revision"]), ResearchState.model_validate(row["state"])

    def save(self, session_id: str, revision: int, state: ResearchState) -> bool:
        with self.repository.connect() as db:
            if revision == 0:
                row = db.execute(
                    "INSERT INTO scholar_research_sessions(library,session_id,revision,state) VALUES (%s,%s,1,%s) "
                    "ON CONFLICT(library,session_id) DO NOTHING RETURNING revision",
                    (self.repository.library, session_id, Jsonb(state.model_dump())),
                ).fetchone()
            else:
                row = db.execute(
                    "UPDATE scholar_research_sessions SET state=%s,revision=revision+1,updated_at=now() "
                    "WHERE library=%s AND session_id=%s AND revision=%s RETURNING revision",
                    (Jsonb(state.model_dump()), self.repository.library, session_id, revision),
                ).fetchone()
        return row is not None
