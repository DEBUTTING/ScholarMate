"""Copy active Milvus generations to Qdrant without changing persisted citations.

Run with both databases online and scholar + scholar-migration extras installed.
The source is read-only. Re-running an interrupted migration is idempotent.
"""
import argparse
import json
import os
from pathlib import Path

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Chunk
from scholarmate.repository import Repository
from scholarmate.vectors import VectorIndex


def migrate_generation(source, target: VectorIndex, repository: Repository, generation: dict) -> dict:
    identity, paper_id = generation["generation"], generation["paper_id"]
    with repository.paper_lock(paper_id):
        with repository.connect() as db:
            active = db.execute("SELECT active_generation FROM scholar_papers WHERE library=%s AND paper_id=%s",
                                (repository.library, paper_id)).fetchone()
            if active is None or active["active_generation"] != identity:
                raise ValueError("Active generation changed; rerun migration")
            parent_ids = {r["id"] for r in db.execute("SELECT id FROM scholar_parents WHERE library=%s AND generation=%s",
                                                    (repository.library, identity)).fetchall()}
            # An incomplete rebuild must not continue serving a previously published target.
            db.execute("UPDATE scholar_generations SET index_signature=NULL WHERE library=%s AND generation=%s",
                       (repository.library, identity))
        expr = f"library == {json.dumps(repository.library)} and generation == {json.dumps(identity)}"
        iterator = source.query_iterator(collection_name=target.collection, batch_size=64, filter=expr,
            output_fields=["id", "parent_id", "text", "location", "dense"], consistency_level="Strong")
        seen = set()
        try:
            while rows := iterator.next():
                chunks = [Chunk(id=r["id"], parent_id=r["parent_id"], paper_id=paper_id,
                                text=r["text"], **r["location"]) for r in rows]
                if any(c.parent_id not in parent_ids for c in chunks):
                    raise ValueError("Source child has no PostgreSQL parent")
                target.upsert(identity, chunks, [r["dense"] for r in rows])
                # Check original IDs, parent links and text after UUID translation.
                stored = target.client.retrieve(target.collection, [target.point_id(c.id) for c in chunks],
                                                with_payload=True, with_vectors=False)
                payloads = {(r.payload or {}).get("id"): r.payload for r in stored}
                for c in chunks:
                    p = payloads.get(c.id)
                    if not p or (p["parent_id"], p["text"], p["generation"], p["library"]) != (
                            c.parent_id, c.text, identity, repository.library):
                        raise RuntimeError("Migrated payload verification failed")
                    seen.add(c.id)
        finally:
            iterator.close()
        expected = generation["child_count"]
        if len(seen) != expected or target.count(identity) != expected:
            raise RuntimeError("Child count mismatch; target generation remains unpublished")
        repository.publish(paper_id, identity, target.signature)
        return {"library": repository.library, "paper_id": paper_id, "generation": identity,
                "children": expected, "parents": len(parent_ids), "status": "published"}


def main(args):
    from pymilvus import MilvusClient

    config = ScholarConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    repository = Repository(config.postgres_dsn, "migration")
    repository.initialize()
    with repository.connect() as db:
        generations = db.execute("SELECT g.* FROM scholar_generations g JOIN scholar_papers p "
            "ON p.library=g.library AND p.active_generation=g.generation WHERE g.status='ready' "
            "AND (%s::text IS NULL OR g.library=%s) ORDER BY g.library,g.paper_id",
            (args.library, args.library)).fetchall()
    source = MilvusClient(uri=args.source_url, token=os.environ.get("SCHOLAR_MILVUS_TOKEN", ""), timeout=30)
    results = []
    try:
        for row in generations:
            # This command targets one source collection/configuration. A different
            # fingerprint (e.g. d8 integration fixtures) requires its own invocation.
            from scholarmate.models import digest
            fingerprint = digest(json.dumps({"schema": 1, "model": config.embedding_model,
                "revision": config.embedding_revision, "dimension": config.embedding_dimension,
                "parent": config.parent_chars, "child": config.child_chars, "overlap": config.child_overlap,
                "analyzer": "standard", "collection": config.collection}, sort_keys=True))
            if row["fingerprint"] != fingerprint:
                continue
            target = VectorIndex(config, row["library"])
            try:
                target.initialize()
                result = migrate_generation(source, target, Repository(config.postgres_dsn, row["library"]), row)
                results.append(result)
                print(json.dumps(result), flush=True)
            finally:
                target.close()
    finally:
        source.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("scholar.local.json"))
    parser.add_argument("--source-url", default="http://127.0.0.1:19530")
    parser.add_argument("--library", help="Optional workspace library hash; defaults to all matching active libraries")
    parser.add_argument("--output", type=Path, default=Path("scholar-workspace/qdrant-migration/results.json"))
    main(parser.parse_args())
