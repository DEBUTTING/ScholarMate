"""Local CLI for validating the library before connecting a model or WeChat."""
import argparse
import io
import json
import sys
from pathlib import Path

from nanobot.agent.tools.scholar_config import ScholarConfig


def main():
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportUnknownMemberType] -- stdlib's generic stream narrowing
    parser = argparse.ArgumentParser(description="ScholarMate paper library")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON containing ScholarConfig fields (not nanobot root config)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    collect = commands.add_parser("collect")
    collect.add_argument("source")
    collect.add_argument("--local", action="store_true")
    collect.add_argument("--title")
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--sparse-query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--paper-id", action="append")
    status = commands.add_parser("status")
    status.add_argument("paper_id")
    discover = commands.add_parser("discover")
    discover.add_argument("query")
    args = parser.parse_args()
    config = ScholarConfig.model_validate_json(args.config.read_text(encoding="utf-8")) if args.config else ScholarConfig()
    if args.command == "discover":
        from dataclasses import asdict

        from scholarmate.literature import ArxivClient
        result = [asdict(p) for p in ArxivClient().search(args.query)]
    elif args.command == "status":
        from scholarmate.models import digest
        from scholarmate.repository import Repository
        from scholarmate.vectors import index_signature

        repository = Repository(config.postgres_dsn, digest(str(args.workspace.expanduser().resolve())))
        repository.initialize()
        result = repository.status(args.paper_id, index_signature(config))
    else:
        from scholarmate.service import ScholarService

        service = ScholarService(args.workspace, config)
        try:
            if args.command == "init":
                result = {"initialized": True, "library": service.library}
            elif args.command == "collect":
                if args.local:
                    from nanobot.agent.tools.path_utils import resolve_workspace_path

                    path = resolve_workspace_path(args.source, workspace=args.workspace, allowed_dir=args.workspace)
                    result = service.collect_pdf(path, args.title)
                else:
                    result = service.collect_arxiv(args.source)
            else:
                result = service.search(args.query, sparse_query=args.sparse_query, top_k=args.top_k, paper_ids=args.paper_id)
        finally:
            service.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
