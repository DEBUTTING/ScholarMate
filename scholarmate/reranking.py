"""Remote reranking with credentials from an explicitly selected nanobot preset."""
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.config.loader import load_config
from nanobot.providers.routing import resolve_provider_route
from nanobot.security.network import validate_url_target


class RankedDocument(BaseModel):
    model_config = ConfigDict(strict=True)
    index: int = Field(ge=0)
    relevance_score: float = Field(allow_inf_nan=False)


class RankingResponse(BaseModel):
    results: list[RankedDocument]


def remote_scores(config: ScholarConfig, query: str, documents: list[str]) -> list[float]:
    """Return scores in input order; reject incomplete rankings before mutating results."""
    source = load_config(Path(config.reranker_config_path) if config.reranker_config_path else None)
    route = resolve_provider_route(source, preset=source.resolve_preset(config.reranker_preset))
    provider = route.provider_config
    if provider is None or not provider.api_base or not provider.api_key:
        raise ValueError("Reranker preset requires an API base and key")
    url = provider.api_base.rstrip("/") + "/rerank"
    valid, reason = validate_url_target(url)
    if not valid:
        raise ValueError(reason)
    headers = {**(provider.extra_headers or {}), "Authorization": "Bearer " + provider.api_key}
    # Do not forward credentials on redirects. Configured provider proxy is reused.
    with httpx.Client(timeout=config.reranker_timeout_seconds, follow_redirects=False,
                      proxy=source.network.resolve_proxy(provider.use_proxy)) as client:
        with client.stream("POST", url, headers=headers, json={"model": config.reranker_model,
                "query": query, "documents": documents, "top_n": len(documents), "return_documents": False}) as response:
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_bytes():
                raw.extend(chunk)
                if len(raw) > 1024 * 1024:
                    raise ValueError("Reranker response exceeds size limit")
    ranking = RankingResponse.model_validate_json(bytes(raw))
    if sorted(item.index for item in ranking.results) != list(range(len(documents))):
        raise ValueError("Reranker must score each input exactly once")
    return [item.relevance_score for item in sorted(ranking.results, key=lambda item: item.index)]
