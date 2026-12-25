"""Print the cosine distance of the nearest snippets to sample queries, to tune ``RETRIEVAL_MAX_DISTANCE``.

Usage (read-only; needs the vector extra and the same database and embedding settings as the server)::

    uv run python scripts/retrieval_distances.py "review this terraform plan" "add a readiness probe" \
        --collections adrs architecture conventions --top 8

For each query and collection it lists the nearest rows by cosine distance, with no relevance floor applied, and
marks the rows the current ``RETRIEVAL_MAX_DISTANCE`` would drop. Use queries the agents really get (a PR diff
summary, a requirement) and some that should match nothing: the floor belongs between the distances of the
snippets you would want an agent to see and those you would not.
"""

import argparse
import asyncio

from pydantic_agents.core import vector_db as vdb
from pydantic_agents.core.settings import settings

DEFAULT_COLLECTIONS = ("adrs", "architecture", "conventions", "project")


async def nearest(collection: str, embedding: list[float], top: int) -> list[tuple[float, str]] | None:
    """The ``top`` nearest rows by cosine distance, or None when the collection's table does not exist."""
    vdb._validate_collection_name(collection)
    pool = await vdb._get_pool()
    async with pool.acquire() as conn:
        exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"v_{collection}")
        if not exists:
            return None
        rows = await conn.fetch(
            f"SELECT embedding <=> $1::vector AS distance, content FROM v_{collection} ORDER BY 1 LIMIT $2",
            vdb._vector_literal(embedding),
            top,
        )
    return [(float(r["distance"]), r["content"]) for r in rows]


def render(distance: float, content: str, floor: float) -> str:
    dropped = floor > 0 and distance > floor
    preview = " ".join(content.split())[:100]
    return f"  {distance:.3f}{'  (dropped)' if dropped else '           '}  {preview}"


async def main(queries: list[str], collections: list[str], top: int) -> None:
    floor = settings.retrieval_max_distance
    print(f"embedding {settings.embedding_provider}:{settings.embedding_model}, RETRIEVAL_MAX_DISTANCE={floor}")
    embeddings = await vdb._embed_texts(queries)
    for query, embedding in zip(queries, embeddings, strict=True):
        print(f"\nquery: {query!r}")
        for collection in collections:
            rows = await nearest(collection, embedding, top)
            print(f" {collection}: {'no table' if rows is None else 'empty' if not rows else ''}")
            for distance, content in rows or []:
                print(render(distance, content, floor))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--collections", nargs="+", default=list(DEFAULT_COLLECTIONS))
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.queries, args.collections, args.top))
