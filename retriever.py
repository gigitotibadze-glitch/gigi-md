"""Qdrant local-file retriever.

Wraps a single collection of laptop embeddings. The collection is rebuilt only
if its point count diverges from the source corpus.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

import embeddings

log = logging.getLogger(__name__)

QDRANT_PATH = Path("qdrant_db")
COLLECTION = "alta_laptops"
TOP_K = 5


class Retriever:
    """Owns the Qdrant client + collection lifecycle for the laptop corpus."""

    def __init__(
        self,
        path: Path = QDRANT_PATH,
        collection: str = COLLECTION,
        dim: int = embeddings.EMBED_DIM,
    ) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(path))
        self.collection = collection
        self.dim = dim

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.get_collection(self.collection).points_count or 0

    def _recreate(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qmodels.VectorParams(size=self.dim, distance=qmodels.Distance.COSINE),
        )

    def index(self, products: list[dict[str, Any]], docs: list[str]) -> None:
        """Embed `docs` and upsert them, rebuilding the collection if needed."""
        existing = self.count()
        if existing == len(products):
            log.info("reusing Qdrant collection (%d points)", existing)
            return
        if existing:
            log.info("collection size mismatch (%d vs %d); rebuilding", existing, len(products))
        self._recreate()

        log.info("embedding %d documents", len(docs))
        vectors = embeddings.embed_documents(docs)

        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(p.get("id") or i))),
                vector=vec,
                payload={
                    "product_id": p.get("id"),
                    "title": p.get("title") or "",
                    "brand": p.get("brand") or "",
                    "price": p.get("price"),
                    "previous_price": p.get("previous_price"),
                    "url": p.get("url") or "",
                    "in_stock": bool(p.get("in_stock")),
                    "spec_text": p.get("spec_text") or "",
                    "doc": doc,
                },
            )
            for i, (p, vec, doc) in enumerate(zip(products, vectors, docs))
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        log.info("indexed %d products into Qdrant", len(points))

    def search(self, query: str, k: int = TOP_K) -> list[dict[str, Any]]:
        """Embed the query and return the top-k payloads with similarity scores."""
        q_vec = embeddings.embed_query(query)
        hits = self.client.query_points(
            collection_name=self.collection, query=q_vec, limit=k
        ).points
        return [{**(h.payload or {}), "_score": h.score} for h in hits]
