"""RAG chat over alta.ge laptops — thin orchestrator.

scraping.py  -> data/products.json
embeddings.py -> Gemini embed + chat
retriever.py  -> Qdrant local-file store

This module just wires them together and runs the chat loop.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import embeddings
import scraping
from retriever import Retriever, TOP_K

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rag")

DATA_PATH = Path("data/products.json")

SYSTEM_PROMPT = (
    "You are a helpful shopping assistant for alta.ge's laptop catalog. "
    "Answer using ONLY the product context provided. "
    "If the answer is not in the context, say so plainly. "
    "Reply in the user's language. Quote prices in GEL and include product titles + URLs."
)


def load_or_scrape() -> list[dict]:
    if DATA_PATH.exists():
        return json.loads(DATA_PATH.read_text(encoding="utf-8"))
    log.info("no cached products; running scraper")
    return scraping.run(out=DATA_PATH)


def _doc_text(p: dict) -> str:
    return p.get("raw_text") or scraping._doc_text(p)


def _format_context(hits: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"Title: {h.get('title')}\n"
        f"Brand: {h.get('brand')}\n"
        f"Price: {h.get('price')} GEL"
        + (f" (was {h['previous_price']} GEL)" if h.get("previous_price") else "")
        + f"\nURL: {h.get('url')}\n"
        f"In stock: {h.get('in_stock')}\n"
        f"Details: {h.get('doc')}"
        for h in hits
    )


def _print_hits(hits: list[dict]) -> None:
    print("\nTop hits:")
    for h in hits:
        tag = f"{h.get('price')} GEL"
        if h.get("previous_price"):
            tag += f" (was {h['previous_price']})"
        print(f"  [{h['_score']:.3f}] {h.get('title')} | {tag}")
        if h.get("url"):
            print(f"     {h['url']}")


def answer(retriever: Retriever, query: str, k: int = TOP_K) -> tuple[list[dict], str | None]:
    """Retrieve + answer. Returns (hits, answer-or-None-if-Gemini-failed)."""
    hits = retriever.search(query, k=k)
    try:
        text = embeddings.generate_answer(query, _format_context(hits), SYSTEM_PROMPT)
    except Exception as e:  # transient 5xx/429 after all retries, or anything else
        log.error("answer generation failed: %s", e)
        text = None
    return hits, text


def chat_loop(retriever: Retriever) -> None:
    print("alta.ge laptop RAG ready. Ask about laptops (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        hits, text = answer(retriever, q)
        _print_hits(hits)
        if text:
            print("\nAnswer:")
            print(text)
        else:
            print("\n(Gemini chat is temporarily unavailable — showing retrieval results above.)")


def main() -> None:
    products = load_or_scrape()
    if not products:
        log.error("no products to index. Run scraping.py and check the logs.")
        return
    docs = [_doc_text(p) for p in products]
    retriever = Retriever()
    retriever.index(products, docs)
    chat_loop(retriever)


if __name__ == "__main__":
    main()
