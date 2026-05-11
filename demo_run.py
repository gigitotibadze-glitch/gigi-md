"""Run a couple of sample queries against the full 296-product Qdrant index."""
import logging
import textwrap

import embeddings
import main as app
from retriever import Retriever

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

QUERIES = [
    "Cheapest Asus laptop in stock under 2000 GEL",
    "Gaming laptop with RTX 4060 or better",
    "მინდა Apple MacBook ფასდაკლებით",  # Georgian: "I want a discounted Apple MacBook"
]


def main() -> None:
    r = Retriever()  # reuses existing 'alta_laptops' collection
    print(f"Corpus: {r.count()} products in collection '{r.collection}'\n")
    for q in QUERIES:
        print("=" * 80)
        print(f"Q: {q}")
        print("-" * 80)
        hits = r.search(q, k=4)
        print("Top hits:")
        for h in hits:
            tag = f"{h.get('price')} GEL"
            if h.get("previous_price"):
                tag += f" (was {h['previous_price']})"
            print(f"  [{h['_score']:.3f}] {h.get('title')} | {tag}")
            print(f"     {h.get('url')}")
        print()
        ans = embeddings.generate_answer(q, app._format_context(hits), app.SYSTEM_PROMPT)
        print("Answer:")
        print(textwrap.indent(ans.strip(), "  "))
        print()


if __name__ == "__main__":
    main()
