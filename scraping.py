"""Scrape laptop listings from alta.ge.

Uses BeautifulSoup to read the embedded `__NEXT_DATA__` blob from the listing
page (gives us category metadata + filters + first 16 products), then calls the
public proxy API to fetch the full set of products in one shot. Each product is
then enriched with its detail page (specifications) so the data is RAG-ready.

Output: data/products.json + data/products.csv (pandas).
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

CATEGORY_ROUTE = "kompiuteruli-teqnika-da-aqsesuarebi/noutbuqi-c34s"
LISTING_URL = f"https://alta.ge/{CATEGORY_ROUTE}"
LISTING_API = "https://alta.ge/api/proxy/v1/Products/v4"
DETAIL_API = "https://alta.ge/api/proxy/v1/Products/details"
CATEGORY_ID = 34

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

OUT_DIR = Path("data")
OUT_JSON = OUT_DIR / "products.json"
OUT_CSV = OUT_DIR / "products.csv"


def _session() -> requests.Session:
    """Build a session pre-warmed with the listing page cookie.

    The proxy API sits behind Cloudflare; without first touching the listing
    page the API returns 403.
    """
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9,ka;q=0.8"})
    s.get(LISTING_URL, timeout=30).raise_for_status()
    return s


def _next_data(html: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag or not tag.string:
        raise RuntimeError("__NEXT_DATA__ script not found on listing page")
    return json.loads(tag.string)


def fetch_listing_metadata(session: requests.Session) -> dict[str, Any]:
    """Pull category metadata + filter taxonomy from the SSR'd HTML."""
    html = session.get(LISTING_URL, timeout=30).text
    data = _next_data(html)
    listing = data["props"]["pageProps"]["initialListingData"]
    return {
        "categoryName": listing.get("categoryName"),
        "parentCategoryName": listing.get("parentCategoryName"),
        "productsCount": listing.get("productsCount"),
        "filters": listing.get("filters"),
    }


def fetch_all_products(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch every product in the category via the proxy API."""
    headers = {
        "Accept": "application/json,*/*",
        "Origin": "https://alta.ge",
        "Referer": LISTING_URL,
    }
    params = {"CategoryId": CATEGORY_ID, "Page": 1, "Limit": 1000}
    r = session.get(LISTING_API, headers=headers, params=params, timeout=60)
    r.raise_for_status()
    payload = r.json()
    products = payload.get("products", [])
    log.info(
        "listing API returned %d products (count=%s)",
        len(products),
        payload.get("productsCount"),
    )
    return products


def _id_from_route(route: str) -> int | None:
    m = re.search(r"-p(\d+)$", route or "")
    return int(m.group(1)) if m else None


def fetch_product_detail(session: requests.Session, product: dict[str, Any]) -> dict[str, Any] | None:
    """Fetch the full detail page (description + specifications) for one product."""
    pid = product.get("id") or _id_from_route(product.get("route", ""))
    if not pid:
        return None
    headers = {
        "Accept": "application/json,*/*",
        "Origin": "https://alta.ge",
        "Referer": f"https://alta.ge/{product.get('route', '')}",
    }
    r = session.get(DETAIL_API, headers=headers, params={"productId": pid}, timeout=30)
    if r.status_code != 200:
        log.warning("detail %s -> HTTP %s", pid, r.status_code)
        return None
    try:
        return r.json().get("product")
    except ValueError:
        log.warning("detail %s -> non-JSON response", pid)
        return None


def _extract_specs(detail: dict[str, Any] | None) -> list[dict[str, str]]:
    """Flatten the nested specification groups returned by the detail API."""
    if not detail:
        return []
    specs: list[dict[str, str]] = []
    for group in detail.get("specificationGroup", []) or []:
        group_name = group.get("groupName") or ""
        for spec in group.get("specifications", []) or []:
            name = spec.get("specificationName") or ""
            value = spec.get("specificationMeaning") or ""
            if name and value:
                specs.append({"group": group_name, "name": name, "value": str(value)})
    return specs


def _spec_text(specs: Iterable[dict[str, str]]) -> str:
    return "; ".join(
        f"{s['name']}: {s['value']}" for s in specs if s.get("name") and s.get("value")
    )


def _normalize(product: dict[str, Any], detail: dict[str, Any] | None) -> dict[str, Any]:
    specs = _extract_specs(detail)
    description = ""
    if detail:
        description = detail.get("description") or detail.get("productDescription") or ""
        if isinstance(description, list):
            description = " ".join(str(x) for x in description)
        if description and "<" in description:
            description = BeautifulSoup(description, "html.parser").get_text(" ", strip=True)

    route = product.get("route") or ""
    url = f"https://alta.ge/{route}" if route else ""
    return {
        "id": product.get("id"),
        "title": product.get("name"),
        "brand": product.get("brandName"),
        "category": product.get("categoryName"),
        "price": product.get("price"),
        "previous_price": product.get("previousPrice"),
        "discount_amount": product.get("discountAmount"),
        "discount_percent": product.get("discountPercent"),
        "in_stock": (product.get("storageQuantity") or 0) > 0,
        "stock_qty": product.get("storageQuantity"),
        "image_url": product.get("imageUrl"),
        "url": url,
        "description": description,
        "specifications": specs,
        "spec_text": _spec_text(specs),
    }


def _doc_text(p: dict[str, Any]) -> str:
    """Single text blob suitable for embedding."""
    parts = [p["title"] or ""]
    if p.get("brand"):
        parts.append(f"Brand: {p['brand']}")
    if p.get("price") is not None:
        parts.append(f"Price: {p['price']} GEL")
        if p.get("previous_price"):
            parts.append(f"Previous price: {p['previous_price']} GEL")
    if p.get("spec_text"):
        parts.append(f"Specifications: {p['spec_text']}")
    if p.get("description"):
        parts.append(p["description"])
    if p.get("url"):
        parts.append(f"URL: {p['url']}")
    return "\n".join(parts)


def run(out: Path = OUT_JSON, fetch_details: bool = True, sleep: float = 0.15) -> list[dict[str, Any]]:
    """End-to-end scrape. Returns the product list and writes JSON + CSV."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = _session()

    meta = fetch_listing_metadata(session)
    log.info("category=%s expected=%s", meta["categoryName"], meta["productsCount"])

    raw_products = fetch_all_products(session)
    products: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_products, 1):
        detail = fetch_product_detail(session, raw) if fetch_details else None
        norm = _normalize(raw, detail)
        norm["raw_text"] = _doc_text(norm)
        products.append(norm)
        if i % 10 == 0:
            log.info("scraped %d/%d", i, len(raw_products))
        if fetch_details:
            time.sleep(sleep)

    out.write_text(json.dumps(products, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("wrote %s (%d products)", out, len(products))

    df = pd.DataFrame([
        {
            **{k: v for k, v in p.items() if k not in ("specifications", "raw_text")},
            "n_specs": len(p["specifications"]),
        }
        for p in products
    ])
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    log.info("wrote %s", OUT_CSV)
    return products


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
