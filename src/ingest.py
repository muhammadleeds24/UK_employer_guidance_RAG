"""Download employer guides from the GOV.UK Content API and save them as clean text.

    python -m src.ingest

GOV.UK content is published under the Open Government Licence v3.0.
"""
import json
import time

import requests
from bs4 import BeautifulSoup

from src.config import DOCS_PATH, GOVUK_API, GUIDES, RAW_DIR

HEADERS = {"User-Agent": "uk-employer-guidance-rag (portfolio project)"}


def html_to_text(html: str) -> str:
    """Turn GOV.UK body HTML into plain text, keeping headings and list items on their own lines."""
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    lines = []
    for el in soup.find_all(["h2", "h3", "h4", "p", "li", "td", "th"]):
        if el.find_parent(["li", "td", "th"]) is not None and el.name in ("p",):
            continue  # paragraphs inside list items / cells are covered by the parent
        text = " ".join(el.get_text(" ", strip=True).split())
        if not text:
            continue
        if el.name in ("h2", "h3", "h4"):
            lines.append(f"\n## {text}")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)
    return "\n".join(lines).strip()


def fetch(path: str, session: requests.Session, hops: int = 3) -> dict | None:
    r = session.get(GOVUK_API + path, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        print(f"  ! {path}: HTTP {r.status_code}")
        return None
    data = r.json()
    if data.get("schema_name") == "redirect" and hops:
        dest = data.get("redirects", [{}])[0].get("destination", "").lstrip("/").split("#")[0]
        print(f"  ↪ {path} redirects to {dest}")
        return fetch(dest, session, hops - 1) if dest else None
    (RAW_DIR / f"{path.replace('/', '__')}.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def to_documents(data: dict) -> list[dict]:
    """One document per guide part (or one for a single-page guide)."""
    base = data["base_path"].lstrip("/")
    title = data["title"]
    details = data.get("details", {})
    parts = details.get("parts") or [{"title": title, "slug": "", "body": details.get("body", "")}]
    docs = []
    for part in parts:
        body = part.get("body")
        if isinstance(body, list):  # some formats return [{"content_type": "text/html", "content": ...}]
            body = next((b["content"] for b in body if b.get("content_type") == "text/html"), "")
        text = html_to_text(body)
        if not text:
            continue
        slug = part.get("slug", "")
        docs.append({
            "doc_id": f"{base}/{slug}".rstrip("/"),
            "guide": base,
            "guide_title": title,
            "section": part.get("title", title),
            "url": f"https://www.gov.uk/{base}" + (f"/{slug}" if slug else ""),
            "updated": data.get("public_updated_at", "")[:10],
            "text": text,
        })
    return docs


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    session, docs, seen = requests.Session(), [], set()
    for path in GUIDES:
        data = fetch(path, session)
        time.sleep(0.2)  # be polite to the API
        if not data or data["base_path"] in seen:
            continue
        seen.add(data["base_path"])
        new = to_documents(data)
        print(f"  ✓ {data['base_path']}: {data['title']} ({len(new)} sections)")
        docs.extend(new)
    with DOCS_PATH.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(docs)} sections from {len(seen)} guides to {DOCS_PATH}")


if __name__ == "__main__":
    main()
