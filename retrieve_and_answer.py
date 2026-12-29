"""
retrieve_and_answer.py

Accepts a question, embeds it, performs semantic search against the keyword
vectors in Qdrant, then sends retrieved text/tables and real extracted images
to Gemini to generate a grounded answer.

Run:
    python retrieve_and_answer.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

load_dotenv()

GEMINI_API_KEY = "AIzaSyCfCEB30gM71SJR6JnrBXU_I2XcohtTtI8"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_keyword_index")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
ANSWER_MODEL = os.getenv("GEMINI_ANSWER_MODEL", "gemini-3.5-flash")
EMBED_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "4"))

if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

genai_client = genai.Client(api_key=GEMINI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def embed_query(question: str) -> list[float]:
    response = genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=f"Search for educational PDF sections relevant to this question: {question}",
        config={"output_dimensionality": EMBED_DIMENSIONS},
    )
    if not response.embeddings:
        raise RuntimeError("Gemini returned no query embedding.")
    return [float(x) for x in response.embeddings[0].values]


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    vector = embed_query(question)

    # query_points is the current Qdrant query API.
    result = qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=top_k,
        with_payload=True,
    )

    hits = []
    for point in result.points:
        payload = point.payload or {}
        payload["score"] = float(point.score)
        hits.append(payload)
    return hits


def build_answer(question: str, hits: list[dict]) -> tuple[str, list[dict]]:
    if not hits:
        return "I could not find relevant content in the indexed PDF.", []

    parts = [
        types.Part.from_text(text=f"""
You are an educational assistant answering from retrieved PDF sections.

Student question:
{question}

Use only the retrieved PDF content and supplied figure images to support factual
claims. Explain clearly for a student. Mention page numbers. If the source does
not contain enough information, say so. Do not invent citations or asset IDs.
When a diagram is relevant, explain what it shows and mention its exact figure ID.
For tables, use the supplied cell data; do not fabricate rows or values.
""")
    ]

    assets_to_display = []
    seen_images = set()
    image_count = 0

    for index, hit in enumerate(hits, start=1):
        parts.append(types.Part.from_text(text=f"""
--- RETRIEVED SECTION {index} ---
Page: {hit.get('page_no')}
Heading: {hit.get('full_heading') or hit.get('heading')}
Matched keywords: {", ".join(hit.get('keywords', []))}
Relevance score: {hit.get('score', 0):.4f}

Text:
{hit.get('content') or "(No paragraph text extracted.)"}
"""))

        for table in hit.get("tables", []):
            parts.append(types.Part.from_text(text=f"""
TABLE ID: {table.get('table_id')}
Page: {table.get('page_no', hit.get('page_no'))}
Caption: {table.get('caption', '')}
Columns: {table.get('columns', [])}
Rows: {table.get('rows', [])}
Markdown:
{table.get('markdown', '')}
"""))
            assets_to_display.append({
                "type": "table",
                "table_id": table.get("table_id"),
                "page_no": table.get("page_no", hit.get("page_no")),
                "caption": table.get("caption", ""),
                "columns": table.get("columns", []),
                "rows": table.get("rows", []),
                "markdown": table.get("markdown", ""),
            })

        for image in hit.get("images", []):
            image_id = image.get("image_id") or image.get("path")
            path = image.get("path")
            if not path or image_id in seen_images:
                continue

            assets_to_display.append({
                "type": "image",
                "image_id": image.get("image_id"),
                "path": path,
                "page_no": image.get("page_no", hit.get("page_no")),
                "caption": image.get("caption", ""),
                "keywords": image.get("keywords", []),
            })
            seen_images.add(image_id)

            # Send a limited number of real figure images to Gemini so it can
            # reason about them. Displaying the files is handled separately.
            if image_count < MAX_IMAGES and Path(path).is_file():
                suffix = Path(path).suffix.lower()
                mime = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }.get(suffix, "image/png")

                parts.append(types.Part.from_text(text=(
                    f"Actual source figure {image.get('image_id')} "
                    f"from page {image.get('page_no', hit.get('page_no'))}. "
                    f"Caption: {image.get('caption', '')}. "
                    f"Keywords: {', '.join(image.get('keywords', []))}"
                )))
                parts.append(types.Part.from_bytes(
                    data=Path(path).read_bytes(),
                    mime_type=mime,
                ))
                image_count += 1

    response = genai_client.models.generate_content(
        model=ANSWER_MODEL,
        contents=parts,
    )
    return response.text or "Gemini returned an empty answer.", assets_to_display


def print_assets(assets: list[dict]):
    if not assets:
        print("\nNo diagrams or tables were attached to the retrieved sections.")
        return

    print("\n--- RELATED SOURCE ASSETS ---")
    for asset in assets:
        if asset["type"] == "image":
            print(
                f"[DIAGRAM] {asset.get('image_id')} | "
                f"page {asset.get('page_no')} | "
                f"{asset.get('caption') or '(no caption)'}\n"
                f"  File: {asset.get('path')}"
            )
        else:
            print(
                f"\n[TABLE] {asset.get('table_id')} | "
                f"page {asset.get('page_no')} | "
                f"{asset.get('caption') or '(no caption)'}"
            )
            if asset.get("markdown"):
                print(asset["markdown"])
            elif asset.get("columns"):
                print("Columns:", asset["columns"])
                for row in asset.get("rows", []):
                    print(row)


def main():
    if not qdrant.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION}' does not exist. "
            "Run ingest_and_index.py first."
        )

    print("PDF semantic search is ready. Type 'exit' to quit.")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            hits = retrieve(question)
            if not hits:
                print("No relevant sections were found.")
                continue

            print("\n--- RETRIEVED SECTIONS ---")
            for hit in hits:
                print(
                    f"- Page {hit.get('page_no')} | "
                    f"{hit.get('full_heading') or hit.get('heading')} | "
                    f"score={hit.get('score', 0):.4f}"
                )

            answer, assets = build_answer(question, hits)
            print("\n--- GEMINI ANSWER ---\n")
            print(answer)
            print_assets(assets)

        except Exception as exc:
            print(f"Request failed: {exc}")
            print("Check the API key, Qdrant connection, model names, and indexed data.")


if __name__ == "__main__":
    main()
