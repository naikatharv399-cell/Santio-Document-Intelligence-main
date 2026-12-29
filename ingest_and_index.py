"""
ingest_and_index.py

Reads output/hierarchical_output.json created by the Docling hierarchy script,
generates Gemini keywords for each section/page, embeds the keywords, and stores
the vectors plus source content/assets in Qdrant.

Run:
    pip install -U google-genai qdrant-client python-dotenv
    set GEMINI_API_KEY=your_key
    python ingest_and_index.py

For local Qdrant, start Docker first, e.g.:
    docker run -p 6333:6333 -p 6334:6334 -v C:\qdrant_storage:/qdrant/storage qdrant/qdrant
"""
from google.genai import errors
import time
import json
import os
import re
import hashlib
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient, models

load_dotenv()

# ---------------- Configuration ----------------
INPUT_JSON = Path(os.getenv("HIERARCHY_JSON", "output/hierarchical_output.json"))
INDEX_JSON = Path(os.getenv("KEYWORD_INDEX_JSON", "output/keyword_index.json"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_keyword_index")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
KEYWORD_MODEL = os.getenv("GEMINI_KEYWORD_MODEL", "gemini-flash-lite-latest")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
ANSWER_DIM = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
BATCH_SIZE = 32
MAX_RETRIES = 5
RETRY_WAIT_SECONDS = 65


if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")
if not INPUT_JSON.is_file():
    raise FileNotFoundError(
        f"Cannot find {INPUT_JSON}. Set HIERARCHY_JSON or put the file there."
    )

genai = genai.Client(api_key=GEMINI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_keywords(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    seen, output = set(), []
    for item in value:
        word = safe_text(item)
        key = word.casefold()
        if word and key not in seen:
            seen.add(key)
            output.append(word)
    return output


def flatten_hierarchy(data: dict) -> list[dict]:
    """Create one searchable record per section; preserve page and asset metadata."""
    records = []
    pages = data.get("pages", {})

    if isinstance(pages, list):
        page_items = [(str(p.get("page_no", i + 1)), p) for i, p in enumerate(pages)]
    elif isinstance(pages, dict):
        page_items = list(pages.items())
    else:
        raise ValueError("Expected 'pages' to be a list or object in the hierarchy JSON.")

    def visit_section(section: dict, page_no: int, parent_heading: str = ""):
        heading = safe_text(section.get("heading")) or "Unsectioned content"
        full_heading = f"{parent_heading} > {heading}" if parent_heading else heading

        paragraphs = section.get("paragraphs", [])
        paragraph_texts = []
        for p in paragraphs if isinstance(paragraphs, list) else []:
            if isinstance(p, dict):
                t = safe_text(p.get("content") or p.get("text"))
            else:
                t = safe_text(p)
            if t:
                paragraph_texts.append(t)

        list_items = []
        for item in section.get("lists", []) if isinstance(section.get("lists"), list) else []:
            t = safe_text(item.get("content") if isinstance(item, dict) else item)
            if t:
                list_items.append(t)

        other_texts = []
        for item in section.get("other_content", []) if isinstance(section.get("other_content"), list) else []:
            if isinstance(item, dict):
                t = safe_text(item.get("content"))
                kind = safe_text(item.get("type"))
                if t:
                    other_texts.append(f"{kind}: {t}" if kind else t)

        images = []
        for image in section.get("images", []) if isinstance(section.get("images"), list) else []:
            if not isinstance(image, dict):
                continue
            images.append({
                "image_id": safe_text(image.get("image_id")),
                "path": safe_text(image.get("path")) or None,
                "caption": safe_text(image.get("caption")),
                "keywords": normalize_keywords(image.get("keywords")),
                "page_no": int(image.get("page_no", page_no) or page_no),
                "saved": bool(image.get("saved", True)),
            })

        tables = []
        for table in section.get("tables", []) if isinstance(section.get("tables"), list) else []:
            if not isinstance(table, dict):
                continue
            tables.append({
                "table_id": safe_text(table.get("table_id")),
                "caption": safe_text(table.get("caption")),
                "page_no": int(table.get("page_no", page_no) or page_no),
                "columns": table.get("columns", []),
                "rows": table.get("rows", []),
                "markdown": safe_text(table.get("markdown")),
                "csv_path": safe_text(table.get("csv_path")) or None,
            })

        content = "\n".join(paragraph_texts + list_items + other_texts).strip()
        asset_descriptions = []
        for image in images:
            asset_descriptions.append(
                f"Image {image['image_id']}: {image['caption']} "
                f"{' '.join(image['keywords'])}".strip()
            )
        for table in tables:
            asset_descriptions.append(
                f"Table {table['table_id']}: {table['caption']} "
                f"{table['markdown'][:1200]}".strip()
            )

        # Keep a record even if it contains only a figure/table and no paragraphs.
        if content or images or tables or heading != "Unsectioned content":
            stable = f"{page_no}|{full_heading}|{content}|{[x['image_id'] for x in images]}|{[x['table_id'] for x in tables]}"
            record_id = str(uuid.UUID(hashlib.sha1(stable.encode("utf-8")).hexdigest()[:32]))
            records.append({
                "record_id": record_id,
                "page_no": page_no,
                "heading": heading,
                "full_heading": full_heading,
                "content": content,
                "image_descriptions": asset_descriptions,
                "images": images,
                "tables": tables,
                "keywords": [],
            })

        children = section.get("subheadings", [])
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict) and not child.get("context_only", False):
                    visit_section(child, page_no, full_heading)

    for page_key, page in page_items:
        if not isinstance(page, dict):
            continue
        try:
            page_no = int(page.get("page_no", page_key))
        except (ValueError, TypeError):
            page_no = 1

        # Page-level material can optionally be included if your hierarchy uses it.
        sections = page.get("sections", [])
        if isinstance(sections, list):
            for section in sections:
                if isinstance(section, dict) and not section.get("context_only", False):
                    visit_section(section, page_no)

    # If no sections exist, fail clearly instead of creating an empty collection.
    if not records:
        raise ValueError("No section records found. Check the JSON 'pages' -> 'sections' structure.")
    return records


def generate_keywords(record: dict) -> list[str]:
    prompt = f"""
You are creating a semantic-search keyword index for an educational PDF.
Return ONLY valid JSON with this schema:
{{"keywords": ["phrase 1", "phrase 2"]}}

Generate 8-15 concise search phrases for the supplied section. Include:
- core concepts and technical terms
- abbreviations and full forms when supported
- synonyms and student-style question wording
- relevant image/diagram and table topics

Use only concepts supported by the supplied content/captions. Do not answer the topic.
Do not include generic words such as "explain" unless useful in a phrase.

Page: {record['page_no']}
Heading: {record['full_heading']}
Text:
{record['content'][:9000]}

Figures/tables:
{chr(10).join(record['image_descriptions'])[:5000]}
"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = genai.models.generate_content(
                model=KEYWORD_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                },
            )

            # Success: exit the retry loop.
            break

        except errors.APIError as exc:
            if exc.code == 503:
                print(
                    f"\nGemini is overloaded (503). "
                    f"Attempt {attempt}/{MAX_RETRIES}."
                )

                if attempt < MAX_RETRIES:
                    print(
                        f"Waiting {RETRY_WAIT_SECONDS} seconds "
                        "before retrying..."
                    )
                    time.sleep(RETRY_WAIT_SECONDS)
                else:
                    print("Maximum retries reached.")
                    raise

            else:
                # Don't retry unrelated API errors.
                raise



        
    print("waititng for 65s..")
    time.sleep(65)

    try:
        parsed = json.loads(response.text or "{}")
        keywords = normalize_keywords(parsed.get("keywords", []))
    except (json.JSONDecodeError, TypeError, AttributeError):
        keywords = []

    # Ensure the actual heading remains searchable.
    if record["full_heading"] and record["full_heading"].casefold() not in {
        x.casefold() for x in keywords
    }:
        keywords.insert(0, record["full_heading"])
    return keywords[:20]


def embed_text(text: str) -> list[float]:
    # Gemini Embedding 2 does not use task_type. Prefix the content to clarify intent.
    response = genai.models.embed_content(
        model=EMBED_MODEL,
        contents=f"Search keywords for an educational PDF section: {text}",
        config={"output_dimensionality": ANSWER_DIM},
    )
    if not response.embeddings:
        raise RuntimeError("Gemini returned no embedding.")
    values = response.embeddings[0].values
    return [float(x) for x in values]


def main():
    data = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    records = flatten_hierarchy(data)
    print(f"Loaded {len(records)} section records from {INPUT_JSON}")

    # Generate keywords once per record. Keep a reusable local index.
    for i, record in enumerate(records, start=1):
        print(f"[{i}/{len(records)}] Keywords: page {record['page_no']} — {record['heading']}")
        record["keywords"] = generate_keywords(record)

    INDEX_JSON.parent.mkdir(parents=True, exist_ok=True)
    INDEX_JSON.write_text(
        json.dumps({
            "source_pdf": data.get("source_pdf"),
            "record_count": len(records),
            "embedding_model": EMBED_MODEL,
            "embedding_dimensions": ANSWER_DIM,
            "records": records,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved keyword index: {INDEX_JSON}")

    # Create/recreate collection to prevent old points surviving re-indexing.
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)

    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=ANSWER_DIM,
            distance=models.Distance.COSINE,
        ),
    )

    points = []
    for i, record in enumerate(records, start=1):
        keyword_text = "\n".join([
            record["full_heading"],
            *record["keywords"],
        ])
        vector = embed_text(keyword_text)
        payload = {
            "record_id": record["record_id"],
            "page_no": record["page_no"],
            "heading": record["heading"],
            "full_heading": record["full_heading"],
            "content": record["content"],
            "keywords": record["keywords"],
            "images": record["images"],
            "tables": record["tables"],
            "source_pdf": data.get("source_pdf", ""),
        }
        points.append(models.PointStruct(
            id=record["record_id"],
            vector=vector,
            payload=payload,
        ))

        if len(points) >= BATCH_SIZE:
            qdrant.upsert(collection_name=COLLECTION, points=points, wait=True)
            print(f"Stored {i}/{len(records)} records in Qdrant")
            points = []

    if points:
        qdrant.upsert(collection_name=COLLECTION, points=points, wait=True)

    print(f"Done. Collection '{COLLECTION}' contains {len(records)} indexed section records.")
    print("Run retrieve_and_answer.py to ask questions.")


if __name__ == "__main__":
    main()
