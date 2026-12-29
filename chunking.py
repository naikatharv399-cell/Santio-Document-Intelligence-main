# %%
import os
import json
from pathlib import Path

# %%
from docling.document_converter import (DocumentConverter, PdfFormatOption)

# %%
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions


# %%
PDF_PATH = Path("WebTechnologyUnit1-Test.pdf")  # Change this to your PDF path
OUTPUT_DIR = Path("output")
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

OUTPUT_JSON = OUTPUT_DIR / "hierarchical_output.json"

# Optional Gemini image keyword generation.
# Set GEMINI_API_KEY in your environment to enable it.
USE_GEMINI = False
GEMINI_MODEL = "gemini-3.5-flash"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)



# %%

# ==========================================================
# OPTIONAL GEMINI KEYWORD GENERATION
# ==========================================================

gemini_client = None

if USE_GEMINI:
    from google import genai
    from PIL import Image

    gemini_client = genai.Client(
        api_key=""
    )


def generate_image_keywords(image_path, caption=""):
    """Generate searchable keywords for an extracted figure."""

    if gemini_client is None:
        return []

    try:
        from PIL import Image

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                (
                    "Analyze this figure from an educational PDF. "
                    "Return only a JSON array containing 5 to 10 "
                    "short, useful search keywords. Include the "
                    "diagram's subject, important components, and "
                    "technical concepts. Do not invent details. "
                    f"Caption: {caption or 'Not available'}"
                ),
                image,
            ],
        )

        raw = response.text or "[]"

        # Handle a response wrapped in a Markdown code fence.
        raw = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw.strip(),
            flags=re.IGNORECASE,
        )

        keywords = json.loads(raw)

        if isinstance(keywords, list):
            return [
                str(word).strip()
                for word in keywords
                if str(word).strip()
            ]

    except Exception as exc:
        print(f"Gemini keyword generation failed: {exc}")

    return []



# %%

# ==========================================================
# HELPERS
# ==========================================================

def safe_filename(text):
    """Convert text into a safe filename."""
    text = re.sub(r'[<>:"/\\|?*]', "_", str(text))
    return text[:70].strip(" ._") or "untitled"


def get_page_number(item):
    """Get the first page number from Docling provenance."""
    prov = getattr(item, "prov", None) or []

    if prov:
        return int(prov[0].page_no)

    return 1


def get_text(item):
    """Extract text without assuming every element has text."""
    return str(getattr(item, "text", "") or "").strip()


def get_caption(item, doc):
    """Read picture or table captions when available."""
    try:
        caption = item.caption_text(doc=doc)
        if caption:
            return str(caption).strip()
    except (AttributeError, TypeError, ValueError):
        pass

    # Fallback: follow caption references.
    captions = []

    for ref in getattr(item, "captions", []) or []:
        try:
            caption_item = doc.resolve_ref(ref)
            text = get_text(caption_item)
            if text:
                captions.append(text)
        except (AttributeError, TypeError, ValueError):
            continue

    return " ".join(captions)



# %%

# ==========================================================
# INITIALIZE DOCLING
# ==========================================================

pipeline_options = PdfPipelineOptions()
pipeline_options.generate_picture_images = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

print(f"Converting PDF: {PDF_PATH}")

result = converter.convert(str(PDF_PATH))
doc = result.document

# Preserve the original Docling representation as well.
doc.save_as_json(
    OUTPUT_DIR / "docling_document.json"
)

print("PDF conversion completed.")



# %%

# ==========================================================
# INITIALIZE HIERARCHICAL OUTPUT
# ==========================================================

pages = {}

for page_no in range(1, doc.num_pages() + 1):
    pages[str(page_no)] = {
        "page_no": page_no,
        "sections": [],
    }

# Active heading path in reading order.
heading_stack = []

# Keep references to the current page's section nodes.
page_heading_stacks = {}

figure_counter = 0
table_counter = 0


def get_page_stack(page_no):
    """Get the active heading path for this page."""
    key = str(page_no)

    if key not in page_heading_stacks:
        page_heading_stacks[key] = []

        # Carry heading context onto following pages.
        # Context nodes contain no duplicated content.
        parent = None

        for previous in heading_stack:
            node = {
                "heading": previous["heading"],
                "heading_level": previous["heading_level"],
                "subheadings": [],
                "paragraphs": [],
                "images": [],
                "tables": [],
                "lists": [],
                "other_content": [],
                "context_only": True,
            }

            if parent is None:
                pages[key]["sections"].append(node)
            else:
                parent["subheadings"].append(node)

            page_heading_stacks[key].append(node)
            parent = node

    return page_heading_stacks[key]


def create_section(title, level, page_no):
    """Create a section and attach it at the correct depth."""
    section = {
        "heading": title,
        "heading_level": level,
        "subheadings": [],
        "paragraphs": [],
        "images": [],
        "tables": [],
        "lists": [],
        "other_content": [],
    }

    stack = get_page_stack(page_no)

    while stack and stack[-1]["heading_level"] >= level:
        stack.pop()

    # Attach beneath the nearest shallower heading.
    if stack:
        stack[-1]["subheadings"].append(section)
    else:
        pages[str(page_no)]["sections"].append(section)

    stack.append(section)
    return section


def current_section(page_no):
    """Return the active section, creating a fallback if necessary."""
    stack = get_page_stack(page_no)

    if stack:
        return stack[-1]

    return create_section(
        title="Unsectioned content",
        level=0,
        page_no=page_no,
    )



# %%

# ==========================================================
# PROCESS DOCLING ELEMENTS IN READING ORDER
# ==========================================================

for item, tree_level in doc.iterate_items():
    label = str(item.label)
    page_no = get_page_number(item)

    # Ignore elements whose page number is not in the page map.
    if str(page_no) not in pages:
        pages[str(page_no)] = {
            "page_no": page_no,
            "sections": [],
        }

    text = get_text(item)

    # ------------------------------------------------------
    # HEADINGS
    # ------------------------------------------------------

    if label in ("TITLE", "SECTION_HEADER"):
        if not text:
            continue

        # Docling's heading level is preferred when available.
        heading_level = int(
            getattr(item, "level", 1) or 1
        )

        # Titles generally represent top-level sections.
        if label == "TITLE":
            heading_level = 1

        create_section(
            title=text,
            level=heading_level,
            page_no=page_no,
        )

    # ------------------------------------------------------
    # PARAGRAPHS AND OTHER TEXT
    # ------------------------------------------------------

    elif label in ("TEXT", "PARAGRAPH"):
        if text:
            current_section(page_no)["paragraphs"].append({
                "content": text,
                "page_no": page_no,
                "source_ref": str(
                    getattr(item, "self_ref", "")
                ),
            })

    # ------------------------------------------------------
    # LIST ITEMS
    # ------------------------------------------------------

    elif label in ("LIST_ITEM",):
        if text:
            current_section(page_no)["lists"].append({
                "content": text,
                "page_no": page_no,
                "source_ref": str(
                    getattr(item, "self_ref", "")
                ),
            })

    # ------------------------------------------------------
    # IMAGES / FIGURES / DIAGRAMS
    # ------------------------------------------------------

    elif label in ("PICTURE", "CHART"):
        figure_counter += 1

        caption = get_caption(item, doc)
        filename = (
            f"figure_{figure_counter:04d}.png"
        )
        image_path = FIGURES_DIR / filename

        saved = False

        try:
            image = item.get_image(doc)

            if image is not None:
                # Docling normally returns a PIL-compatible image.
                image.save(image_path)
                saved = True

        except Exception as exc:
            print(
                f"Could not save figure {figure_counter}: {exc}"
            )

        keywords = (
            generate_image_keywords(
                image_path, caption
            )
            if saved and USE_GEMINI
            else []
        )

        current_section(page_no)["images"].append({
            "image_id": f"figure_{figure_counter:04d}",
            "path": (
                str(image_path.as_posix())
                if saved else None
            ),
            "caption": caption,
            "keywords": keywords,
            "page_no": page_no,
            "source_ref": str(
                getattr(item, "self_ref", "")
            ),
            "saved": saved,
        })

    # ------------------------------------------------------
    # TABLES
    # ------------------------------------------------------

    elif label == "TABLE":
        table_counter += 1

        caption = get_caption(item, doc)
        table_id = f"table_{table_counter:04d}"

        table_record = {
            "table_id": table_id,
            "caption": caption,
            "page_no": page_no,
            "columns": [],
            "rows": [],
            "markdown": "",
            "source_ref": str(
                getattr(item, "self_ref", "")
            ),
        }

        try:
            dataframe = item.export_to_dataframe(doc=doc)

            table_record["columns"] = [
                str(column)
                for column in dataframe.columns
            ]

            # Convert cell values to JSON-safe strings.
            table_record["rows"] = [
                [
                    None if value is None else str(value)
                    for value in row
                ]
                for row in dataframe.values.tolist()
            ]

            table_record["markdown"] = (
                item.export_to_markdown(doc=doc)
            )

            csv_path = TABLES_DIR / f"{table_id}.csv"
            dataframe.to_csv(
                csv_path,
                index=False,
                encoding="utf-8-sig",
            )

            table_record["csv_path"] = (
                csv_path.as_posix()
            )

        except Exception as exc:
            print(
                f"Could not extract {table_id}: {exc}"
            )
            table_record["extraction_error"] = str(exc)

        current_section(page_no)["tables"].append(
            table_record
        )

    # ------------------------------------------------------
    # OTHER CONTENT TYPES
    # ------------------------------------------------------

    elif text and label not in (
        "CAPTION",
        "PAGE_HEADER",
        "PAGE_FOOTER",
        "PAGE_NUMBER",
    ):
        current_section(page_no)["other_content"].append({
            "type": label,
            "content": text,
            "page_no": page_no,
            "source_ref": str(
                getattr(item, "self_ref", "")
            ),
        })



# %%

# ==========================================================
# SAVE HIERARCHICAL JSON
# ==========================================================

output = {
    "source_pdf": PDF_PATH.name,
    "total_pages": doc.num_pages(),
    "total_figures": figure_counter,
    "total_tables": table_counter,
    "pages": pages,
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(
        output,
        file,
        ensure_ascii=False,
        indent=2,
    )

print("\nHierarchical extraction completed.")
print(f"Pages: {doc.num_pages()}")
print(f"Figures detected: {figure_counter}")
print(f"Tables detected: {table_counter}")
print(f"JSON: {OUTPUT_JSON.resolve()}")
print(f"Figures directory: {FIGURES_DIR.resolve()}")
print(f"Tables directory: {TABLES_DIR.resolve()}")


# %%


# %%
import re

def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def score_page(question, page):
    query_words = tokenize(question)

    fields = [
        page.get("heading", ""),
        " ".join(page.get("keywords", [])),
        " ".join(page.get("subtopics", [])),
        page.get("content", ""),
    ]

    score = 0

    for index, field in enumerate(fields):
        matched = query_words & tokenize(field)
        weight = [4, 3, 2, 1][index]
        score += len(matched) * weight

    # Reward matching the full phrase in the heading.
    heading = page.get("heading", "").lower()
    if question.lower().strip() in heading:
        score += 10

    return score


def search_pages(question, pages, top_k=3):
    ranked = sorted(
        pages,
        key=lambda page: score_page(question, page),
        reverse=True,
    )

    return [
        page for page in ranked[:top_k]
        if score_page(question, page) > 0
    ]


