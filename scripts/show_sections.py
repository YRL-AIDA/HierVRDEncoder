import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sections_index.region_classifier import build_sections

MANIFEST = ROOT / "manifest"
PREVIEW = 70
TITLES = 4


def preview(text, limit=PREVIEW):
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def load_manifest():
    documents = pd.read_parquet(MANIFEST / "documents.parquet")
    blocks = pd.read_parquet(MANIFEST / "blocks.parquet")
    return documents, blocks


def doc_sections(doc_id, frame):
    ordered = frame.sort_values("reading_order", kind="stable")
    return ordered, build_sections(doc_id, ordered)


def print_summary(documents, blocks):
    known = set(documents["doc_id"])
    groups = {doc_id: frame for doc_id, frame in blocks.groupby("doc_id", sort=False)}
    for doc_id in sorted(known | set(groups)):
        frame = groups.get(doc_id)
        if frame is None or frame.empty:
            print(f"{doc_id}: нет блоков")
            continue
        _, sections = doc_sections(doc_id, frame)
        kinds = []
        if any(section["section_id"].endswith("section_preamble") for section in sections):
            kinds.append("preamble")
        if any(section["section_id"].endswith("section_default") for section in sections):
            kinds.append("default")
        titles = " | ".join(preview(section["title"], 40) for section in sections[:TITLES])
        if len(sections) > TITLES:
            titles += f" | … ещё {len(sections) - TITLES}"
        flags = f" [{' '.join(kinds)}]" if kinds else ""
        print(
            f"{doc_id}: блоков={len(frame)} разделов={len(sections)}{flags} "
            f"заголовки: {titles}"
        )


def print_document(doc_id, frame):
    ordered, sections = doc_sections(doc_id, frame)
    rows = {row["block_id"]: row for row in ordered.to_dict("records")}
    print(f"{doc_id}: блоков={len(ordered)} разделов={len(sections)}")
    for section in sections:
        indent = "  " * max(int(section.get("level", 0)) - 1, 0)
        parent = ""
        if section.get("parent_section_id"):
            parent = f" родитель={section['parent_section_id'].split('|')[-1]}"
        print(
            f"\n{indent}[{section['section_id'].split('|')[-1]}] "
            f"{preview(section['title'])} "
            f"порядок={section['start_order']}..{section['end_order']} "
            f"блоков={len(section['regions'])}{parent}"
        )
        for block_id in section["regions"]:
            row = rows.get(block_id)
            if row is None:
                print(f"{indent}  {block_id}: блок не найден")
                continue
            print(
                f"{indent}  p{int(row['page'])} o{int(row['reading_order'])} "
                f"{str(row['type']):<8} {preview(row.get('text', ''))}"
            )


def main():
    documents_path = MANIFEST / "documents.parquet"
    blocks_path = MANIFEST / "blocks.parquet"
    if not documents_path.exists() or not blocks_path.exists():
        print(f"нет манифеста: {MANIFEST}")
        print("сначала запусти: python scripts/build_manifest.py")
        return

    documents, blocks = load_manifest()
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    if not wanted:
        print_summary(documents, blocks)
        return

    frame = blocks[blocks["doc_id"] == wanted]
    if frame.empty:
        print(f"документ {wanted} не найден в манифесте")
        return
    print_document(wanted, frame)


if __name__ == "__main__":
    main()
