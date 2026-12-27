import glob
import html
import json
import os
import random
import re
import zipfile
from typing import List, Dict, Tuple

import pymupdf

from build_storytelling_dataset import (
    SYSTEM_PROMPT,
    clean_pdf_page_lines,
    reflow_paragraphs,
    extract_chapters_from_pdfs,
    chunk_paragraphs_by_words,
    extract_story_beats,
    make_example,
)

PDF_DIR = r"C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\pdfs"
EXTRA_DIR = r"C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\pdfs_extra"
OUT_DIR = r"C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\dataset"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_pdf_as_sections(pdf_path: str, book_name: str, skip_first_pages: int = 2) -> List[Dict]:
    """Extract a standard novel PDF into ~2500-word storytelling sections."""
    doc = pymupdf.open(pdf_path)
    all_paras: List[str] = []
    for i in range(skip_first_pages, len(doc)):
        lines = clean_pdf_page_lines(doc[i].get_text())
        paras = reflow_paragraphs(lines)
        all_paras.extend(paras)
    doc.close()

    # Group into ~2200-word sections so each section behaves like a chapter
    sections_text = chunk_paragraphs_by_words(all_paras, target_words=2000, max_words=2600)
    chapters: List[Dict] = []
    for idx, sec in enumerate(sections_text, 1):
        paras = [p for p in sec.split("\n\n") if p.strip()]
        if len(sec) > 500:
            chapters.append(
                {
                    "book": book_name,
                    "chapter": idx,
                    "title": f"{book_name} — Part {idx}",
                    "paragraphs": paras,
                    "text": sec,
                }
            )
    return chapters


def extract_epub_as_sections(epub_path: str, book_name: str) -> List[Dict]:
    """Extract text chapters from an EPUB file without extra dependencies."""
    chapters: List[Dict] = []
    chap_idx = 0
    with zipfile.ZipFile(epub_path) as z:
        html_files = sorted(
            n for n in z.namelist() if n.lower().endswith((".html", ".xhtml", ".htm"))
        )
        for fname in html_files:
            raw = z.read(fname).decode("utf-8", "ignore")
            # Strip style/script blocks first
            raw = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            # Turn block tags into paragraph breaks
            raw = re.sub(r"</?(?:p|div|h[1-6]|br|li)[^>]*>", "\n", raw, flags=re.I)
            text = re.sub(r"<[^>]+>", "", raw)
            text = html.unescape(text)
            paras = [
                re.sub(r"\s+", " ", p).strip()
                for p in text.splitlines()
                if len(p.strip()) > 20
            ]
            full = "\n\n".join(paras)
            if len(full) < 800:
                continue
            chap_idx += 1
            chapters.append(
                {
                    "book": book_name,
                    "chapter": chap_idx,
                    "title": f"{book_name} — Chapter {chap_idx}",
                    "paragraphs": paras,
                    "text": full,
                }
            )
    return chapters


def build_combined_dataset(all_books: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    examples: List[Dict] = []

    for ch in all_books:
        book = ch.get("book", "Library Of Heaven's Path")
        num = ch["chapter"]
        title = ch["title"]
        scenes = chunk_paragraphs_by_words(ch["paragraphs"], target_words=680, max_words=920)
        if not scenes:
            continue

        # 1. Hook & Opening Storytelling
        examples.append(
            make_example(
                f"Tell the opening scene of '{title}' ({book}) in an engaging, "
                f"immersive storytelling style. Establish the tension and character voice right away.",
                scenes[0],
            )
        )

        # 2. Scene-by-Scene Storytelling Continuation
        for i in range(1, len(scenes)):
            prev_tail = "\n\n".join(scenes[i - 1].split("\n\n")[-2:])
            if i == len(scenes) - 1:
                prompt = (
                    f"Continue telling the story from this moment. Build the tension, "
                    f"deliver the payoff, and end on a compelling chapter cliffhanger:\n\n{prev_tail}"
                )
            else:
                prompt = (
                    f"Continue telling this story smoothly. Keep the pacing sharp, "
                    f"dialogue natural, and reactions vivid:\n\n{prev_tail}"
                )
            examples.append(make_example(prompt, scenes[i]))

        # 3. Beat-to-Storytelling Expansion
        chosen_scene = scenes[len(scenes) // 2]
        beats = extract_story_beats(chosen_scene)
        if beats:
            examples.append(
                make_example(
                    f"Expand these story beats into a vivid, gripping storytelling scene "
                    f"({title}):\n{beats}",
                    chosen_scene,
                )
            )

    random.seed(42)
    random.shuffle(examples)
    val_size = max(150, int(len(examples) * 0.05))
    return examples[val_size:], examples[:val_size]


def main():
    print("1. Extracting Library Of Heaven's Path...")
    lohp = extract_chapters_from_pdfs(PDF_DIR)
    for ch in lohp:
        ch["book"] = "Library Of Heaven's Path"
    print(f"   LOHP chapters: {len(lohp)}")

    print("2. Extracting Gone Girl...")
    gone_girl = extract_pdf_as_sections(os.path.join(EXTRA_DIR, "Gone_Girl.pdf"), "Gone Girl", skip_first_pages=2)
    print(f"   Gone Girl sections: {len(gone_girl)}")

    print("3. Extracting The Boy in The Striped Pajamas...")
    pajamas = extract_pdf_as_sections(os.path.join(EXTRA_DIR, "Boy_In_Striped_Pajamas.pdf"), "The Boy in the Striped Pajamas", skip_first_pages=1)
    print(f"   Pajamas sections: {len(pajamas)}")

    print("4. Extracting The Lion, The Witch and The Wardrobe (EPUB)...")
    narnia = extract_epub_as_sections(os.path.join(EXTRA_DIR, "Narnia_Lion_Witch.epub"), "The Lion, the Witch and the Wardrobe")
    print(f"   Narnia chapters: {len(narnia)}")

    all_chapters = lohp + gone_girl + pajamas + narnia
    print(f"Total chapters/sections across all 4 books: {len(all_chapters)}")

    train_ex, val_ex = build_combined_dataset(all_chapters)
    train_path = os.path.join(OUT_DIR, "storytelling_train.jsonl")
    val_path = os.path.join(OUT_DIR, "storytelling_val.jsonl")

    for path, rows in ((train_path, train_ex), (val_path, val_ex)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(train_ex)} train examples -> {train_path}")
    print(f"Saved {len(val_ex)} val examples -> {val_path}")


if __name__ == "__main__":
    main()
