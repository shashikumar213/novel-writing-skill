import glob
import json
import os
import random
import re
from typing import List, Dict, Tuple

import pymupdf  # PyMuPDF

PDF_DIR = r"C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\pdfs"
OUT_DIR = r"C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\dataset"
os.makedirs(OUT_DIR, exist_ok=True)

SYSTEM_PROMPT = (
    "You are a master fiction storyteller. You tell stories with gripping hooks, "
    "vivid sensory details, natural character dialogue, sharp pacing, escalating tension, "
    "and compelling chapter cliffhangers. Show through action and reaction rather than "
    "dry summary."
)

CHAPTER_START_RE = re.compile(r"^(?:Chapter\s+)?(\d{1,4})\s+([A-Z\"“‘'\[].+)$")


def clean_pdf_page_lines(text: str) -> List[str]:
    """Split page text into stripped lines, removing common noise."""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            lines.append("")
            continue
        # Skip standalone page numbers or common translator/watermark footers
        if re.fullmatch(r"\d{1,4}", s):
            continue
        if any(
            bad in s.lower()
            for bad in (
                "novelfull",
                "wuxiaworld",
                "read light novel",
                "library of heaven's path",
                "translator:",
                "editor:",
            )
        ) and len(s) < 90:
            continue
        lines.append(s)
    return lines


def reflow_paragraphs(lines: List[str]) -> List[str]:
    """Merge soft-wrapped PDF lines into clean paragraphs."""
    paragraphs: List[str] = []
    buf: List[str] = []

    def flush():
        if buf:
            joined = " ".join(buf)
            joined = re.sub(r"\s{2,}", " ", joined).strip()
            if joined:
                paragraphs.append(joined)
            buf.clear()

    for line in lines:
        if not line:
            flush()
            continue
        if buf:
            prev = buf[-1]
            # Start a new paragraph if previous line ended a sentence/quote cleanly
            # and current line looks like a new dialogue or paragraph start.
            ends_sentence = prev.endswith((".", "!", "?", "”", '"', "…", "—"))
            starts_dialogue = line.startswith(("“", '"', "‘", "'", "—"))
            if ends_sentence and (starts_dialogue or len(prev) < 48):
                flush()
        buf.append(line)
    flush()
    return paragraphs


def extract_chapters_from_pdfs(pdf_dir: str) -> List[Dict]:
    """Extract ordered chapters from all LOHP PDFs."""
    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "LOHP_*.pdf")))
    chapters: List[Dict] = []
    current_num = None
    current_title = None
    current_lines: List[str] = []

    def save_current():
        nonlocal current_num, current_title, current_lines
        if current_num is not None and current_lines:
            paras = reflow_paragraphs(current_lines)
            full_text = "\n\n".join(paras)
            if len(full_text) > 400:
                chapters.append(
                    {
                        "chapter": current_num,
                        "title": current_title,
                        "paragraphs": paras,
                        "text": full_text,
                    }
                )
        current_num = None
        current_title = None
        current_lines = []

    for pdf_path in pdf_files:
        doc = pymupdf.open(pdf_path)
        for page in doc:
            lines = clean_pdf_page_lines(page.get_text())
            non_empty = [l for l in lines if l]
            if not non_empty:
                continue

            first_line = non_empty[0]
            m = CHAPTER_START_RE.match(first_line)
            if m:
                chap_num = int(m.group(1))
                # Sanity check: chapter numbers should progress reasonably
                if current_num is None or abs(chap_num - current_num) <= 50:
                    save_current()
                    current_num = chap_num
                    title_part = m.group(2).strip()
                    idx = lines.index(first_line)
                    # Handle 2-line chapter titles (e.g. "3 Imperfections in Heaven’s\nPath")
                    rest = lines[idx + 1 :]
                    if (
                        rest
                        and rest[0]
                        and len(rest[0]) < 35
                        and not rest[0].startswith(("“", '"'))
                        and not rest[0].endswith((".", "!", "?", "”", '"'))
                    ):
                        title_part = f"{title_part} {rest[0].strip()}"
                        rest = rest[1:]
                    current_title = title_part
                    current_lines.extend(rest)
                    continue

            if current_num is not None:
                current_lines.extend(lines)

        doc.close()

    save_current()
    return chapters


def chunk_paragraphs_by_words(
    paras: List[str], target_words: int = 700, max_words: int = 950
) -> List[str]:
    """Group paragraphs into coherent storytelling scenes."""
    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0
    for p in paras:
        w = len(p.split())
        if cur and cur_words + w > max_words:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_words = w
        else:
            cur.append(p)
            cur_words += w
            if cur_words >= target_words:
                chunks.append("\n\n".join(cur))
                cur = []
                cur_words = 0
    if cur:
        if chunks and cur_words < 180:
            chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def extract_story_beats(scene_text: str) -> str:
    """Extract concise structural beats from a scene for beat-to-story training."""
    paras = [p.strip() for p in scene_text.split("\n\n") if p.strip()]
    if len(paras) < 3:
        return ""
    opening = paras[0].split(".")[0].strip()
    dialogue_lines = [p for p in paras if "“" in p or '"' in p]
    mid_beat = dialogue_lines[len(dialogue_lines) // 2] if dialogue_lines else paras[len(paras) // 2]
    mid_beat = mid_beat[:180].rstrip() + ("..." if len(mid_beat) > 180 else "")
    closing = paras[-1][:180].rstrip() + ("..." if len(paras[-1]) > 180 else "")
    return (
        f"- Opening situation: {opening}\n"
        f"- Key interaction / turning point: {mid_beat}\n"
        f"- Scene payoff / hook: {closing}"
    )


def make_example(user_prompt: str, assistant_response: str) -> Dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ]
    }


def build_dataset(chapters: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    examples: List[Dict] = []

    for ch in chapters:
        num = ch["chapter"]
        title = ch["title"]
        scenes = chunk_paragraphs_by_words(ch["paragraphs"], target_words=680, max_words=920)
        if not scenes:
            continue

        # 1. Hook & Opening Storytelling
        examples.append(
            make_example(
                f"Tell the opening scene of Chapter {num} ('{title}') in an engaging, "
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

        # 3. Beat-to-Storytelling Expansion (sample 1 scene per chapter to keep dataset balanced)
        chosen_scene = scenes[len(scenes) // 2]
        beats = extract_story_beats(chosen_scene)
        if beats:
            examples.append(
                make_example(
                    f"Expand these story beats into a vivid, gripping storytelling scene "
                    f"(Chapter {num}: {title}):\n{beats}",
                    chosen_scene,
                )
            )

    random.seed(42)
    random.shuffle(examples)
    val_size = max(100, int(len(examples) * 0.05))
    return examples[val_size:], examples[:val_size]


def main():
    print("Extracting chapters from PDFs...")
    chapters = extract_chapters_from_pdfs(PDF_DIR)
    print(f"Extracted {len(chapters)} chapters.")

    # Save clean chapters JSONL as a reference corpus too
    chapters_path = os.path.join(OUT_DIR, "chapters_clean.jsonl")
    with open(chapters_path, "w", encoding="utf-8") as f:
        for ch in chapters:
            f.write(
                json.dumps(
                    {"chapter": ch["chapter"], "title": ch["title"], "text": ch["text"]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    train_ex, val_ex = build_dataset(chapters)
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
