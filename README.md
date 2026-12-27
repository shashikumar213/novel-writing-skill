# Novel Writing & Storytelling Skill (Antigravity)

An Antigravity skill for **master novel/webnovel storytelling craft** and **fine-tuning a custom Storytelling AI** from novel PDFs/EPUBs on Kaggle/Colab using Unsloth QLoRA (`Qwen2.5-7B-Instruct`).

## Install in Antigravity

Clone this repository into your global Antigravity skills directory:

```bash
git clone https://github.com/shashikumar213/novel-writing-skill.git ~/.gemini/config/skills/novel-writing
```

## Contents

- `SKILL.md` — Storytelling craft rules (hook-first openings, show-don't-tell reactions, escalation/reversal/payoff loops, dialogue voice, chapter cliffhangers) & training workflow.
- `scripts/build_storytelling_dataset.py` — Extracts chapters from *Library Of Heaven's Path* PDFs and generates storytelling craft training pairs.
- `scripts/build_all_stories_dataset.py` — Combines multiple novels (PDF + EPUB) into `storytelling_train.jsonl` and `storytelling_val.jsonl`.
- `scripts/train_storyteller_kaggle.ipynb` — Ready-to-run Kaggle GPU (`T4 x2` / `P100`) Unsloth QLoRA fine-tuning notebook.

## Kaggle Links

- **Dataset:** https://www.kaggle.com/datasets/kalkidev/lohp-storytelling-dataset
- **Training Notebook:** https://www.kaggle.com/code/kalkidev/train-storyteller-kaggle
