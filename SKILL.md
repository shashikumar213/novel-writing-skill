---
name: novel-writing
description: Master novel and webnovel storytelling craft (hooks, pacing, dialogue, tension, payoff loops, and chapter cliffhangers) plus the end-to-end pipeline to train/fine-tune a custom Storytelling AI from PDFs on Kaggle/Colab. Activate whenever the user asks to write novel chapters, craft stories in webnovel/progression-fantasy style, or train/expand a novel-writing AI model.
---

# Novel Writing & Storytelling Skill

This skill combines **storytelling craft** (how to *tell* a story so readers cannot stop turning pages) with the **custom AI fine-tuning pipeline** built from your novel PDFs.

---

## Part 1: Master Storytelling Craft (How to Tell a Story)

Never write dry summaries ("X went to the hall and defeated Y"). Tell the story scene-by-scene:

1. **Hook-First Openings**
   - Open *in media res*: mid-dialogue, mid-action, or with an immediate contradiction/problem.
   - Establish the protagonist's immediate stakes within the first 2–3 paragraphs.

2. **Show Through Action & Bystander Reaction**
   - Instead of stating *"He was extraordinarily skilled"*, show the environment reacting: stunned silence, dropped teacups, widening eyes, or an arrogant rival's smirk freezing.
   - Use sensory details (footsteps on stone, cold sweat, quiet breath, sharp glances).

3. **The Escalation → Reversal → Payoff Loop**
   - **Setup:** Clear goal or social/combat pressure.
   - **Escalation:** Skepticism, underestimation, or rising danger.
   - **Reversal:** Subtle competence or hidden insight revealed step by step.
   - **Payoff:** Crisp, satisfying resolution that shifts the power dynamic.

4. **Sharp Dialogue & Character Voice**
   - Keep dialogue punchy; break long speeches with physical beats (pouring tea, tapping a fan, narrowing eyes).
   - Let each character's rank, temperament, and hidden motive show in *how* they speak.

5. **Mandatory Chapter Cliffhangers**
   - End every chapter on forward momentum: a sudden arrival, an ominous discovery, a shocking test result, or a bold challenge.

---

## Part 2: Novel Storytelling AI Training Pipeline

Bundled scripts and notebooks are stored inside this skill at:
`C:\Users\veer\.gemini\config\skills\novel-writing\scripts\`
(and working workspace at `C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\`).

- **Kaggle Dataset:** `https://www.kaggle.com/datasets/kalkidev/lohp-storytelling-dataset`
- **Kaggle Training Notebook:** `https://www.kaggle.com/code/kalkidev/train-storyteller-kaggle`

### 1. Storytelling Dataset Builder (`build_storytelling_dataset.py`)
Instead of training on raw text alone, the dataset teaches **storytelling craft** using 4 task types per chapter:
- **Hook & Opening Scene:** Given chapter title/premise, write an engaging opening hook.
- **Smooth Pacing Continuation:** Given the previous scene tail, continue with natural dialogue and rising tension.
- **Cliffhanger & Payoff Ending:** Build tension and deliver the chapter's payoff + cliffhanger.
- **Beat-to-Storytelling Expansion:** Expand 3–4 structural story beats into vivid, immersive prose.

### 2. Training on Kaggle GPU (`train_storyteller_kaggle.ipynb`)
- **Base Model:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit QLoRA, `r=16`, `max_seq_length=2048`)
- **Accelerator:** Kaggle `GPU T4 x2` (with `CUDA_VISIBLE_DEVICES="0"`) or `P100`, Internet `ON`.
- **Input:** Attach Kaggle dataset containing `storytelling_train.jsonl` and `storytelling_val.jsonl`.
- **Output:** Saves LoRA adapter to `/kaggle/working/storyteller_lora_model` (and optional `q4_k_m` GGUF export for Ollama / LM Studio).

### 3. Adding New Books & Retraining
1. Place new novel PDFs in `C:\Users\veer\.gemini\antigravity\scratch\storytelling-ai\pdfs\`.
2. Run `build_storytelling_dataset.py` to regenerate `dataset\storytelling_train.jsonl` and `dataset\storytelling_val.jsonl`.
3. Update the Kaggle dataset and run `train_storyteller_kaggle.ipynb` (Save & Run All).
