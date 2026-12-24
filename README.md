# VOC Tag-Then-Count

> **Moved / 已迁移 (2026-12-24):** This project has been consolidated into the unified open-source Amazon seller tools monorepo:
> - Source: https://github.com/Martin075601/amazon-seller-tools/tree/main/voc-tag-count
> - Tools hub: https://martin075601.github.io/amazon-seller-tools/
>
> This repository is archived and read-only. Please use the monorepo for updates.


**Stop asking LLMs to guess review percentages.** Separate semantic tagging (AI) from exact counting (deterministic Python / spreadsheets) — 100% free & local on Apple Silicon (`mlx-lm`), Ollama, or any OpenAI-compatible API.

> **中文简介**：别再把几十上百条竞品差评直接贴给大模型问「各类痛点各占多少百分比」了。这套免费开源本地工具把**「AI 逐条打标（强校验行号、严禁算数）」**与**「Python / 表格确定性计数 + 离线交互看板」**彻底拆开，支持本机 Apple Silicon MLX / Ollama 免费离线跑，也支持任意 OpenAI 兼容接口。

**Video walkthrough**: [YouTube](https://www.youtube.com/watch?v=egwKlY-CNUo) (English) · [Bilibili](https://www.bilibili.com/video/BV14ZULzbE3E/) (中文) · More on [X](https://x.com/MartinCat754)

## Real Benchmark Receipt (80 Public 1–3★ Dog Bowl Reviews)

Same 80 real public reviews from [`McAuley-Lab/Amazon-Reviews-2023`](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (`Pet_Supplies`), same local model (`mlx-community/Qwen2.5-7B-Instruct-4bit`):

| Issue Category | Naive One-Shot LLM Claim | Deterministic Tag-Then-Count (80/80) | Observed Drift |
|---|---:|---:|---:|
| **Durability & Build Quality** (`durability_quality`) | 23.0% (#2) | **35.0% (28/80 — Real #1)** | **-12.0 pp** |
| **Size & Capacity Mismatch** (`size_capacity`) | **45.0% (Wrong #1)** | 31.2% (25/80 — Real #2) | **+13.8 pp** |
| **Design & Usability** (`design_usability`) | 5.0% (#5) | **22.5% (18/80 — Real #3)** | **-17.5 pp** |
| **Cleaning, Odor & Mold** (`cleaning_odor`) | 10.0% (#4) | 5.0% (4/80 — Real #4) | +5.0 pp |
| **Slipping, Tipping & Spills** (`slip_tipping`) | 13.0% (Wrong #3) | 3.8% (3/80 — Real #5) | **+9.2 pp** |
| **Shipping & Other** (`shipping_other`) | 4.0% (#6) | 2.5% (2/80 — Real #6) | +1.5 pp |

Why the Naive LLM failed: rows `R-001` through `R-004` happened to be sizing complaints (primacy bias), middle rows got diluted ("lost in the middle"), and autoregressive models predict plausible integers summing to 100 rather than counting rows.

## Quickstart (3 Commands)

### 1. Apple Silicon Local & 100% Free (`mlx-lm`)
```bash
uvx --from mlx-lm python voc_tagger.py data/public_dog_bowl_80_reviews.csv \
  --provider mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --out outputs/tagged_reviews.csv

python3 voc_count.py outputs/tagged_reviews.csv \
  --lang en \
  --out-csv outputs/voc_summary.csv \
  --out-html outputs/voc_dashboard.html
```

*(Pass `--lang zh` for a 100% Chinese dashboard.)*

### 2. Local Free via Ollama
```bash
python3 voc_tagger.py data/public_dog_bowl_80_reviews.csv \
  --provider ollama --model qwen2.5:7b \
  --out outputs/tagged_reviews.csv
```

### 3. Any OpenAI-Compatible API (OpenAI / DeepSeek / OpenRouter)
```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
python3 voc_tagger.py data/public_dog_bowl_80_reviews.csv \
  --provider openai --model gpt-4o-mini \
  --out outputs/tagged_reviews.csv
```

### Reproduce the Full Benchmark
```bash
uvx --from mlx-lm python benchmark_naive_vs_pipeline.py data/public_dog_bowl_80_reviews.csv \
  --provider mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --out-dir outputs
```

## License
MIT — free to fork, modify, and use on your own product categories.
