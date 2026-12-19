#!/usr/bin/env python3
"""
voc_tagger.py — Row-Level Auditable VOC Review Tagger (Zero-Math Guardrail)

Assigns a fixed schema to each 1-3 star review row WITHOUT letting the LLM guess
or summarize percentages. Validates every output row_id against the input CSV.

Supported providers:
  - mlx    : 100% free & offline on Apple Silicon via `mlx-lm`
  - ollama : 100% free & offline via local Ollama HTTP API
  - openai : Any OpenAI-compatible API (OpenAI, DeepSeek, OpenRouter, LM Studio)
  - gemini : Google Gemini REST API

Usage:
  uvx --from mlx-lm python voc_tagger.py data/public_dog_bowl_80_reviews.csv \
    --provider mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit \
    --out outputs/tagged_reviews.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

ALLOWED_TAGS = [
    "size_capacity",      # Too small, too large, misleading capacity / breed fit
    "durability_quality", # Broke, cracked, rusted, chewed apart, stripped screw, flimsy
    "slip_tipping",       # Slides on floor, tips over, spills water/food, bad grip
    "cleaning_odor",      # Hard to clean, rust/mold, traps water/food, chemical smell
    "design_usability",   # Too deep/shallow, dog won't use it, lid/insert too tight/loose
    "shipping_other",     # Damaged in transit, wrong item sent, missing part, other
]

SYSTEM_PROMPT = """You are a strict e-commerce VOC review tagger.
Classify each review row into EXACTLY ONE primary issue_tag from this fixed list:
- size_capacity: bowl is too small, too large, wrong cup volume, or doesn't fit the dog's breed/size
- durability_quality: broke, cracked, rusted, peeled, flimsy stand, stripped screw, chewed apart, poor build quality
- slip_tipping: slides across floor, tips over, spills food/water, weak suction or non-slip base
- cleaning_odor: hard to wash, traps water/mold/dirt, bad plastic/silicone odor, stains, dishwasher issues
- design_usability: dog refuses/scared to use, doesn't slow eating, lid/stand awkward, ears/nose don't fit
- shipping_other: arrived broken/dented, wrong color/size shipped, missing pieces, price/other

Output ONLY a valid JSON array where each element has exact keys:
{
  "row_id": "R-001",
  "issue_tag": "<one of the 6 allowed tags>",
  "scenario": "<short 2-4 word context, e.g. travel park, 70lb lab, water bowl, or N/A>",
  "pet_size": "<small | medium | large | N/A>",
  "exact_quote": "<verbatim <=14 word quote copied from the review>"
}

HARD RULES:
1. Return one object for EVERY input row_id. Do not drop, merge, or invent row_ids.
2. NEVER compute percentages, counts, or summaries.
3. Output raw JSON array only — no markdown fences, no commentary.
"""


def extract_json_array(raw: str) -> List[Dict]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    # Resilient per-object recovery when a single quote breaks array JSON
    objs = []
    for m in re.finditer(r"\{[^{}]+\}", text):
        try:
            objs.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            # Fallback key-value regex extraction
            block = m.group(0)
            rid_m = re.search(r'"row_id"\s*:\s*"([^"]+)"', block)
            tag_m = re.search(r'"issue_tag"\s*:\s*"([^"]+)"', block)
            sc_m = re.search(r'"scenario"\s*:\s*"([^"]*)"', block)
            ps_m = re.search(r'"pet_size"\s*:\s*"([^"]*)"', block)
            qt_m = re.search(r'"exact_quote"\s*:\s*"(.*)"\s*\}', block, re.S)
            if rid_m and tag_m:
                objs.append({
                    "row_id": rid_m.group(1),
                    "issue_tag": tag_m.group(1),
                    "scenario": sc_m.group(1) if sc_m else "N/A",
                    "pet_size": ps_m.group(1) if ps_m else "N/A",
                    "exact_quote": (qt_m.group(1).replace('"', "'")[:140]) if qt_m else "",
                })
    if not objs:
        raise ValueError(f"No recoverable JSON objects found in model output: {text[:240]}")
    return objs


class MlxBackend:
    def __init__(self, model_id: str):
        from mlx_lm import load, generate
        self._generate = generate
        print(f"[mlx] Loading local model: {model_id} ...", flush=True)
        t0 = time.time()
        self.model, self.tokenizer = load(model_id)
        print(f"[mlx] Loaded in {time.time() - t0:.1f}s", flush=True)

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 1600) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False,
        )


class OllamaBackend:
    def __init__(self, model_id: str, base_url: str = "http://127.0.0.1:11434"):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 1600) -> str:
        payload = json.dumps({
            "model": self.model_id,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["message"]["content"]


class OpenAIBackend:
    def __init__(self, model_id: str, base_url: str, api_key: str):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 1600) -> str:
        payload = json.dumps({
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def build_backend(provider: str, model_id: str, base_url: Optional[str] = None):
    if provider == "mlx":
        return MlxBackend(model_id)
    if provider == "ollama":
        return OllamaBackend(model_id, base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY env var for --provider openai")
        url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAIBackend(model_id, url, key)
    raise ValueError(f"Unsupported provider: {provider}")


def tag_batch(backend, batch: List[Dict], retries: int = 2) -> Dict[str, Dict]:
    lines = []
    for r in batch:
        t_clean = r["review_title"].replace('"', "'")
        b_clean = r["review_text"].replace('"', "'")
        lines.append(f'{r["row_id"]} | {r["rating"]}★ | {t_clean} — {b_clean}')
    user_prompt = "Tag every review row below into the fixed JSON array schema (use single quotes inside exact_quote):\n\n" + "\n".join(lines)

    expected_ids = {r["row_id"] for r in batch}
    for attempt in range(1, retries + 2):
        raw = backend.complete(SYSTEM_PROMPT, user_prompt, max_tokens=1600)
        try:
            items = extract_json_array(raw)
        except Exception as exc:
            if attempt > retries:
                raise
            print(f"  [retry {attempt}] parse error: {exc}", flush=True)
            continue

        parsed: Dict[str, Dict] = {}
        for item in items:
            rid = str(item.get("row_id", "")).strip()
            if rid not in expected_ids:
                continue
            tag = str(item.get("issue_tag", "shipping_other")).strip().lower()
            if tag not in ALLOWED_TAGS:
                tag = "shipping_other"
            pet_size = str(item.get("pet_size", "N/A")).strip().lower()
            if pet_size not in ("small", "medium", "large"):
                pet_size = "N/A"
            parsed[rid] = {
                "row_id": rid,
                "issue_tag": tag,
                "scenario": str(item.get("scenario", "N/A")).strip()[:40] or "N/A",
                "pet_size": pet_size,
                "exact_quote": str(item.get("exact_quote", "")).strip()[:140],
            }
        missing = expected_ids - set(parsed.keys())
        if not missing or attempt > retries:
            # Fill any remaining missing row via single-row retry fallback
            if missing and len(batch) > 1:
                for m_row in [r for r in batch if r["row_id"] in missing]:
                    sub = tag_batch(backend, [m_row], retries=1)
                    parsed.update(sub)
            return parsed
        print(f"  [retry {attempt}] missing {len(missing)} row_ids: {sorted(missing)}", flush=True)
    return {}


def main():
    ap = argparse.ArgumentParser(description="Row-level auditable VOC review tagger (zero AI math)")
    ap.add_argument("input_csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="mlx", choices=["mlx", "ollama", "openai"])
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.input_csv.open(encoding="utf-8")))
    print(f"[voc_tagger] input={args.input_csv.name} rows={len(rows)} batch_size={args.batch_size}", flush=True)

    backend = build_backend(args.provider, args.model, args.base_url)
    tagged_map: Dict[str, Dict] = {}
    t0 = time.time()

    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        bt0 = time.time()
        res = tag_batch(backend, batch)
        tagged_map.update(res)
        print(
            f"  batch {i // args.batch_size + 1}/{(len(rows) + args.batch_size - 1) // args.batch_size}: "
            f"tagged {len(res)}/{len(batch)} rows ({time.time() - bt0:.1f}s)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_id", "rating", "verified_purchase",
        "issue_tag", "scenario", "pet_size", "exact_quote",
        "review_title", "review_text",
    ]
    missing_total = 0
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            t = tagged_map.get(r["row_id"])
            if not t:
                missing_total += 1
                t = {"issue_tag": "shipping_other", "scenario": "N/A", "pet_size": "N/A", "exact_quote": r["review_text"][:80]}
            w.writerow({
                "row_id": r["row_id"],
                "rating": r["rating"],
                "verified_purchase": r.get("verified_purchase", ""),
                "issue_tag": t["issue_tag"],
                "scenario": t["scenario"],
                "pet_size": t["pet_size"],
                "exact_quote": t["exact_quote"],
                "review_title": r["review_title"],
                "review_text": r["review_text"],
            })

    print(
        json.dumps({
            "ok": True,
            "rows_in": len(rows),
            "rows_tagged": len(rows) - missing_total,
            "missing_fallback": missing_total,
            "elapsed_sec": round(time.time() - t0, 1),
            "out_csv": str(args.out),
        }, indent=2)
    )


if __name__ == "__main__":
    main()
