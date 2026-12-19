#!/usr/bin/env python3
"""
benchmark_naive_vs_pipeline.py — Real Reproducible Experiment:
Compare (A) Naive One-Shot LLM Percentage Summary vs (B) Row-Level Tag-Then-Count
on the EXACT same 80 public 1-3 star dog bowl reviews using the EXACT same local model.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

from voc_tagger import ALLOWED_TAGS, build_backend, tag_batch
from voc_count import TAG_LABELS, build_summary, render_dashboard_html

NAIVE_SYSTEM = """You are an Amazon e-commerce analyst.
Read all 80 negative customer reviews below and return ONLY a JSON object with exact percentage shares (summing to 100%) across these exact 6 categories:
- size_capacity
- durability_quality
- slip_tipping
- cleaning_odor
- design_usability
- shipping_other

Format:
{
  "percentages": {
    "size_capacity": <number>,
    "durability_quality": <number>,
    "slip_tipping": <number>,
    "cleaning_odor": <number>,
    "design_usability": <number>,
    "shipping_other": <number>
  },
  "claimed_total_reviews_read": <integer>,
  "top_takeaway": "<1 sentence>"
}
Output raw JSON only."""


def extract_json_obj(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    s = text.find("{")
    e = text.rfind("}")
    if s < 0 or e <= s:
        raise ValueError(f"No JSON object found: {text[:240]}")
    return json.loads(text[s : e + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--provider", default="mlx", choices=["mlx", "ollama", "openai"])
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.input_csv.open(encoding="utf-8")))
    backend = build_backend(args.provider, args.model)

    # --- RUN A: Naive One-Shot LLM Percentage Summary (cached if already run) ---
    naive_cache = args.out_dir / "naive_cache.json"
    if naive_cache.exists():
        nc = json.loads(naive_cache.read_text(encoding="utf-8"))
        naive_raw, naive_elapsed = nc["raw"], nc["elapsed"]
        print(f"\n[Run A · Naive] Loaded cached one-shot output ({naive_elapsed}s).", flush=True)
    else:
        print(f"\n[Run A · Naive] Feeding all {len(rows)} reviews in one shot...", flush=True)
        t0 = time.time()
        blob = "\n".join(f'{r["row_id"]} ({r["rating"]}★): {r["review_title"]} — {r["review_text"]}' for r in rows)
        naive_raw = backend.complete(NAIVE_SYSTEM, f"Analyze these {len(rows)} reviews:\n\n{blob}", max_tokens=500)
        naive_elapsed = round(time.time() - t0, 1)
        naive_cache.write_text(json.dumps({"raw": naive_raw, "elapsed": naive_elapsed}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Run A · Naive] Finished in {naive_elapsed}s. Raw:\n{naive_raw[:600]}", flush=True)
    naive_obj = extract_json_obj(naive_raw)
    naive_pcts = naive_obj.get("percentages", {})

    # --- RUN B: Row-Level Tag-Then-Count Pipeline (with incremental checkpoint) ---
    print(f"\n[Run B · Pipeline] Row-by-row strict tagging (batch={args.batch_size})...", flush=True)
    cache_path = args.out_dir / "tagged_cache.json"
    tagged_map = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    t1 = time.time()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        if all(r["row_id"] in tagged_map for r in batch):
            continue
        bt0 = time.time()
        res = tag_batch(backend, batch)
        tagged_map.update(res)
        cache_path.write_text(json.dumps(tagged_map, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  batch {i // args.batch_size + 1}/{(len(rows) + args.batch_size - 1) // args.batch_size}: {len(res)}/{len(batch)} ({time.time()-bt0:.1f}s)", flush=True)
    pipe_elapsed = round(time.time() - t1, 1)

    tagged_rows = []
    for r in rows:
        t = tagged_map.get(r["row_id"], {"issue_tag": "shipping_other", "scenario": "N/A", "pet_size": "N/A", "exact_quote": r["review_text"][:80]})
        tagged_rows.append({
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

    tagged_csv = args.out_dir / "tagged_reviews.csv"
    with tagged_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tagged_rows[0].keys()))
        w.writeheader()
        w.writerows(tagged_rows)

    summary = build_summary(tagged_rows)
    real_map = {s["issue_tag"]: s for s in summary}

    comparison = []
    naive_sum = 0.0
    max_abs_drift = 0.0
    for tag in ALLOWED_TAGS:
        zh_lbl, en_lbl = TAG_LABELS[tag]
        real_s = real_map.get(tag, {"count": 0, "share_pct": 0.0})
        nv = naive_pcts.get(tag)
        nv_f = float(nv) if nv is not None else None
        if nv_f is not None:
            naive_sum += nv_f
            drift = round(nv_f - real_s["share_pct"], 1)
            max_abs_drift = max(max_abs_drift, abs(drift))
        else:
            drift = None
        comparison.append({
            "issue_tag": tag,
            "label_zh": zh_lbl,
            "label_en": en_lbl,
            "naive_pct": nv_f,
            "real_count": real_s["count"],
            "real_pct": real_s["share_pct"],
            "drift_pp": drift,
        })
    comparison.sort(key=lambda x: -x["real_count"])

    receipt = {
        "dataset": args.input_csv.name,
        "total_reviews": len(rows),
        "model": args.model,
        "provider": args.provider,
        "naive_elapsed_sec": naive_elapsed,
        "pipeline_elapsed_sec": pipe_elapsed,
        "naive_raw_response": naive_raw,
        "naive_claimed_total": naive_obj.get("claimed_total_reviews_read"),
        "naive_sum_pct": round(naive_sum, 1),
        "max_abs_drift_pp": round(max_abs_drift, 1),
        "comparison": comparison,
    }
    receipt_path = args.out_dir / "benchmark_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write summary CSV & interactive HTML dashboard with drift chart
    summary_csv = args.out_dir / "voc_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["issue_tag", "label_zh", "label_en", "count", "share_pct", "one_star_count", "one_star_pct", "sample_row_ids"])
        w.writeheader()
        for s in summary:
            w.writerow({k: s[k] for k in w.fieldnames})

    dash_html = args.out_dir / "voc_dashboard.html"
    dash_html.write_text(
        render_dashboard_html(tagged_rows, summary, receipt, "Public Dog Bowl 1–3★ VOC Audit (80 Real Reviews)"),
        encoding="utf-8",
    )

    print("\n=== BENCHMARK RECEIPT ===")
    for c in comparison:
        print(f"  {c['issue_tag']:20s} | Naive={str(c['naive_pct']):>5s}% | Real={c['real_pct']:5.1f}% ({c['real_count']:2d}/{len(rows)}) | Drift={c['drift_pp']:+5.1f} pp")
    print(f"  Naive sum={receipt['naive_sum_pct']}% | Max abs error={receipt['max_abs_drift_pp']} pp")
    print(f"  Dashboard: {dash_html}")


if __name__ == "__main__":
    main()
