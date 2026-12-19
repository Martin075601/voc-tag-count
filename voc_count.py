#!/usr/bin/env python3
"""
voc_count.py — Deterministic Spreadsheet-Grade VOC Counter + Offline HTML Dashboard

Reads `tagged_reviews.csv` produced by `voc_tagger.py` and computes 100% exact,
auditable frequencies (ZERO LLM math). Outputs:
  1. `voc_summary.csv`     — Excel-ready breakdown with exact counts, %, 1★ share, and sample row_ids
  2. `voc_dashboard.html`  — Standalone bilingual offline dashboard with tag filters, row-ID evidence,
                             and optional Naive-LLM vs Real-Count drift comparison chart!
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

TAG_LABELS = {
    "size_capacity": ("尺码 / 容量不符", "Size & Capacity Mismatch"),
    "durability_quality": ("质量 / 耐咬破损", "Durability & Build Quality"),
    "slip_tipping": ("防滑位移 / 打翻漏水", "Slipping, Tipping & Spills"),
    "cleaning_odor": ("清洗难 / 异味发霉", "Cleaning, Odor & Mold"),
    "design_usability": ("结构设计 / 狗狗拒用", "Design & Usability"),
    "shipping_other": ("物流破损 / 发错 / 其他", "Shipping & Other"),
}


def build_summary(rows: List[Dict]) -> List[Dict]:
    total = len(rows)
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["issue_tag"]].append(r)

    summary = []
    for tag, items in sorted(by_tag.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        cnt = len(items)
        one_star = sum(1 for x in items if str(x.get("rating")) == "1")
        zh_lbl, en_lbl = TAG_LABELS.get(tag, (tag, tag))
        sample_ids = ", ".join(x["row_id"] for x in items[:5])
        top_quotes = [f'[{x["row_id"]} · {x["rating"]}★] {x["exact_quote"]}' for x in items[:3]]
        summary.append({
            "issue_tag": tag,
            "label_zh": zh_lbl,
            "label_en": en_lbl,
            "count": cnt,
            "share_pct": round((cnt / total) * 100, 1) if total else 0.0,
            "one_star_count": one_star,
            "one_star_pct": round((one_star / cnt) * 100, 1) if cnt else 0.0,
            "sample_row_ids": sample_ids,
            "top_quotes": top_quotes,
        })
    return summary


def render_dashboard_html(
    rows: List[Dict],
    summary: List[Dict],
    benchmark: Optional[Dict],
    title_text: str,
    lang: str = "en",
) -> str:
    is_zh = lang == "zh"
    total = len(rows)
    stars = Counter(str(r.get("rating", "")) for r in rows)
    pet_sizes = Counter(r.get("pet_size", "N/A") for r in rows)
    data_payload = {
        "lang": lang,
        "total": total,
        "stars": dict(stars),
        "pet_sizes": dict(pet_sizes),
        "summary": summary,
        "rows": rows,
        "benchmark": benchmark,
    }
    ui = {
        "eyebrow": "VOC 先打标再计数 · 100% 可溯源确定性统计" if is_zh else "VOC Tag-Then-Count · 100% Auditable Row Counts",
        "sub": "AI 只负责按固定字段逐条打标留行号；Python / 表格负责 100% 精确算数，彻底告别瞎猜占比。" if is_zh else "AI tags each row with fixed fields & row_id; Python/Excel counts exact frequencies — zero guessed percentages.",
        "h_bars": "确定性痛点分布（点击任意条形筛选原话）" if is_zh else "Deterministic Issue Breakdown (Click to Filter Rows)",
        "h_drift": "同源抓包：直接问 AI 占比 vs 逐条实算" if is_zh else "Naive One-Shot LLM % vs Real Deterministic Count",
        "h_rows": "逐条可溯源原话审计表" if is_zh else "Row-Level Audit Trail",
        "rows_unit": "条" if is_zh else "rows",
        "th": ["行号", "星级", "问题标签", "使用场景", "犬型", "原话摘录与完整评论"] if is_zh else ["Row ID", "Star", "Issue Tag", "Scenario", "Pet Size", "Verbatim Quote & Full Review"],
        "drift_cols": ["痛点维度", "AI 直接估算", "逐条实算", "误差"] if is_zh else ["Category", "Naive LLM Claim", "Real Row Count", "Drift"],
        "kpis": ["1–3★ 差评总数", "1★ 严重差评", "第 1 痛点占比", "固定标签桶"] if is_zh else ["Total 1–3★ Reviews", "1★ Severe Reviews", "Top #1 Issue Share", "Fixed Tag Buckets"],
        "all_lbl": "全部" if is_zh else "All",
        "drift_foot": "AI 直接估算总和：{sum}% · 单类最大偏差：{max} pp · 模型：{model}" if is_zh else "Naive LLM claimed sum: {sum}% · Max single-category error: {max} pp · Model: {model}",
    }
    return f"""<!doctype html>
<html lang="{"zh-CN" if is_zh else "en"}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(title_text)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "SF Pro Display", sans-serif;
    background: #f5f3ee; color: #16181d; padding: 24px 32px; line-height: 1.5;
  }}
  .wrap {{ max-width: 1340px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .hero {{
    background: #ffffff; border: 1.5px solid rgba(22,24,29,0.08); border-radius: 22px;
    padding: 24px 30px; display: flex; justify-content: space-between; align-items: center; gap: 24px;
    box-shadow: 0 12px 32px rgba(17,19,24,0.05);
  }}
  .eyebrow {{ display: inline-block; background: rgba(47,125,109,0.12); color: #1d6b58; font-size: 13px; font-weight: 800; padding: 5px 12px; border-radius: 999px; margin-bottom: 8px; }}
  h1 {{ font-size: 25px; font-weight: 900; color: #111318; }}
  .sub {{ color: #525a66; font-size: 14px; margin-top: 4px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(112px, 1fr)); gap: 12px; flex-shrink: 0; }}
  .kpi {{ background: #f8f7f3; border: 1px solid rgba(22,24,29,0.08); border-radius: 16px; padding: 14px 16px; text-align: center; }}
  .kpi-num {{ font-size: 28px; font-weight: 900; color: #ff5d2a; line-height: 1.1; }}
  .kpi-lbl {{ font-size: 12px; font-weight: 700; color: #5b6270; margin-top: 4px; white-space: nowrap; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.12fr 1fr; gap: 20px; }}
  .card {{
    background: #ffffff; border: 1.5px solid rgba(22,24,29,0.08); border-radius: 22px;
    padding: 22px 26px; box-shadow: 0 10px 28px rgba(17,19,24,0.04);
  }}
  .card h2 {{ font-size: 18px; font-weight: 900; margin-bottom: 14px; color: #111318; }}
  .bar-row {{ margin-bottom: 12px; cursor: pointer; padding: 8px 10px; border-radius: 12px; transition: background 0.15s; }}
  .bar-row:hover, .bar-row.active {{ background: #edf8f3; outline: 1.5px solid #2f7d6d; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 14px; font-weight: 700; margin-bottom: 6px; }}
  .bar-track {{ height: 14px; background: #edeae3; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, #2f7d6d, #10b981); border-radius: 999px; }}
  .drift-row {{ display: grid; grid-template-columns: 180px 92px 1fr 94px; gap: 10px; align-items: center; padding: 10px 12px; border-radius: 12px; background: #faf9f6; margin-bottom: 8px; font-size: 13px; }}
  .drift-head {{ background: #16181d; color: #fff; font-weight: 800; }}
  .badge-err {{ background: #fee2e2; color: #b91c1c; font-weight: 800; padding: 3px 9px; border-radius: 999px; text-align: center; }}
  .badge-ok {{ background: #dcfce7; color: #166534; font-weight: 800; padding: 3px 9px; border-radius: 999px; text-align: center; }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .pill {{
    border: 1.5px solid rgba(22,24,29,0.12); background: #fff; color: #242933;
    border-radius: 999px; padding: 6px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
  }}
  .pill.active {{ background: #16181d; color: #fff; border-color: #16181d; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ text-align: left; background: #16181d; color: #fff; padding: 10px 12px; font-weight: 800; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #ece9e1; vertical-align: top; }}
  tr:hover td {{ background: #faf9f5; }}
  .tag-chip {{ display: inline-block; background: rgba(47,125,109,0.12); color: #1d6b58; font-weight: 800; padding: 3px 9px; border-radius: 8px; font-size: 12px; white-space: nowrap; }}
  .star-chip {{ display: inline-block; background: #fff3ed; color: #c83e1d; font-weight: 800; padding: 2px 8px; border-radius: 8px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <div class="eyebrow">{html.escape(ui["eyebrow"])}</div>
      <h1>{html.escape(title_text)}</h1>
      <div class="sub">{html.escape(ui["sub"])}</div>
    </div>
    <div class="kpis" id="kpis"></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>{html.escape(ui["h_bars"])}</h2>
      <div id="bars"></div>
    </div>
    <div class="card" id="drift-card">
      <h2>{html.escape(ui["h_drift"])}</h2>
      <div id="drift"></div>
    </div>
  </div>

  <div class="card">
    <h2>{html.escape(ui["h_rows"])} (<span id="row-count"></span> {html.escape(ui["rows_unit"])})</h2>
    <div class="filters" id="filters"></div>
    <table>
      <thead>
        <tr>
          <th style="width:76px;">{html.escape(ui["th"][0])}</th>
          <th style="width:64px;">{html.escape(ui["th"][1])}</th>
          <th style="width:170px;">{html.escape(ui["th"][2])}</th>
          <th style="width:130px;">{html.escape(ui["th"][3])}</th>
          <th style="width:80px;">{html.escape(ui["th"][4])}</th>
          <th>{html.escape(ui["th"][5])}</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {json.dumps(data_payload, ensure_ascii=False)};
const UI = {json.dumps(ui, ensure_ascii=False)};
const IS_ZH = DATA.lang === "zh";
let activeTag = "ALL";
const TAG_TEXT = Object.fromEntries(DATA.summary.map(s => [s.issue_tag, IS_ZH ? s.label_zh : s.label_en]));

function renderKpis() {{
  const top = DATA.summary[0] || {{ share_pct: 0 }};
  const items = [
    [DATA.total, UI.kpis[0]],
    [(DATA.stars["1"] || 0), UI.kpis[1]],
    [top.share_pct + "%", UI.kpis[2]],
    [DATA.summary.length, UI.kpis[3]],
  ];
  document.getElementById("kpis").innerHTML = items.map(([n, l]) =>
    `<div class="kpi"><div class="kpi-num">${{n}}</div><div class="kpi-lbl">${{l}}</div></div>`
  ).join("");
}}

function renderBars() {{
  const el = document.getElementById("bars");
  el.innerHTML = DATA.summary.map(s => `
    <div class="bar-row ${{activeTag === s.issue_tag ? "active" : ""}}" data-tag="${{s.issue_tag}}" onclick="setTag('${{s.issue_tag}}')">
      <div class="bar-head">
        <span>${{IS_ZH ? s.label_zh : s.label_en}}</span>
        <span>${{s.count}} ${{UI.rows_unit}} (${{s.share_pct}}%) · 1★: ${{s.one_star_count}}</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(4, s.share_pct)}}%"></div></div>
    </div>
  `).join("");
}}

function renderDrift() {{
  const el = document.getElementById("drift");
  if (!DATA.benchmark || !DATA.benchmark.comparison) {{
    el.innerHTML = `<p style="color:#5b6270;font-size:14px;">Run benchmark_naive_vs_pipeline.py to populate drift comparison.</p>`;
    return;
  }}
  const cmp = DATA.benchmark.comparison;
  let htmlStr = `<div class="drift-row drift-head">${{UI.drift_cols.map(c => `<div>${{c}}</div>`).join("")}}</div>`;
  for (const c of cmp) {{
    const errClass = Math.abs(c.drift_pp) >= 5 ? "badge-err" : "badge-ok";
    const sign = c.drift_pp > 0 ? "+" : "";
    htmlStr += `<div class="drift-row">
      <div><strong>${{IS_ZH ? c.label_zh : c.label_en}}</strong></div>
      <div>${{c.naive_pct !== null ? c.naive_pct + "%" : "N/A"}}</div>
      <div><strong>${{c.real_pct}}%</strong> (${{c.real_count}}/${{DATA.total}})</div>
      <div class="${{errClass}}">${{c.naive_pct !== null ? sign + c.drift_pp.toFixed(1) + " pp" : "N/A"}}</div>
    </div>`;
  }}
  if (DATA.benchmark.naive_sum_pct !== undefined) {{
    const foot = UI.drift_foot
      .replace("{{sum}}", DATA.benchmark.naive_sum_pct)
      .replace("{{max}}", DATA.benchmark.max_abs_drift_pp)
      .replace("{{model}}", DATA.benchmark.model);
    htmlStr += `<div style="margin-top:12px;padding:12px 14px;background:#fff4f1;border:1.5px solid #f08a73;border-radius:12px;font-size:13px;font-weight:700;color:#9f2c11;">${{foot}}</div>`;
  }}
  el.innerHTML = htmlStr;
}}

function renderFilters() {{
  const tags = [["ALL", UI.all_lbl + " (" + DATA.total + ")"], ...DATA.summary.map(s => [s.issue_tag, (IS_ZH ? s.label_zh : s.label_en) + " (" + s.count + ")"])];
  document.getElementById("filters").innerHTML = tags.map(([k, lbl]) =>
    `<button class="pill ${{activeTag === k ? "active" : ""}}" data-tag="${{k}}" onclick="setTag('${{k}}')">${{lbl}}</button>`
  ).join("");
}}

function renderRows() {{
  const filtered = activeTag === "ALL" ? DATA.rows : DATA.rows.filter(r => r.issue_tag === activeTag);
  document.getElementById("row-count").textContent = filtered.length;
  document.getElementById("tbody").innerHTML = filtered.map(r => `
    <tr>
      <td><strong>${{r.row_id}}</strong></td>
      <td><span class="star-chip">${{r.rating}}★</span></td>
      <td><span class="tag-chip">${{TAG_TEXT[r.issue_tag] || r.issue_tag}}</span></td>
      <td>${{r.scenario}}</td>
      <td>${{r.pet_size}}</td>
      <td><div style="font-weight:700;color:#111318;margin-bottom:3px;">"${{r.exact_quote}}"</div><div style="color:#5b6270;">${{r.review_text}}</div></td>
    </tr>
  `).join("");
}}

function setTag(tag) {{
  activeTag = (activeTag === tag && tag !== "ALL") ? "ALL" : tag;
  renderBars();
  renderFilters();
  renderRows();
}}

renderKpis();
renderBars();
renderDrift();
renderFilters();
renderRows();
</script>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="Deterministic VOC counter & offline HTML dashboard")
    ap.add_argument("tagged_csv", type=Path)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-html", type=Path, required=True)
    ap.add_argument("--benchmark-json", type=Path, default=None)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    default_title = "公开 80 条 1–3★ 狗碗差评 VOC 实测看板" if args.lang == "zh" else "Public Dog Bowl 1–3★ VOC Audit (80 Real Reviews)"
    title_text = args.title or default_title

    rows = list(csv.DictReader(args.tagged_csv.open(encoding="utf-8")))
    summary = build_summary(rows)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["issue_tag", "label_zh", "label_en", "count", "share_pct", "one_star_count", "one_star_pct", "sample_row_ids"],
        )
        w.writeheader()
        for s in summary:
            w.writerow({k: s[k] for k in w.fieldnames})

    benchmark = None
    if args.benchmark_json and args.benchmark_json.exists():
        benchmark = json.loads(args.benchmark_json.read_text(encoding="utf-8"))

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(render_dashboard_html(rows, summary, benchmark, title_text, lang=args.lang), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "lang": args.lang,
        "total_rows": len(rows),
        "summary": [{k: s[k] for k in ("issue_tag", "count", "share_pct", "one_star_count")} for s in summary],
        "out_csv": str(args.out_csv),
        "out_html": str(args.out_html),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
