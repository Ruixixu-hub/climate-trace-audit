#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 4 Aggregation & Visualization Prep (CAPE ESG climate disclosure auditing)

Default behavior = Option A (ALLOW NA/cross-year evidence):
- We do NOT change Step3 scores.
- We EXCLUDE firm_key with year=NA from firm-year aggregation (to preserve year comparability).
- We ADD transparency flags computed from evidence.jsonl:
    * evidence_year_is_na: any evidence used has year_label=None
    * cross_year_doc_used: any evidence used has year_label=None OR evidence_year != firm-year year

Inputs (from Step3 out_dir):
- scores.jsonl
- evidence.jsonl
- checklist.jsonl

Outputs in --out_dir (core):
- scores_firm_year.csv
- drift_flags_table.csv
- score_matrix_all.csv
- score_matrix_required.csv
- gaps_frequency.csv
- reason_codes_frequency.csv (optional)

Outputs in --out_dir (added in v2):
- gaps_by_pillar.csv
- item_summary.csv
- pillar_summary.csv
- evidence_source_mix.csv

Usage (mac):
python step4_aggregate_v2.py \
  --agent_out ./out_agent_v6_6_full \
  --checklist ./checklist.jsonl \
  --out_dir ./step4_out_v2
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:  # IMPORTANT: line-by-line; do NOT use splitlines()
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def parse_firm_key(firm_key: str) -> Tuple[str, str, Optional[int]]:
    parts = (firm_key or "").split("|")
    if len(parts) != 3:
        return ("", "", None)
    country, company, year_s = parts
    year_s = (year_s or "").strip()
    if year_s.upper() == "NA" or year_s == "":
        return (country, company, None)
    try:
        return (country, company, int(float(year_s)))
    except Exception:
        return (country, company, None)


def to_int_year(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        if isinstance(v, str) and v.strip() == "":
            return None
        return int(float(v))
    except Exception:
        return None


def stringify_list(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, list):
        return " | ".join(str(i) for i in x if str(i).strip())
    return str(x)


def _safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent_out", required=True, help="Step3 out_dir containing scores.jsonl and evidence.jsonl")
    ap.add_argument("--checklist", required=True, help="Path to checklist.jsonl")
    ap.add_argument("--out_dir", default="step4_out", help="Output folder for Step4 CSVs")
    args = ap.parse_args()

    agent_out = Path(args.agent_out)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = agent_out / "scores.jsonl"
    evidence_path = agent_out / "evidence.jsonl"
    checklist_path = Path(args.checklist)

    if not scores_path.exists():
        raise FileNotFoundError(str(scores_path))
    if not evidence_path.exists():
        raise FileNotFoundError(str(evidence_path))
    if not checklist_path.exists():
        raise FileNotFoundError(str(checklist_path))

    scores = read_jsonl(str(scores_path))
    evidences = read_jsonl(str(evidence_path))
    checklist = read_jsonl(str(checklist_path))

    df_scores = pd.DataFrame(scores)
    df_ev = pd.DataFrame(evidences)
    df_ck = pd.DataFrame(checklist)

    # --- Checklist maps ---
    ck_map: Dict[str, Dict[str, Any]] = {}
    required_items: List[str] = []
    for _, r in df_ck.iterrows():
        iid = str(r.get("id"))
        ck_map[iid] = {
            "class": r.get("class", ""),
            "pillar": r.get("pillar", ""),
            "requirement": r.get("requirement", ""),
        }
        if str(r.get("class", "")).strip().lower() == "required":
            required_items.append(iid)
    required_set = set(required_items)

    # --- Enrich scores with meta ---
    df_scores["item_id"] = df_scores["item_id"].astype(str)
    df_scores["firm_key"] = df_scores["firm_key"].astype(str)

    df_scores["class"] = df_scores["item_id"].map(lambda x: ck_map.get(str(x), {}).get("class", ""))
    df_scores["pillar"] = df_scores["item_id"].map(lambda x: ck_map.get(str(x), {}).get("pillar", ""))

    parsed = df_scores["firm_key"].map(parse_firm_key)
    df_scores["country"] = parsed.map(lambda t: t[0])
    df_scores["company"] = parsed.map(lambda t: t[1])
    df_scores["firm_year"] = parsed.map(lambda t: t[2])

    # --- Evidence year normalization ---
    df_ev["firm_key"] = df_ev["firm_key"].astype(str)
    df_ev["item_id"] = df_ev["item_id"].astype(str)
    if "year_label" in df_ev.columns:
        df_ev["evidence_year"] = df_ev["year_label"].map(to_int_year)
    else:
        df_ev["evidence_year"] = None

    # firm_year lookup (for cross-year detection)
    firm_year_map = {fk: parse_firm_key(fk)[2] for fk in df_scores["firm_key"].unique().tolist()}

    # --- Build item-level transparency flags from evidence ---
    flags = defaultdict(lambda: {"evidence_year_is_na": False, "cross_year_doc_used": False, "evidence_count": 0})

    for _, r in df_ev.iterrows():
        fk = r["firm_key"]
        iid = r["item_id"]
        evy = r.get("evidence_year", None)
        fy = firm_year_map.get(fk, None)

        key = (fk, iid)
        flags[key]["evidence_count"] += 1

        if evy is None:
            flags[key]["evidence_year_is_na"] = True
            flags[key]["cross_year_doc_used"] = True
        else:
            if fy is not None and evy != fy:
                flags[key]["cross_year_doc_used"] = True

    df_scores["evidence_year_is_na"] = df_scores.apply(
        lambda r: flags[(r["firm_key"], r["item_id"])]["evidence_year_is_na"], axis=1
    )
    df_scores["cross_year_doc_used"] = df_scores.apply(
        lambda r: flags[(r["firm_key"], r["item_id"])]["cross_year_doc_used"], axis=1
    )
    df_scores["evidence_count_item"] = df_scores.apply(
        lambda r: flags[(r["firm_key"], r["item_id"])]["evidence_count"], axis=1
    )

    # --- Option A: exclude NA firm-year from aggregation ---
    df_scores_agg = df_scores[df_scores["firm_year"].notna()].copy()

    # --- Derived indicator columns ---
    df_scores_agg["final_score_0_3"] = pd.to_numeric(df_scores_agg["final_score_0_3"], errors="coerce").fillna(0).astype(int)
    df_scores_agg["gt0"] = (df_scores_agg["final_score_0_3"] > 0).astype(int)
    df_scores_agg["ge2"] = (df_scores_agg["final_score_0_3"] >= 2).astype(int)
    df_scores_agg["eq3"] = (df_scores_agg["final_score_0_3"] == 3).astype(int)

    if "consistency_flags" in df_scores_agg.columns:
        df_scores_agg["drift_any"] = df_scores_agg["consistency_flags"].map(lambda x: isinstance(x, list) and len(x) > 0).astype(int)
    else:
        df_scores_agg["drift_any"] = 0

    df_scores_agg["cross_year_used"] = df_scores_agg["cross_year_doc_used"].astype(int)

    def agg_firm_year(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("firm_key", as_index=False).agg(
            n_items=("item_id", "count"),
            completeness=("gt0", "mean"),
            adequacy=("ge2", "mean"),
            verifiability=("eq3", "mean"),
            mean_score=("final_score_0_3", "mean"),
            drift_share=("drift_any", "mean"),
            drift_count=("drift_any", "sum"),
            cross_year_used_share=("cross_year_used", "mean"),
        )

    # Firm-year metrics: all items + required only
    fy_all = agg_firm_year(df_scores_agg)
    fy_req = agg_firm_year(df_scores_agg[df_scores_agg["item_id"].isin(required_set)].copy())
    fy = fy_all.merge(fy_req, on="firm_key", suffixes=("_all", "_required"), how="left")

    p = fy["firm_key"].map(parse_firm_key)
    fy["country"] = p.map(lambda t: t[0])
    fy["company"] = p.map(lambda t: t[1])
    fy["year"] = p.map(lambda t: t[2])

    fy.to_csv(out_dir / "scores_firm_year.csv", index=False, encoding="utf-8")

    # Drift flags table (item-level)
    dft = df_scores_agg[df_scores_agg["drift_any"] == 1].copy()
    if not dft.empty and "consistency_flags" in dft.columns:
        dft["consistency_flags"] = dft["consistency_flags"].map(stringify_list)

    dft_cols = [
        "firm_key","country","company","firm_year","item_id","class","pillar",
        "final_score_0_3","consistency_flags",
        "cross_year_doc_used","evidence_year_is_na","evidence_count_item"
    ]
    dft.to_csv(out_dir / "drift_flags_table.csv", index=False, encoding="utf-8")

    # Heatmap-ready long matrices
    long_cols = [
        "firm_key","country","company","firm_year","item_id","class","pillar",
        "final_score_0_3","approved",
        "cross_year_doc_used","evidence_year_is_na","evidence_count_item"
    ]
    df_scores_agg[long_cols].to_csv(out_dir / "score_matrix_all.csv", index=False, encoding="utf-8")
    df_scores_agg[df_scores_agg["item_id"].isin(required_set)][long_cols].to_csv(
        out_dir / "score_matrix_required.csv", index=False, encoding="utf-8"
    )

    # gaps_frequency.csv (overall)
    gap_counter = Counter()
    if "gaps" in df_scores_agg.columns:
        for g in df_scores_agg["gaps"].tolist():
            for s in _safe_list(g):
                s = str(s).strip().lower()
                if s:
                    gap_counter[s] += 1
    gap_df = pd.DataFrame([{"gap": k, "count": v} for k, v in gap_counter.most_common(300)])
    gap_df.to_csv(out_dir / "gaps_frequency.csv", index=False, encoding="utf-8")

    # reason_codes_frequency.csv (optional)
    rc_df = pd.DataFrame(columns=["reason_code", "count"])
    if "reason_codes" in df_scores_agg.columns:
        rc_counter = Counter()
        for rc in df_scores_agg["reason_codes"].tolist():
            for s in _safe_list(rc):
                s = str(s).strip()
                if s:
                    rc_counter[s] += 1
        rc_df = pd.DataFrame([{"reason_code": k, "count": v} for k, v in rc_counter.most_common(300)])
    rc_df.to_csv(out_dir / "reason_codes_frequency.csv", index=False, encoding="utf-8")

    # =========================
    # Added outputs (v2)
    # =========================

    # 7) gaps_by_pillar.csv
    gaps_pillar = Counter()
    if "gaps" in df_scores_agg.columns:
        for _, row in df_scores_agg.iterrows():
            pillar = str(row.get("pillar", "") or "")
            for s in _safe_list(row.get("gaps")):
                s = str(s).strip().lower()
                if s:
                    gaps_pillar[(pillar, s)] += 1
    gaps_by_pillar_df = pd.DataFrame(
        [{"pillar": k[0], "gap": k[1], "count": v} for k, v in gaps_pillar.most_common(500)]
    )
    gaps_by_pillar_df.to_csv(out_dir / "gaps_by_pillar.csv", index=False, encoding="utf-8")

    # 8) item_summary.csv
    item_sum = df_scores_agg.groupby(["item_id", "pillar", "class"], as_index=False).agg(
        n_firm_years=("firm_key", "nunique"),
        mean_score=("final_score_0_3", "mean"),
        disclosed_share=("gt0", "mean"),
        adequacy_share=("ge2", "mean"),
        verifiable_share=("eq3", "mean"),
        drift_share=("drift_any", "mean"),
        cross_year_used_share=("cross_year_used", "mean"),
        mean_evidence_count=("evidence_count_item", "mean"),
    )
    item_sum.to_csv(out_dir / "item_summary.csv", index=False, encoding="utf-8")

    # 9) pillar_summary.csv
    pillar_sum = df_scores_agg.groupby(["pillar"], as_index=False).agg(
        n_rows=("item_id", "count"),
        n_firm_years=("firm_key", "nunique"),
        mean_score=("final_score_0_3", "mean"),
        disclosed_share=("gt0", "mean"),
        adequacy_share=("ge2", "mean"),
        verifiable_share=("eq3", "mean"),
        drift_share=("drift_any", "mean"),
        cross_year_used_share=("cross_year_used", "mean"),
    )
    pillar_sum.to_csv(out_dir / "pillar_summary.csv", index=False, encoding="utf-8")

    # 10) evidence_source_mix.csv (overall + per firm-year in one file)
    if "doc_type" not in df_ev.columns:
        df_ev["doc_type"] = "unknown"
    if "kind" not in df_ev.columns:
        df_ev["kind"] = "unknown"

    ev_mix = df_ev.copy()
    ev_mix["firm_year"] = ev_mix["firm_key"].map(lambda fk: parse_firm_key(str(fk))[2])

    per_fy = ev_mix.groupby(["firm_key", "firm_year", "doc_type", "kind"], as_index=False).agg(
        evidence_count=("item_id", "count"),
        unique_items=("item_id", "nunique"),
    )
    overall = ev_mix.groupby(["doc_type", "kind"], as_index=False).agg(
        evidence_count=("item_id", "count"),
        unique_items=("item_id", "nunique"),
    )
    overall.insert(0, "firm_key", "ALL")
    overall.insert(1, "firm_year", None)

    ev_source_df = pd.concat([overall, per_fy], ignore_index=True)
    ev_source_df.to_csv(out_dir / "evidence_source_mix.csv", index=False, encoding="utf-8")

    print("Step4 v2 done (Option A). Outputs:", out_dir.resolve())


if __name__ == "__main__":
    main()


# python Step4_Aggregate.py --agent_out ./Step3_out_Agents --checklist ./checklist.jsonl --out_dir ./Step4_out_aggregate