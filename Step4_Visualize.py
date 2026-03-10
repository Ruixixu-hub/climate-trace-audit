#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step4 Visualizations (matplotlib)

Creates figures for the paper from Step4 outputs:

1) Firm-year 3-metric bar chart (required-only)
2) Required-only heatmap (firm-year × item)
3) Top reason-codes bar chart
4) Drift signals over years (per company)
5) HKEI cross-year evidence usage (transparency)

Usage:
python step4_visualize_v1.py --step4_out ./step4_out_v2 --out_dir ./step4_figs
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step4_out", required=True)
    ap.add_argument("--out_dir", default="step4_figs")
    ap.add_argument("--top_k_reason", type=int, default=10)
    args = ap.parse_args()

    step4_out = Path(args.step4_out)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fy_path = step4_out / "scores_firm_year.csv"
    mat_req_path = step4_out / "score_matrix_required.csv"
    rc_path = step4_out / "reason_codes_frequency.csv"

    if not fy_path.exists():
        raise FileNotFoundError(str(fy_path))
    if not mat_req_path.exists():
        raise FileNotFoundError(str(mat_req_path))

    fy = pd.read_csv(fy_path)
    mat = pd.read_csv(mat_req_path)

    # 1) Firm-year metrics bar chart (required-only)
    fy = fy.sort_values(["country", "company", "year"]).reset_index(drop=True)
    labels = fy["firm_key"].tolist()
    x = list(range(len(labels)))

    comp = fy["completeness_required"].astype(float).tolist()
    adeq = fy["adequacy_required"].astype(float).tolist()
    veri = fy["verifiability_required"].astype(float).tolist()

    width = 0.28
    plt.figure(figsize=(max(10, len(labels) * 0.5), 5))
    plt.bar([i - width for i in x], comp, width=width, label="Completeness (>0)")
    plt.bar([i for i in x], adeq, width=width, label="Adequacy (>=2)")
    plt.bar([i + width for i in x], veri, width=width, label="Verifiability (=3)")
    plt.xticks(x, labels, rotation=90)
    plt.ylim(0, 1.0)
    plt.ylabel("Share")
    plt.title("Firm-year metrics (Required items)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_firm_year_metrics_required.png", dpi=200)
    plt.close()

    # 2) Heatmap (required-only)
    pivot = mat.pivot_table(index="firm_key", columns="item_id", values="final_score_0_3", aggfunc="mean").fillna(0)
    pivot = pivot.loc[sorted(pivot.index)]
    pivot = pivot[sorted(pivot.columns, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 9999))]

    plt.figure(figsize=(max(10, pivot.shape[1] * 0.35), max(6, pivot.shape[0] * 0.35)))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label="Score (0-3)")
    plt.yticks(range(pivot.shape[0]), pivot.index)
    plt.xticks(range(pivot.shape[1]), pivot.columns, rotation=90)
    plt.title("Disclosure score heatmap (Required items)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_heatmap_required.png", dpi=200)
    plt.close()

    # 3) Reason codes top bar chart
    if rc_path.exists():
        rc = pd.read_csv(rc_path)
        if not rc.empty:
            rc = rc.sort_values("count", ascending=False).head(args.top_k_reason)
            plt.figure(figsize=(10, 4))
            plt.bar(rc["reason_code"].astype(str), rc["count"].astype(int))
            plt.xticks(rotation=45, ha="right")
            plt.ylabel("Count")
            plt.title(f"Top {args.top_k_reason} low-score reason codes")
            plt.tight_layout()
            plt.savefig(out_dir / "fig3_reason_codes_top.png", dpi=200)
            plt.close()

    # 4) Drift over years by company
    drift_col = "drift_count_required" if "drift_count_required" in fy.columns else "drift_count_all"
    plt.figure(figsize=(10, 5))
    for comp_name, sub in fy.groupby("company"):
        sub = sub.sort_values("year")
        plt.plot(sub["year"], sub[drift_col], marker="o", label=str(comp_name))
    plt.xlabel("Year")
    plt.ylabel("Drift count (E8 signals)")
    plt.title("Drift signals over years by company")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_drift_over_years.png", dpi=200)
    plt.close()

    # 5) HKEI cross-year evidence usage
    col = "cross_year_used_share_required" if "cross_year_used_share_required" in fy.columns else "cross_year_used_share_all"
    hkei = fy[fy["company"].astype(str).str.upper() == "HKEI"].sort_values("year")
    if not hkei.empty:
        plt.figure(figsize=(6, 4))
        plt.bar(hkei["year"].astype(int).astype(str), hkei[col].astype(float))
        plt.ylim(0, 1.0)
        plt.ylabel("Share")
        plt.title("HKEI cross-year evidence usage")
        plt.tight_layout()
        plt.savefig(out_dir / "fig5_hkei_cross_year_usage.png", dpi=200)
        plt.close()

    print("Figures saved to:", out_dir.resolve())


if __name__ == "__main__":
    main()

# python Step4_Visualize.py --step4_out ./Step4_out_aggregate --out_dir ./Step4_out_figs