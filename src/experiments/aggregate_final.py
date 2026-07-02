"""
รวมผล Ridge-CLIP / ICI / MIR / Ridge-Qwen2 ในตารางเดียว
=========================================================
วิธีใช้:
  python code/experiments/aggregate_final.py \
    --reports XPASS-Simple/reports/exp \
    --exp1_csv output/exp1_summary.csv \
    [--exp1_qwen2_csv output/exp1_qwen2_summary.csv]

ผลลัพธ์: พิมพ์ตาราง pivot per domain + avg, บันทึก output/final_comparison.csv
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_xpass_simple_results(reports_dir: str) -> pd.DataFrame:
    """อ่าน JSON จาก XPASS-Simple reports/exp — รวม ICI + MIR ทุก fold/domain"""
    rows = []
    fold_domain_model: dict = {}

    for f in sorted(glob.glob(reports_dir + "/**/*finetune*.json", recursive=True)):
        p = Path(f)
        fold = p.parts[-3]        # v3_fold1
        domain = p.parts[-2]      # art/fashion/scenery
        model_type = "MIR" if "_MIR_" in p.stem else "ICI"
        with open(f) as fh:
            data = json.load(fh)
        key = (fold, domain, model_type)
        # dedup: keep newest timestamp (fold1/art/MIR had two runs)
        if key in fold_domain_model:
            if data.get("timestamp", "") > fold_domain_model[key].get("timestamp", ""):
                fold_domain_model[key] = data
        else:
            fold_domain_model[key] = data

    for (fold, domain, model_type), data in fold_domain_model.items():
        avg = data["average_metrics"].get(domain, {})
        dom = "landscape" if domain == "scenery" else domain
        rows.append({
            "model": model_type,
            "fold": fold,
            "domain": dom,
            "CCC": avg.get("ccc"),
            "SROCC": avg.get("srocc"),
            "NDCG@10": avg.get("ndcg@10"),
            "MAE": avg.get("mae"),
        })

    return pd.DataFrame(rows)


def load_ridge_results(csv_path: str, model_label: str, settings=None) -> pd.DataFrame:
    """อ่าน exp1_summary.csv (Ridge-CLIP หรือ Ridge-Qwen2) — ดึง setting ที่ต้องการ"""
    if not Path(csv_path).exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if settings:
        df = df[df["setting"].isin(settings)]
    df = df[df["n_train"] == 100].copy()
    # rename: ใช้ "model" = "<model_label>/<setting>"
    df["model"] = model_label + "/" + df["setting"]
    df = df.rename(columns={"CCC": "CCC", "SCC": "SROCC"})
    df["fold"] = "all"       # summary ไม่มี fold breakdown
    df = df[["model", "fold", "domain", "CCC", "SROCC"]].copy()
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Average across folds per (model, domain)"""
    return (df.groupby(["model", "domain"])
              .agg(CCC=("CCC", "mean"), SROCC=("SROCC", "mean"),
                   n=("CCC", "size"))
              .reset_index())


def pivot_table(summary: pd.DataFrame, metric="CCC") -> pd.DataFrame:
    piv = summary.pivot_table(index="model", columns="domain", values=metric)
    piv["avg"] = piv.mean(axis=1)
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports",
                    default=r"D:\PINWA\PROJECT\XPASS-Simple\reports\exp",
                    help="XPASS-Simple reports/exp โฟลเดอร์ (ICI/MIR JSON); ว่าง = ข้าม")
    ap.add_argument("--exp1_csv", default="output/exp1_summary.csv")
    ap.add_argument("--exp1_qwen2_csv", default="")
    args = ap.parse_args()

    # ICI + MIR (optional — XPASS-Simple อาจย้ายออกไปแล้ว)
    df_xpass = pd.DataFrame()
    if args.reports and Path(args.reports).exists():
        df_xpass = load_xpass_simple_results(args.reports)
    else:
        print(f"(--reports not set or not found, skipping ICI/MIR)")

    # Ridge-CLIP (Direct + Hybrid)
    df_clip = load_ridge_results(args.exp1_csv, "Ridge-CLIP",
                                 settings=["Direct", "Hybrid", "P-oracle"])

    # Ridge-Qwen2 (optional)
    df_qwen2 = pd.DataFrame()
    if args.exp1_qwen2_csv and Path(args.exp1_qwen2_csv).exists():
        df_qwen2 = load_ridge_results(args.exp1_qwen2_csv, "Ridge-Qwen2",
                                      settings=["Direct", "Hybrid"])

    # Combine
    frames = [f for f in [df_xpass, df_clip, df_qwen2] if not f.empty]
    combined = pd.concat(frames, ignore_index=True)

    summary = summarize(combined)
    out_path = Path(__file__).resolve().parents[2] / "output" / "final_comparison.csv"
    out_path.parent.mkdir(exist_ok=True)
    summary.to_csv(out_path, index=False)

    print("\n" + "=" * 70)
    print("CCC (avg across 5 folds — ICI/MIR, n_train=100 — Ridge)")
    print("=" * 70)
    piv = pivot_table(summary, "CCC")
    # Model order
    order = [m for m in [
        "P-oracle",
        "Ridge-CLIP/P-oracle",
        "ICI", "MIR",
        "Ridge-CLIP/Hybrid", "Ridge-CLIP/Direct",
        "Ridge-Qwen2/Hybrid", "Ridge-Qwen2/Direct",
    ] if m in piv.index] + [m for m in piv.index if m not in [
        "P-oracle", "Ridge-CLIP/P-oracle",
        "ICI", "MIR",
        "Ridge-CLIP/Hybrid", "Ridge-CLIP/Direct",
        "Ridge-Qwen2/Hybrid", "Ridge-Qwen2/Direct",
    ]]
    print(piv.reindex(order).to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 70)
    print("SROCC")
    print("=" * 70)
    piv_s = pivot_table(summary, "SROCC")
    print(piv_s.reindex(order).to_string(float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved: {out_path}")

    # Paper reference
    print("\nPaper (Table 2) ICI: art=0.493  fashion=0.319  landscape=0.458  avg=0.423")


if __name__ == "__main__":
    main()
