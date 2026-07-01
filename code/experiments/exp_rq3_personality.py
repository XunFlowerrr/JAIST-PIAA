"""
RQ3 — สูตรส่วนตัวสัมพันธ์กับบุคลิกภาพไหม (TIPI Big-Five)
==========================================================
คำถาม: น้ำหนัก emotion weight ของแต่ละ user (7 ตัว จาก core7)
       สัมพันธ์กับคะแนนบุคลิกภาพ 5 ด้าน (TIPI) ไหม

ตัวอย่าง hypothesis ที่ตรวจสอบได้:
  - Openness สูง → weight ของ "intellectual" (Challenged me intellectually) สูง?
  - Emotional Stability สูง → weight ของ "sad"/"distasteful" (negative emotions) ต่ำ?

TIPI scoring (10 ข้อ, 0-6 Likert ตามข้อมูล XPASS-Vis จริง; มาตรฐาน Gosling et al. 2003):
  Q1  Extraverted, enthusiastic            (+)
  Q2  Critical, quarrelsome                (-)  -> Agreeableness (reverse)
  Q3  Dependable, self-disciplined         (+)  -> Conscientiousness
  Q4  Anxious, easily upset                (-)  -> Emotional Stability (reverse)
  Q5  Open to new experiences, complex     (+)  -> Openness
  Q6  Reserved, quiet                      (-)  -> Extraversion (reverse)
  Q7  Sympathetic, warm                    (+)  -> Agreeableness
  Q8  Disorganized, careless               (-)  -> Conscientiousness (reverse)
  Q9  Calm, emotionally stable             (+)  -> Emotional Stability
  Q10 Conventional, uncreative             (-)  -> Openness (reverse)

  Extraversion        = mean(Q1, 8−Q6)
  Agreeableness        = mean(8−Q2, Q7)
  Conscientiousness    = mean(Q3, 8−Q8)
  Emotional Stability  = mean(8−Q4, Q9)
  Openness             = mean(Q5, 8−Q10)
  (reverse score บน 0-6 scale คือ 6 - x; ข้อมูลจริงเก็บเป็น integer 0-6

วิธีใช้:
  python exp_rq3_personality.py --weights user_formula_weights.csv \
         --ratings Dataset/maked/ratings.csv
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EMOTIONS = ["impressed", "intellectual", "motivated", "nostalgic",
           "sad", "amused", "distasteful"]
TRAITS = ["Extraversion", "Agreeableness", "Conscientiousness",
         "EmotionalStability", "Openness"]

# ADAPT: ชื่อคอลัมน์ TIPI ในไฟล์จริง — เดาว่าเป็น Q1..Q10 หรือ tipi_q1..tipi_q10
TIPI_COL_CANDIDATES = [
    [f"Q{i}" for i in range(1, 11)],
    [f"tipi_q{i}" for i in range(1, 11)],
    [f"TIPI{i}" for i in range(1, 11)],
]


def find_tipi_columns(df: pd.DataFrame) -> list[str]:
    for cands in TIPI_COL_CANDIDATES:
        if all(c in df.columns for c in cands):
            return cands
    # ลองหาแบบ fuzzy: คอลัมน์ที่มีคำว่า tipi หรือ q1..q10
    found = [c for c in df.columns if "tipi" in c.lower()]
    if len(found) >= 10:
        return sorted(found)[:10]
    raise KeyError(
        "หาคอลัมน์ TIPI ไม่เจอ — ตรวจชื่อคอลัมน์จริงแล้วแก้ TIPI_COL_CANDIDATES\n"
        f"คอลัมน์ที่มี: {list(df.columns)}"
    )


def compute_big5(df: pd.DataFrame, q: list[str]) -> pd.DataFrame:
    """q คือ list ชื่อคอลัมน์ Q1..Q10 เรียงตามลำดับ"""
    Q = {i + 1: df[q[i]].astype(float) for i in range(10)}
    rev = lambda x: 6 - x  # 0-6 scale (XPASS-Vis); reverse = max+min-x = 6-x
    out = pd.DataFrame({
        "Extraversion":       (Q[1] + rev(Q[6])) / 2,
        "Agreeableness":      (rev(Q[2]) + Q[7]) / 2,
        "Conscientiousness":  (Q[3] + rev(Q[8])) / 2,
        "EmotionalStability": (rev(Q[4]) + Q[9]) / 2,
        "Openness":           (Q[5] + rev(Q[10])) / 2,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True,
                    help="ไฟล์จาก extract_formula_weights.py")
    ap.add_argument("--ratings", required=True,
                    help="ไฟล์ ratings.csv ที่มีคอลัมน์ TIPI + user_id")
    ap.add_argument("--domain", default="all",
                    choices=["all", "art", "fashion", "landscape"],
                    help="all = เฉลี่ย weight ข้าม 3 domains ต่อ user ก่อนวิเคราะห์")
    args = ap.parse_args()

    w = pd.read_csv(args.weights)
    w_cols = [f"{e}_w" for e in EMOTIONS]

    if args.domain == "all":
        w_agg = w.groupby("user_id")[w_cols].mean().reset_index()
        print(f"เฉลี่ย weight ข้าม 3 domains ต่อ user ({len(w_agg)} users)")
    else:
        w_agg = w[w["domain"] == args.domain][["user_id"] + w_cols].reset_index(drop=True)
        print(f"ใช้ weight เฉพาะ domain={args.domain} ({len(w_agg)} users)")

    raw = pd.read_csv(args.ratings)
    tipi_q = find_tipi_columns(raw)
    print(f"พบคอลัมน์ TIPI: {tipi_q}")

    user_tipi = raw.drop_duplicates("user_id").set_index("user_id")[tipi_q]
    big5 = compute_big5(user_tipi.reset_index(drop=True), tipi_q)
    big5.index = user_tipi.index
    big5 = big5.reset_index()

    merged = w_agg.merge(big5, on="user_id", how="inner")
    print(f"merge สำเร็จ: {len(merged)} users มีทั้ง weight และ TIPI\n")

    corr = pd.DataFrame(index=EMOTIONS, columns=TRAITS, dtype=float)
    pval = pd.DataFrame(index=EMOTIONS, columns=TRAITS, dtype=float)
    for emo in EMOTIONS:
        for trait in TRAITS:
            r, p = spearmanr(merged[f"{emo}_w"], merged[trait])
            corr.loc[emo, trait] = r
            pval.loc[emo, trait] = p

    print("=" * 78)
    print("Spearman correlation: emotion weight × Big-Five trait")
    print("=" * 78)
    print(corr.to_string(float_format=lambda x: f"{x:+.3f}"))

    print("\n" + "=" * 78)
    print("คู่ที่ significant (p < 0.05) — ใส่ * ; (p < 0.01) — ใส่ **")
    print("=" * 78)
    sig_found = False
    for emo in EMOTIONS:
        for trait in TRAITS:
            p = pval.loc[emo, trait]
            if p < 0.05:
                sig_found = True
                star = "**" if p < 0.01 else "*"
                print(f"  {emo:12s} × {trait:20s}  r={corr.loc[emo,trait]:+.3f}  "
                     f"p={p:.4f} {star}")
    if not sig_found:
        print("  (ไม่มีคู่ใด significant ที่ p<0.05 — อาจเพราะ n=129 user "
             "ไม่มากพอ หรือ effect size เล็ก)")

    print("\nสมมติฐานที่ตั้งไว้ล่วงหน้า (อยากเช็คเป็นพิเศษ):")
    r1, p1 = spearmanr(merged["intellectual_w"], merged["Openness"])
    print(f"  Openness × intellectual weight:  r={r1:+.3f}  p={p1:.4f}")
    r2, p2 = spearmanr(merged["sad_w"] + merged["distasteful_w"],
                       merged["EmotionalStability"])
    print(f"  EmotionalStability × (sad+distasteful weight):  r={r2:+.3f}  p={p2:.4f}")

    corr.to_csv("rq3_correlation_matrix.csv")
    merged.to_csv("rq3_merged_data.csv", index=False)
    print("\nบันทึก: rq3_correlation_matrix.csv, rq3_merged_data.csv")


if __name__ == "__main__":
    main()
