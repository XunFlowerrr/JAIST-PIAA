"""
RQ4 — สูตรส่วนตัวคงที่ข้าม domain ไหม
========================================
คำถาม: weight 7 ตัวของ user คนหนึ่ง ที่ fit จาก Art, เหมือนกับที่ fit จาก
       Fashion / Landscape ไหม? ถ้าเหมือน แปลว่า "นิยามความสวย" เป็นคุณสมบัติ
       ติดตัวคน ไม่ใช่เปลี่ยนไปตามประเภทรูป

วิธีวัด 2 แบบ:
  1. Per-user correlation: สำหรับ user แต่ละคน คำนวณ correlation ระหว่าง
     weight-vector(Art) กับ weight-vector(Fashion) เป็นต้น (7 ค่าต่อคู่ domain)
     แล้วดูค่าเฉลี่ยข้ามทุกคน — นี่คือคำตอบหลักของ RQ4
  2. เทียบกับ baseline: correlation เฉลี่ยนี้ สูงกว่า "correlation ระหว่าง
     weight ของคนสุ่มสองคนคนละ domain" (permutation) แค่ไหน — ถ้าไม่ต่างจาก
     baseline แปลว่า similarity ที่เห็นเป็นเรื่องบังเอิญ ไม่ใช่ความคงที่จริง

วิธีใช้:
  python exp_rq4_crossdomain.py --weights user_formula_weights.csv
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_1samp

EMOTIONS = ["impressed", "intellectual", "motivated", "nostalgic",
           "sad", "amused", "distasteful"]
DOMAIN_PAIRS = [("art", "fashion"), ("art", "landscape"), ("fashion", "landscape")]


def vec(row: pd.Series) -> np.ndarray:
    return row[[f"{e}_w" for e in EMOTIONS]].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n_permutations", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    w = pd.read_csv(args.weights)
    wide = w.pivot(index="user_id", columns="domain",
                   values=[f"{e}_w" for e in EMOTIONS])
    complete_users = wide.dropna().index
    print(f"users ที่มี weight ครบ 3 domains: {len(complete_users)} / "
         f"{w['user_id'].nunique()}\n")

    w_by_domain = {
        dom: w[w["domain"] == dom].set_index("user_id").loc[complete_users]
        for dom in ["art", "fashion", "landscape"]
    }

    rng = np.random.RandomState(args.seed)
    results = []

    for d1, d2 in DOMAIN_PAIRS:
        same_user_rs = []
        for uid in complete_users:
            v1 = vec(w_by_domain[d1].loc[uid])
            v2 = vec(w_by_domain[d2].loc[uid])
            r, _ = pearsonr(v1, v2)
            if np.isfinite(r):
                same_user_rs.append(r)
        same_user_rs = np.array(same_user_rs)

        perm_rs = []
        users_arr = np.array(complete_users)
        for _ in range(args.n_permutations):
            u1 = rng.choice(users_arr)
            u2 = rng.choice(users_arr[users_arr != u1])
            v1 = vec(w_by_domain[d1].loc[u1])
            v2 = vec(w_by_domain[d2].loc[u2])
            r, _ = pearsonr(v1, v2)
            if np.isfinite(r):
                perm_rs.append(r)
        perm_rs = np.array(perm_rs)

        t_stat, p_val = ttest_1samp(same_user_rs, perm_rs.mean())

        results.append({
            "domain_pair": f"{d1}-{d2}",
            "same_user_mean_r": same_user_rs.mean(),
            "same_user_std_r": same_user_rs.std(),
            "random_pair_mean_r": perm_rs.mean(),
            "diff": same_user_rs.mean() - perm_rs.mean(),
            "t_stat": t_stat,
            "p_value": p_val,
            "n_users": len(same_user_rs),
        })

    res = pd.DataFrame(results)
    print("=" * 86)
    print("Cross-domain consistency: same-user weight correlation vs random-pair baseline")
    print("=" * 86)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nวิธีอ่านผล:")
    print("  same_user_mean_r >> random_pair_mean_r และ p<0.05")
    print("  → personal formula มีส่วนที่คงที่ข้าม domain จริง (ไม่ใช่บังเอิญ)")
    print("  same_user_mean_r ≈ random_pair_mean_r")
    print("  → ไม่มีหลักฐานว่า formula คงที่ข้าม domain (อาจเปลี่ยนไปตามประเภทรูป)")

    print("\n" + "=" * 86)
    print("รายอารมณ์: ความคงที่ของ weight แต่ละตัวข้าม domain (เฉลี่ย 3 คู่ domain)")
    print("=" * 86)
    per_emo_rows = []
    for emo in EMOTIONS:
        rs = []
        for d1, d2 in DOMAIN_PAIRS:
            v1 = w_by_domain[d1].loc[complete_users, f"{emo}_w"].to_numpy(float)
            v2 = w_by_domain[d2].loc[complete_users, f"{emo}_w"].to_numpy(float)
            r, _ = spearmanr(v1, v2)
            if np.isfinite(r):
                rs.append(r)
        per_emo_rows.append({"emotion": emo, "mean_spearman_r": np.mean(rs)})
    per_emo = pd.DataFrame(per_emo_rows).sort_values("mean_spearman_r", ascending=False)
    print(per_emo.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    res.to_csv("rq4_crossdomain_results.csv", index=False)
    per_emo.to_csv("rq4_per_emotion_consistency.csv", index=False)
    print("\nบันทึก: rq4_crossdomain_results.csv, rq4_per_emotion_consistency.csv")


if __name__ == "__main__":
    main()
