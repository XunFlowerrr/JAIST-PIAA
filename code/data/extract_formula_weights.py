"""
Extract Personal Formula Weights — สำหรับ RQ3 (personality) และ RQ4 (cross-domain)
====================================================================================
exp0_sanity_check.py คำนวณ weights ไว้แล้วในตัวแปร แต่ไม่ได้เซฟลงไฟล์
สคริปต์นี้ทำซ้ำ logic เดียวกัน (fit ridge บน GT core7 emotions → overall score)
แต่เซฟ weights ของทุก user ทุก domain ออกมาเป็น CSV ยาว (long format) เพื่อให้
exp_rq3_personality.py และ exp_rq4_crossdomain.py เอาไปใช้ต่อได้

ใช้ core7 เท่านั้น (ตาม feedback ของ Hayashi-san ว่า core7 = primary analysis
เพราะ like/beautiful เป็น supplementary canonical markers ไม่ใช่ 1 ใน 7
higher-order factors ดั้งเดิมของ AESTHEMOS)

output: user_formula_weights.csv
  columns: user_id, domain, n_train, <emotion>_w (7 คอลัมน์), bias, ccc, scc

วิธีใช้:
  python extract_formula_weights.py --data_dir Dataset/maked --n_train 100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import EMOTION_COLS, load_interactions, split_target_user

CORE7 = [c for c in EMOTION_COLS if c not in ("like", "beautiful")]


def ccc(y_true, y_pred):
    mt, mp = y_true.mean(), y_pred.mean()
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = y_true.var() + y_pred.var() + (mt - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="user_formula_weights.csv")
    args = ap.parse_args()

    df = load_interactions(args.data_dir).dropna(subset=CORE7 + ["overall"])
    rows = []

    for dom in ["art", "fashion", "landscape"]:
        sub = df[df["domain"] == dom]
        for uid, df_u in sub.groupby("user_id"):
            parts = split_target_user(df_u, n_train=args.n_train, n_test=50,
                                       seed=args.seed)
            tr, te = parts["train"], parts["test"]
            if len(tr) < 10 or len(te) < 10:
                continue

            X_tr = tr[CORE7].to_numpy(float)
            y_tr = tr["overall"].to_numpy(float)
            X_te = te[CORE7].to_numpy(float)
            y_te = te["overall"].to_numpy(float)

            model = RidgeCV(alphas=np.logspace(-2, 3, 11))
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            scc = spearmanr(y_te, pred).statistic

            row = {"user_id": uid, "domain": dom, "n_train": len(tr),
                  "bias": float(model.intercept_),
                  "ccc": ccc(y_te, pred),
                  "scc": float(scc) if np.isfinite(scc) else np.nan}
            for emo, w in zip(CORE7, model.coef_):
                row[f"{emo}_w"] = float(w)
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"บันทึก {len(out)} แถว (user × domain) → {args.out}")
    print(f"users ที่มีครบ 3 domains: "
          f"{(out.groupby('user_id').size() == 3).sum()} / {out['user_id'].nunique()}")
    print("\nตัวอย่าง 3 แถวแรก:")
    print(out.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
