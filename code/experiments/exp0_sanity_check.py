"""
Experiment 0 — Sanity Check ชี้ชะตาโปรเจค
==========================================
คำถาม: ถ้ารู้อารมณ์ 9 ตัวที่ user กรอก *จริง* (ground truth, ไม่ใช่ที่ AI ทาย)
       จะทายคะแนนความสวยรวมของ user คนนั้นได้แม่นแค่ไหน?

ค่าที่ได้ = "เพดานสูงสุด" (oracle upper bound) ของ emotion-mediated pipeline
  - ถ้า CCC สูง (>0.6)  → สมมติฐาน mediation ใช้ได้ ลุยต่อเต็มที่
  - ถ้า CCC ต่ำ (<0.3)  → ต้องคิดใหม่ก่อนลงแรง 6 เดือน

รัน 2 เงื่อนไข:
  full9 : ใช้ครบ 9 อารมณ์ (รวม like, beautiful ซึ่งใกล้คำตอบมาก)
  core7 : ตัด like, beautiful ออก — เหลือ 7 อารมณ์ "แท้ๆ"
           (เงื่อนไขนี้คือตัวทดสอบสมมติฐานที่ honest กว่า)

วิธีใช้:
  python exp0_sanity_check.py --data_dir /path/to/xpass_vis
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (EMOTION_COLS, load_interactions,
                               split_target_user)

CORE7 = [c for c in EMOTION_COLS if c not in ("like", "beautiful")]


def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Concordance Correlation Coefficient"""
    mt, mp = y_true.mean(), y_pred.mean()
    vt, vp = y_true.var(), y_pred.var()
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = vt + vp + (mt - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def run_one_user(df_u: pd.DataFrame, emo_cols: list[str],
                 n_train: int, seed: int):
    """fit ridge บน support set ของ user 1 คน → ประเมินบน test set"""
    parts = split_target_user(df_u, n_train=n_train, n_test=50, seed=seed)
    tr, te = parts["train"], parts["test"]
    if len(tr) < 10 or len(te) < 10:
        return None  # ข้อมูลไม่พอ

    X_tr = tr[emo_cols].to_numpy(float)
    y_tr = tr["overall"].to_numpy(float)
    X_te = te[emo_cols].to_numpy(float)
    y_te = te["overall"].to_numpy(float)

    model = RidgeCV(alphas=np.logspace(-2, 3, 11))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    scc = spearmanr(y_te, pred).statistic
    return {
        "ccc": ccc(y_te, pred),
        "scc": float(scc) if np.isfinite(scc) else np.nan,
        "weights": model.coef_,          # ← นี่คือ "สูตรส่วนตัว" ตัวจริง!
        "bias": float(model.intercept_),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_train", type=int, default=100,
                    help="ขนาด support set ต่อ user (paper ใช้ 100)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_interactions(args.data_dir)
    have = [c for c in EMOTION_COLS if c in df.columns]
    if len(have) < 9:
        raise SystemExit(f"emotion columns ไม่ครบ ({len(have)}/9): {have}")

    conditions = {"full9": EMOTION_COLS, "core7": CORE7}
    rows = []

    for cond_name, emo_cols in conditions.items():
        for dom in ["art", "fashion", "landscape"]:
            sub = df[df["domain"] == dom]
            per_user = []
            for uid, df_u in sub.groupby("user_id"):
                r = run_one_user(df_u.dropna(subset=emo_cols + ["overall"]),
                                 emo_cols, args.n_train, args.seed)
                if r is not None:
                    per_user.append(r)

            cccs = np.array([r["ccc"] for r in per_user])
            sccs = np.array([r["scc"] for r in per_user])
            rows.append({
                "condition": cond_name, "domain": dom,
                "n_users": len(per_user),
                "CCC_mean": cccs.mean(), "CCC_std": cccs.std(),
                "SCC_mean": np.nanmean(sccs), "SCC_std": np.nanstd(sccs),
            })

            # โบนัส: ดูว่าอารมณ์ไหนน้ำหนักเฉลี่ยสูงสุดใน domain นี้
            W = np.stack([r["weights"] for r in per_user])
            mean_w = pd.Series(W.mean(axis=0), index=emo_cols)
            top3 = mean_w.abs().nlargest(3)
            print(f"[{cond_name}/{dom}] top-3 |weight| เฉลี่ย: "
                  + ", ".join(f"{k}={mean_w[k]:+.3f}" for k in top3.index))

    res = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("ORACLE UPPER BOUND — GT emotions → Ridge → overall score")
    print("=" * 78)
    print(res.to_string(index=False,
                        float_format=lambda x: f"{x:.3f}"))

    print("\nเทียบกับ paper (Table 5, ICI fine-tuned):")
    print("  Art CCC=.493  Fashion CCC=.319  Landscape CCC=.458  Avg=.423")
    print("\nวิธีอ่านผล:")
    print("  • core7 CCC > ตัวเลข ICI มาก  → mediation hypothesis แข็งแรง ✓")
    print("  • core7 CCC ≈ ICI            → ยังโอเค ขายที่ interpretability")
    print("  • core7 CCC < 0.3            → ⚠ ต้องคุยกับอาจารย์ก่อนไปต่อ")

    out = Path("exp0_results.csv")
    res.to_csv(out, index=False)
    print(f"\nบันทึกผลที่ {out.resolve()}")


if __name__ == "__main__":
    main()
