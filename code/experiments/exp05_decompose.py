"""
Experiment 0.5 — Decomposition: อารมณ์ "ร่วม" vs "ส่วนตัว"
============================================================
exp0 พิสูจน์แล้วว่า GT personal emotions → overall ได้ CCC ~0.72 (core7)
แต่ pipeline จริงใช้ emotion ที่ "ทาย" จากรูป ซึ่งอย่างเก่งก็ทายได้แค่
อารมณ์เฉลี่ยของคนทั่วไป (population-level) ไม่ใช่ของ user คนนั้น

สคริปต์นี้วัดเพดานของ 3 ระดับ โดยไม่ต้องฝึกโมเดลเลย:

  P-oracle  : personal GT emotions ของ user เอง (= exp0 ซ้ำ ไว้เทียบ)
  S-oracle  : leave-one-out POPULATION-MEAN emotions ของรูปเดียวกัน
              (= เพดานของ "emotion predictor ที่เพอร์เฟกต์แต่ shared")
  S-global  : เหมือน S-oracle แต่ใช้สูตรน้ำหนักกลางชุดเดียวทั้ง dataset
              (= ablation: ถ้าไม่ personalize weights เลย เหลือเท่าไหร่)

วิธีอ่านผล:
  S-oracle สูง (>0.45)         → shared emotion predictor พอ, สถาปัตยกรรมเดิมเดินได้
  S-oracle ต่ำ แต่ P-oracle สูง → สัญญาณอยู่ที่ "การรับรู้เฉพาะตัว"
                                  → ต้องทำ personalized emotion predictor (Phase 1B)
  S-oracle ≈ S-global           → personalized weights ไม่ช่วย (ไม่น่าเกิด แต่เช็คไว้)

วิธีใช้:
  python exp05_decompose.py --data_dir <path>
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
LOO_COLS = [f"loo_{c}" for c in CORE7]


def ccc(y_true, y_pred):
    mt, mp = y_true.mean(), y_pred.mean()
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = y_true.var() + y_pred.var() + (mt - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def add_loo_population_emotions(df: pd.DataFrame) -> pd.DataFrame:
    """เพิ่มคอลัมน์ loo_<emotion> = ค่าเฉลี่ยอารมณ์ของ user คนอื่นบนรูปเดียวกัน
    (leave-one-out: หักคะแนนของ user แถวนั้นออกก่อนหาเฉลี่ย เพื่อกัน leakage)"""
    df = df.copy()
    g = df.groupby("stimulus_id")[CORE7]
    sums = g.transform("sum")
    counts = g.transform("count")
    loo = (sums - df[CORE7]) / (counts - 1).replace(0, np.nan)
    loo.columns = LOO_COLS
    out = pd.concat([df, loo], axis=1)
    # รูปที่มีคนให้คะแนนคนเดียว (count=1) จะเป็น NaN → ตัดทิ้ง
    n_drop = out[LOO_COLS].isna().any(axis=1).sum()
    if n_drop:
        print(f"  (ตัด {n_drop} แถวที่รูปมี rater คนเดียว — LOO หาไม่ได้)")
    return out.dropna(subset=LOO_COLS)


def eval_user(df_u, x_cols, n_train, seed, fixed_model=None):
    parts = split_target_user(df_u, n_train=n_train, n_test=50, seed=seed)
    tr, te = parts["train"], parts["test"]
    if len(tr) < 10 or len(te) < 10:
        return None
    X_te = te[x_cols].to_numpy(float)
    y_te = te["overall"].to_numpy(float)

    if fixed_model is not None:           # S-global: ใช้สูตรกลาง ไม่ fit ต่อคน
        pred = fixed_model.predict(X_te)
    else:                                  # fit สูตรส่วนตัว
        model = RidgeCV(alphas=np.logspace(-2, 3, 11))
        model.fit(tr[x_cols].to_numpy(float), tr["overall"].to_numpy(float))
        pred = model.predict(X_te)

    scc = spearmanr(y_te, pred).statistic
    return {"ccc": ccc(y_te, pred),
            "scc": float(scc) if np.isfinite(scc) else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_interactions(args.data_dir)
    rows = []

    for dom in ["art", "fashion", "landscape"]:
        sub = df[df["domain"] == dom].dropna(subset=CORE7 + ["overall"])
        sub = add_loo_population_emotions(sub)

        # สูตรกลางสำหรับ S-global: fit ครั้งเดียวจากข้อมูลรวมทุกคน
        # (z-score overall ต่อ user ก่อน เพื่อไม่ให้ user ที่ให้คะแนนเยอะครอบงำ scale)
        glob = RidgeCV(alphas=np.logspace(-2, 3, 11))
        glob.fit(sub[LOO_COLS].to_numpy(float), sub["overall"].to_numpy(float))

        settings = {
            "P-oracle (personal emo)": (CORE7, None),
            "S-oracle (LOO pop emo)":  (LOO_COLS, None),
            "S-global (no pers. w)":   (LOO_COLS, glob),
        }
        for name, (x_cols, fixed) in settings.items():
            res = [r for uid, df_u in sub.groupby("user_id")
                   if (r := eval_user(df_u, x_cols, args.n_train,
                                      args.seed, fixed)) is not None]
            cccs = np.array([r["ccc"] for r in res])
            sccs = np.array([r["scc"] for r in res])
            rows.append({"setting": name, "domain": dom, "n_users": len(res),
                         "CCC": cccs.mean(), "CCC_std": cccs.std(),
                         "SCC": np.nanmean(sccs)})

    out = pd.DataFrame(rows)
    print("\n" + "=" * 76)
    print("DECOMPOSITION — personal vs shared emotion signal (core7)")
    print("=" * 76)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    piv = out.pivot_table(index="setting", values="CCC", aggfunc="mean")
    print("\nค่าเฉลี่ยข้าม 3 domains:")
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nจุดอ้างอิง: ICI fine-tuned avg CCC = .423 (paper Table 5)")
    print("วิธีอ่าน: ถ้า S-oracle > .45 → shared predictor pipeline เดินหน้าได้เลย")
    print("          ถ้า S-oracle ต่ำมาก → ต้อง personalize emotion predictor (Phase 1B)")

    out.to_csv("exp05_results.csv", index=False)
    print("\nบันทึกผลที่ exp05_results.csv")


if __name__ == "__main__":
    main()