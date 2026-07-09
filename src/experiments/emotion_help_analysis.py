"""
Emotion-Help Case Analysis (งานที่ 2 — ACII SPEC)
==================================================
เปลี่ยนจาก "รายงานค่าเฉลี่ย +0.073" เป็น "เข้าใจกลไก":
emotion-mediation ช่วย CLIP เมื่อไหร่ (positive) และไม่ช่วย/แย่ลงเมื่อไหร่ (negative)?

หน่วยวิเคราะห์ = (fold, domain, user) ที่ n_train=100 (CCC คิดต่อ user-domain)
ใช้ข้อมูลที่มีแล้ว: output/exp1_per_user.csv (CLIP frozen, leak-free/fair/dedup)

2.1 delta = Hybrid_CCC − Direct_CCC ต่อ unit → split positive/negative + histogram
2.2 correlate delta กับ: emo_r, rating_var, direct_ccc, n_unique
2.3 แยกตาม domain (+ เชื่อมกับ RQ4 stable emotions)

Output: output/emotion_help_analysis.csv, emotion_help_correlations.csv,
        emotion_help_by_domain.csv, + scatter/hist PNGs
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import load_interactions, EMOTION_COLS

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "output"
CORE7 = [c for c in EMOTION_COLS if c not in ("like", "beautiful")]
N = 100  # support size ที่วิเคราะห์


def main():
    pu = pd.read_csv(OUT / "exp1_per_user.csv")
    pu = pu[pu.n_train == N]

    # ── pivot settings → คอลัมน์ CCC ต่อ unit ────────────────────────────
    key = ["fold", "domain", "user_id"]
    ccc = pu.pivot_table(index=key, columns="setting", values="ccc").reset_index()
    emo = (pu[["fold", "domain", "user_id", "emo_r_delta"]]
           .drop_duplicates(key).set_index(key))
    df = ccc.set_index(key).join(emo).reset_index()
    df["delta"] = df["Hybrid"] - df["Direct"]

    # ── rating_var + n_unique ต่อ (user, domain) จาก ratings ─────────────
    ri = load_interactions(str(PROJ / "Dataset" / "maked")).dropna(subset=["overall"])
    # dedup rating ซ้ำ (mean) เหมือน pipeline หลัก
    agg = (ri.groupby(["user_id", "domain", ri["stimulus_id"].astype(str)])["overall"]
             .mean().reset_index())
    stat = (agg.groupby(["user_id", "domain"])["overall"]
              .agg(rating_var="var", n_unique="count").reset_index())
    df = df.merge(stat, on=["user_id", "domain"], how="left")

    df = df.rename(columns={"emo_r_delta": "emo_r", "Direct": "direct_ccc"})
    cols = ["fold", "domain", "user_id", "delta", "emo_r", "rating_var",
            "n_unique", "direct_ccc", "Hybrid", "P-oracle"]
    df = df[cols].rename(columns={"Hybrid": "hybrid_ccc", "P-oracle": "poracle_ccc"})
    df.to_csv(OUT / "emotion_help_analysis.csv", index=False)

    # ── 2.1 split + summary ──────────────────────────────────────────────
    pos = (df.delta > 0).mean() * 100
    print(f"=== 2.1 units={len(df)} | positive (emotion helps)={pos:.1f}% ===")
    print(f"delta: mean={df.delta.mean():+.4f} median={df.delta.median():+.4f} "
          f"std={df.delta.std():.4f} min={df.delta.min():+.3f} max={df.delta.max():+.3f}")

    plt.figure(figsize=(8, 4.5))
    plt.hist(df.delta, bins=40, color="#7C3AED", alpha=0.8, edgecolor="white")
    plt.axvline(0, color="#DC2626", ls="--", lw=1.5, label="no effect")
    plt.axvline(df.delta.mean(), color="#059669", ls="-", lw=1.5,
                label=f"mean {df.delta.mean():+.3f}")
    plt.xlabel("delta = Hybrid CCC − Direct CCC (per user-domain, n=100)")
    plt.ylabel("count"); plt.legend()
    plt.title(f"Emotion-mediation effect distribution ({pos:.0f}% positive)")
    plt.tight_layout(); plt.savefig(OUT / "emotion_help_hist.png", dpi=140); plt.close()

    # ── 2.2 correlations ─────────────────────────────────────────────────
    feats = ["emo_r", "direct_ccc", "rating_var", "n_unique"]
    hypo = {"emo_r": "emotion ช่วยเมื่อทายอารมณ์แม่น",
            "direct_ccc": "emotion ช่วยคนที่ Direct อ่อน (คาดว่า −)",
            "rating_var": "คนที่คะแนนกระจาย",
            "n_unique": "จำนวน rating"}
    rows = []
    for f in feats:
        sub = df[["delta", f]].dropna()
        r, p = spearmanr(sub[f], sub["delta"])
        rows.append({"feature": f, "spearman_r": round(r, 4),
                     "p_value": p, "n": len(sub), "hypothesis": hypo[f]})
    cor = pd.DataFrame(rows)
    cor.to_csv(OUT / "emotion_help_correlations.csv", index=False)
    print("\n=== 2.2 correlations (feature vs delta) ===")
    print(cor.to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, f in zip(axes, feats):
        sub = df[["delta", f]].dropna()
        ax.scatter(sub[f], sub["delta"], s=14, alpha=0.5, color="#3B82F6")
        ax.axhline(0, color="#DC2626", ls="--", lw=1)
        r = spearmanr(sub[f], sub["delta"])[0]
        ax.set_xlabel(f); ax.set_ylabel("delta"); ax.set_title(f"r={r:+.3f}")
    plt.tight_layout(); plt.savefig(OUT / "emotion_help_scatter.png", dpi=140); plt.close()

    # ── 2.3 by domain ───────────────────────────────────────────────────
    dom = (df.groupby("domain")
             .agg(mean_delta=("delta", "mean"), pct_positive=("delta", lambda s: (s > 0).mean() * 100),
                  mean_emo_r=("emo_r", "mean"), mean_direct=("direct_ccc", "mean"),
                  n=("delta", "size")).reset_index())
    dom.to_csv(OUT / "emotion_help_by_domain.csv", index=False)
    print("\n=== 2.3 by domain ===")
    print(dom.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nRQ4 stable emotions: amused 0.570 > impressed 0.497 > ... > nostalgic 0.138")
    print(f"\nSaved: emotion_help_analysis.csv / _correlations.csv / _by_domain.csv + 2 PNGs")


if __name__ == "__main__":
    main()
