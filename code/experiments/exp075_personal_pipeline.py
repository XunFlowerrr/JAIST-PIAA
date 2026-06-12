"""
Experiment 0.75 — Achievable pipeline (ทายจริง ไม่ใช่ oracle) ด้วย linear models ล้วน
======================================================================================
exp05 บอกว่า personalization อยู่ที่ "การรับรู้อารมณ์เฉพาะตัว" (P 0.72 vs S 0.33)
คำถามถัดไป: per-user linear probe จาก CLIP features กู้ส่วนนั้นคืนได้แค่ไหน?

4 เงื่อนไข (ต่อ user, support=100, test=50):
  Direct    : CLIP --ridge(per-user)--> overall
              (= Linear-Hidden baseline สไตล์ Ryu & Yanaka 2026 — คู่เทียบหลัก)
  Pop-emo   : CLIP --ridge(shared, fit จาก general users)--> pop emotion
              --ridge(per-user)--> overall
  Pers-emo  : CLIP --ridge(per-user, ×7 emotions)--> personal emotion
              --ridge(per-user)--> overall          ← ตัวเอก
  Delta     : pop emotion (shared) + per-user residual correction บน CLIP
              --ridge(per-user)--> overall

อ้างอิงเพดานจาก exp05: P-oracle=.720, S-oracle=.328, ICI(paper)=.423

วิธีใช้:
  python exp075_personal_pipeline.py --data_dir Dataset/maked \
         --features clip_features.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (EMOTION_COLS, load_interactions,
                               make_user_folds, split_target_user)

CORE7 = [c for c in EMOTION_COLS if c not in ("like", "beautiful")]
ALPHAS = np.logspace(-2, 3, 11)


def ccc(y_true, y_pred):
    mt, mp = y_true.mean(), y_pred.mean()
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = y_true.var() + y_pred.var() + (mt - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def load_features(path):
    z = np.load(path, allow_pickle=True)
    ids = [str(s) for s in z["stimulus_ids"]]
    return {s: f for s, f in zip(ids, z["features"])}


def X_of(df_part, feat_map):
    return np.stack([feat_map[str(s)] for s in df_part["stimulus_id"]])


def fit_shared_emotion_model(df_general, feat_map):
    """shared predictor: CLIP → population-mean emotion (target = ค่าเฉลี่ยต่อรูป
    จาก general users) — เทียบเท่า E_pop แบบ linear"""
    pop = df_general.groupby("stimulus_id")[CORE7].mean()
    X = np.stack([feat_map[str(s)] for s in pop.index])
    model = RidgeCV(alphas=ALPHAS)
    model.fit(X, pop.to_numpy(float))
    return model


def eval_target_user(df_u, feat_map, shared_emo, n_train, seed):
    parts = split_target_user(df_u, n_train=n_train, n_test=50, seed=seed)
    tr, te = parts["train"], parts["test"]
    if len(tr) < 20 or len(te) < 20:
        return None
    Xtr, Xte = X_of(tr, feat_map), X_of(te, feat_map)
    ytr = tr["overall"].to_numpy(float)
    yte = te["overall"].to_numpy(float)
    Etr = tr[CORE7].to_numpy(float)        # GT personal emotions (support เท่านั้น)
    out = {}

    def score(pred, name):
        s = spearmanr(yte, pred).statistic
        out[name] = {"ccc": ccc(yte, pred),
                     "scc": float(s) if np.isfinite(s) else np.nan}

    # ── Direct: CLIP → overall ────────────────────────────────────────
    m = RidgeCV(alphas=ALPHAS); m.fit(Xtr, ytr)
    score(m.predict(Xte), "Direct")

    # ── Pop-emo: shared emotion → per-user weights ────────────────────
    Ptr, Pte = shared_emo.predict(Xtr), shared_emo.predict(Xte)
    m = RidgeCV(alphas=ALPHAS); m.fit(Ptr, ytr)
    score(m.predict(Pte), "Pop-emo")

    # ── Pers-emo: per-user CLIP→emotion (multi-output) → weights ─────
    emo_u = RidgeCV(alphas=ALPHAS); emo_u.fit(Xtr, Etr)
    Etr_hat = emo_u.predict(Xtr)
    # กัน optimism: fit ชั้น 2 บน "predicted" emotion ไม่ใช่ GT
    m = RidgeCV(alphas=ALPHAS); m.fit(Etr_hat, ytr)
    score(m.predict(emo_u.predict(Xte)), "Pers-emo")

    # ── Delta: pop emotion + per-user residual ────────────────────────
    delta = RidgeCV(alphas=ALPHAS); delta.fit(Xtr, Etr - Ptr)
    Etr_d = Ptr + delta.predict(Xtr)
    m = RidgeCV(alphas=ALPHAS); m.fit(Etr_d, ytr)
    score(m.predict(Pte + delta.predict(Xte)), "Delta")

    # โบนัส: คุณภาพการทาย emotion เอง (เฉลี่ย pearson ข้าม 7 ตัว บน test)
    Ete = te[CORE7].to_numpy(float)
    Ete_hat = emo_u.predict(Xte)
    rs = [np.corrcoef(Ete[:, j], Ete_hat[:, j])[0, 1] for j in range(len(CORE7))
          if Ete[:, j].std() > 0 and Ete_hat[:, j].std() > 0]
    out["_emo_r"] = float(np.nanmean(rs)) if rs else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--features", required=True, help="clip_features.npz")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--fold", type=int, default=0, help="fold เดียวพอสำหรับ pilot")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_interactions(args.data_dir).dropna(subset=CORE7 + ["overall"])
    feat_map = load_features(args.features)
    n_missing = sum(str(s) not in feat_map for s in df["stimulus_id"].unique())
    if n_missing:
        print(f"⚠ stimuli ที่ไม่มี feature: {n_missing} → ตัดทิ้ง")
        df = df[df["stimulus_id"].astype(str).isin(feat_map)]

    fold = make_user_folds(df, seed=args.seed)[args.fold]
    rows = []

    for dom in ["art", "fashion", "landscape"]:
        sub = df[df["domain"] == dom]
        shared = fit_shared_emotion_model(
            sub[sub["user_id"].isin(fold["general"])], feat_map)

        per_user, emo_rs = [], []
        for uid in fold["target"]:
            df_u = sub[sub["user_id"] == uid]
            r = eval_target_user(df_u, feat_map, shared, args.n_train, args.seed)
            if r is not None:
                emo_rs.append(r.pop("_emo_r"))
                per_user.append(r)

        for setting in ["Direct", "Pop-emo", "Pers-emo", "Delta"]:
            cccs = np.array([r[setting]["ccc"] for r in per_user])
            sccs = np.array([r[setting]["scc"] for r in per_user])
            rows.append({"setting": setting, "domain": dom,
                         "n_users": len(per_user),
                         "CCC": cccs.mean(), "CCC_std": cccs.std(),
                         "SCC": np.nanmean(sccs)})
        print(f"[{dom}] per-user emotion prediction r (เฉลี่ย 7 ตัว, test): "
              f"{np.nanmean(emo_rs):.3f}")

    out = pd.DataFrame(rows)
    print("\n" + "=" * 76)
    print(f"ACHIEVABLE PIPELINE (linear, fold {args.fold}, "
          f"support={args.n_train})")
    print("=" * 76)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    piv = out.pivot_table(index="setting", values=["CCC", "SCC"], aggfunc="mean")
    print("\nเฉลี่ยข้าม 3 domains:")
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nจุดอ้างอิง: P-oracle=.720 | S-oracle=.328 | ICI(paper)=.423")
    print("อ่านผล: Pers-emo ≥ Direct → emotion bottleneck ไม่เสีย accuracy "
          "(ชนะที่ interpretability)")
    print("        Pers-emo > Direct → bottleneck เป็น prior ที่ดี = finding ใหญ่")

    out.to_csv("exp075_results.csv", index=False)
    print("\nบันทึกผลที่ exp075_results.csv")


if __name__ == "__main__":
    main()
