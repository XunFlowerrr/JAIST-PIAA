"""
Experiment 1 (ฉบับเต็ม) — 5-fold × 6 conditions × support sweep
=================================================================
อัปเกรดจาก exp075:
  • รันครบ 5 folds (ทุก user เป็น target คนละ 1 ครั้ง → ครอบคลุม 129 คน)
  • cross-fitting: ชั้น 2 fit บน out-of-fold predictions ของชั้น 1
    (กัน optimism bias จากการ fit สองชั้นบน support เดียวกัน)
  • เพิ่ม Hybrid = Delta emotions → weights + image residual บน score
    (Variant C, สไตล์ Liu & Wagemans 2026)
  • support sweep: --n_train_list 10,25,50,100 → ได้ learning curve (RQ4) ในรันเดียว
  • บันทึก per-user results สำหรับทำ paired statistics ทีหลัง

Conditions:
  P-oracle : GT personal emotions → weights        (เพดาน, อ้างอิง)
  Direct   : CLIP → overall                        (Linear-Hidden baseline)
  Pop-emo  : shared emotion predictor → weights
  Pers-emo : per-user CLIP→emotion → weights
  Delta    : pop emotion + per-user residual correction → weights
  Hybrid   : Delta + per-user image residual บน overall score

วิธีใช้:
  python exp1_main.py --data_dir Dataset/maked --features clip_features.npz \
         --n_train_list 10,25,50,100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (EMOTION_COLS, load_interactions,
                               load_official_folds, load_piaa_image_splits)

CORE7 = [c for c in EMOTION_COLS if c not in ("like", "beautiful")]
ALPHAS = np.logspace(-2, 3, 11)
SETTINGS = ["P-oracle", "Direct", "Pop-emo", "Pers-emo", "Delta", "Hybrid"]


def ccc(y_true, y_pred):
    mt, mp = y_true.mean(), y_pred.mean()
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = y_true.var() + y_pred.var() + (mt - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def scc(y_true, y_pred):
    s = spearmanr(y_true, y_pred).statistic
    return float(s) if np.isfinite(s) else np.nan


def new_ridge():
    # StandardScaler + RidgeCV (ตาม Ryu&Yanaka) — จำเป็นสำหรับ feature มิติสูง
    # เช่น VLM 4096-dim (ถ้าไม่ scale RidgeCV shrink หนักจน CCC พัง); CLIP แทบไม่ต่าง
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def cross_fit(X, Y, n_splits=5, seed=0):
    """คืน out-of-fold predictions ของ RidgeCV (multi-output ได้)"""
    Y = np.asarray(Y, float)
    oof = np.zeros_like(Y) if Y.ndim > 1 else np.zeros(len(Y))
    kf = KFold(n_splits=min(n_splits, len(X)), shuffle=True, random_state=seed)
    for tr_i, va_i in kf.split(X):
        m = new_ridge()
        m.fit(X[tr_i], Y[tr_i])
        oof[va_i] = m.predict(X[va_i])
    return oof


def load_features(path):
    z = np.load(path, allow_pickle=True)
    return {str(s): f for s, f in zip(z["stimulus_ids"], z["features"])}


def X_of(part, fm):
    return np.stack([fm[str(s)] for s in part["stimulus_id"]])


def fit_shared_emotion_model(df_general, fm):
    pop = df_general.groupby("stimulus_id")[CORE7].mean()
    X = np.stack([fm[str(s)] for s in pop.index])
    m = new_ridge()
    m.fit(X, pop.to_numpy(float))
    return m


def eval_user(df_u, fm, shared, train_ids, test_ids, n_train, seed):
    """ประเมิน 6 conditions ของ user เดียว ที่ support size = n_train
    ใช้ภาพ train/test เจาะจงจาก PIAA split ของพี่ (ชุดเดียวกับ ICI/MIR)
    → เทียบ Ridge กับ ICI/MIR ได้ apples-to-apples
    test set คงที่ (50 รูป) ทุก n_train เพื่อเทียบ learning curve ได้ตรง"""
    # dedup: 1 แถวต่อ stimulus (เฉลี่ย rating ซ้ำ test-retest ~5% ของข้อมูล)
    # → ได้ 100/50 unique เป๊ะ ตรง protocol เปเปอร์ (เดิม set_index ทำให้ dup ปนเข้ามา)
    agg = df_u.groupby(df_u["stimulus_id"].astype(str))[["overall"] + CORE7].mean()
    tr_avail = [s for s in train_ids if s in agg.index]  # คงลำดับตาม train_PIAA.txt
    te_ids = [s for s in test_ids if s in agg.index]
    if len(tr_avail) < n_train or len(te_ids) < 20:
        return None
    tr_ids = tr_avail[:n_train]                          # subsample N รูปแรก
    tr, te = agg.loc[tr_ids], agg.loc[te_ids]

    Xtr = np.stack([fm[s] for s in tr_ids])
    Xte = np.stack([fm[s] for s in te_ids])
    ytr = tr["overall"].to_numpy(float)
    yte = te["overall"].to_numpy(float)
    Etr = tr[CORE7].to_numpy(float)
    Ete = te[CORE7].to_numpy(float)
    res = {}

    def rec(name, pred):
        res[name] = {"ccc": ccc(yte, pred), "scc": scc(yte, pred)}

    # ── P-oracle: GT emotions ทั้ง train/test ─────────────────────────
    m = new_ridge(); m.fit(Etr, ytr)
    rec("P-oracle", m.predict(Ete))

    # ── Direct ────────────────────────────────────────────────────────
    m = new_ridge(); m.fit(Xtr, ytr)
    rec("Direct", m.predict(Xte))

    # ── Pop-emo ───────────────────────────────────────────────────────
    Ptr, Pte = shared.predict(Xtr), shared.predict(Xte)
    m = new_ridge(); m.fit(Ptr, ytr)
    rec("Pop-emo", m.predict(Pte))

    # ── Pers-emo (cross-fitted) ───────────────────────────────────────
    Etr_oof = cross_fit(Xtr, Etr, seed=seed)
    emo_u = new_ridge(); emo_u.fit(Xtr, Etr)
    m = new_ridge(); m.fit(Etr_oof, ytr)
    rec("Pers-emo", m.predict(emo_u.predict(Xte)))

    # ── Delta (cross-fitted) ──────────────────────────────────────────
    Dtr_oof = Ptr + cross_fit(Xtr, Etr - Ptr, seed=seed)
    delta = new_ridge(); delta.fit(Xtr, Etr - Ptr)
    Ete_delta = Pte + delta.predict(Xte)
    m2 = new_ridge(); m2.fit(Dtr_oof, ytr)
    pred_delta_te = m2.predict(Ete_delta)
    rec("Delta", pred_delta_te)

    # ── Hybrid: Delta core (frozen) + image residual บน score ─────────
    pred_delta_tr_oof = m2.predict(Dtr_oof)          # ใช้ oof ของชั้น emotion
    resid = ytr - pred_delta_tr_oof
    g = new_ridge(); g.fit(Xtr, resid)
    rec("Hybrid", pred_delta_te + g.predict(Xte))

    # คุณภาพ emotion (Delta version) บน test — ไว้รายงานใน paper
    rs = [np.corrcoef(Ete[:, j], Ete_delta[:, j])[0, 1]
          for j in range(len(CORE7))
          if Ete[:, j].std() > 0 and Ete_delta[:, j].std() > 0]
    res["_emo_r_delta"] = float(np.nanmean(rs)) if rs else np.nan
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--n_train_list", default="100",
                    help="เช่น 10,25,50,100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_prefix", default="exp1",
                    help="prefix สำหรับไฟล์ output เช่น exp1 หรือ exp1_qwen2")
    args = ap.parse_args()
    n_list = [int(x) for x in args.n_train_list.split(",")]

    df = load_interactions(args.data_dir).dropna(subset=CORE7 + ["overall"])
    fm = load_features(args.features)
    df = df[df["stimulus_id"].astype(str).isin(fm)]
    # ใช้ user split + per-user image split จาก Dataset/split/v3_fold*/
    # (ภาพชุดเดียวกับ ICI/MIR ของพี่ → เทียบ apples-to-apples ได้)
    # Dataset/split/ เป็น sibling ของ Dataset/maked/ (args.data_dir) ไม่ใช่ลูกของมัน
    dataset_root = Path(args.data_dir).resolve().parent
    folds = load_official_folds(dataset_root)
    sf2sid = dict(zip(df["sample_file"].astype(str),
                      df["stimulus_id"].astype(str)))
    piaa_splits = load_piaa_image_splits(dataset_root, sf2sid)

    per_user_rows = []
    for fi, fold in enumerate(folds):
        for dom in ["art", "fashion", "landscape"]:
            sub = df[df["domain"] == dom]
            shared = fit_shared_emotion_model(
                sub[sub["user_id"].isin(fold["general"])], fm)
            splits_dom = piaa_splits[fi].get(dom, {})
            for uid in fold["target"]:
                su = splits_dom.get(uid)
                if su is None:
                    continue
                df_u = sub[sub["user_id"] == uid]
                for n_tr in n_list:
                    r = eval_user(df_u, fm, shared,
                                  su["train"], su["test"], n_tr, args.seed)
                    if r is None:
                        continue
                    emo_r = r.pop("_emo_r_delta")
                    for setting, v in r.items():
                        per_user_rows.append({
                            "fold": fi, "domain": dom, "user_id": uid,
                            "n_train": n_tr, "setting": setting,
                            "ccc": v["ccc"], "scc": v["scc"],
                            "emo_r_delta": emo_r,
                        })
        print(f"fold {fi} เสร็จ ({len(per_user_rows)} rows สะสม)")

    pu = pd.DataFrame(per_user_rows)
    # เขียนไปที่ <project_root>/output เสมอ (ไม่ขึ้นกับ CWD)
    # กันเคสรันแบบ detached ที่ CWD ไม่ใช่ project root แล้วผลตกผิดที่
    out_dir = Path(__file__).resolve().parents[2] / "output"
    out_dir.mkdir(exist_ok=True)
    pu_path = out_dir / f"{args.out_prefix}_per_user.csv"
    pu.to_csv(pu_path, index=False)

    # ตารางหลัก: เฉลี่ยข้าม user (แต่ละ user นับครั้งเดียวเพราะ folds partition)
    summary = (pu.groupby(["setting", "n_train", "domain"])
                 .agg(CCC=("ccc", "mean"), CCC_std=("ccc", "std"),
                      SCC=("scc", "mean"), n=("ccc", "size"))
                 .reset_index())
    sum_path = out_dir / f"{args.out_prefix}_summary.csv"
    summary.to_csv(sum_path, index=False)

    for n_tr in n_list:
        s = summary[summary["n_train"] == n_tr]
        print("\n" + "=" * 76)
        print(f"SUPPORT = {n_tr}  (เฉลี่ยข้ามทุก user ครบ 5 folds)")
        print("=" * 76)
        piv = s.pivot_table(index="setting", columns="domain",
                            values="CCC").reindex(SETTINGS)
        piv["avg"] = piv.mean(axis=1)
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nemo_r (Delta) เฉลี่ย:",
          f"{pu.drop_duplicates(['user_id','domain','n_train'])['emo_r_delta'].mean():.3f}")
    print("จุดอ้างอิง paper: ICI CCC — art .493 / fashion .319 / landscape .458 / avg .423")
    print(f"\nFiles: {sum_path}  {pu_path}")


if __name__ == "__main__":
    main()
