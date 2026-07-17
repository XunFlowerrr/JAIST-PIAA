"""
Exp2: Trait-conditioned emotion mediation (แก้คอขวด emotion prediction)
=========================================================================
คอขวดจาก exp1: ทำนายอารมณ์ส่วนตัวได้แค่ r~0.27 เพราะ Delta เรียน residual
ต่อ user จากภาพ support เท่านั้น (ไม่มีการแชร์ความรู้ข้ามคน)

แนวคิด: individual differences มีโครงสร้าง — เรียนจาก general users (104 คน,
~23k ratings ต่อ fold-domain) ว่า "traits แบบไหน เบี่ยงอารมณ์จากประชากรยังไง"

  E_u(i) = E_pop(i) + g( [traits_u, E_pop(i), traits_u ⊗ E_pop(i)] )

แล้วใช้กับ target user ได้ทันที (zero-shot) หรือรวมกับ per-user delta (few-shot)

Settings ที่วัด (เทียบคู่ในสคริปต์เดียว เพื่อ paired stats เป๊ะ):
  n=0  : Pop-zero (สูตรประชากร ไม่ personalize)  vs  Trait-zero (traits→สูตรส่วนตัว)
  n>0  : Delta / Hybrid (base=E_pop, จาก exp1)  vs  Trait-Delta / Trait-Hybrid (base=E_trait)

วัดคุณภาพ emotion ด้วย: emo_r ของ E_pop / E_trait / E_delta / E_trait_delta บน test

วิธีใช้:
  python src/experiments/exp2_trait_mediation.py --data_dir Dataset/maked \
    --features_pattern "clip_ftpf_emotion_fold{fold}.npz" --traits traits.npz \
    --n_train_list 10,25,50,100 --out_prefix exp2_trait
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (load_interactions, load_official_folds,
                               load_piaa_image_splits)
from experiments.exp1_main import (ALPHAS, CORE7, ccc, cross_fit,
                                   load_features, new_ridge, scc)
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parents[2]

# alpha กว้างถึง 1e7 — ให้ CV เลือก shrink แรงๆ ได้ (ถ้า traits ไม่มีข้อมูลจริง
# โมเดลจะ degrade กลับไปหา population อย่างสุภาพ แทนที่จะพ่น noise)
TRAIT_ALPHAS = np.logspace(0, 7, 8)


def fit_grouped_ridge(X, Y, groups, alphas=TRAIT_ALPHAS, n_splits=3):
    """Ridge multi-output เลือก alpha ด้วย GroupKFold ตาม user
    (กัน leakage: rating ของคนเดียวกันห้ามอยู่ทั้ง train/val ตอนเลือก alpha)"""
    gkf = GroupKFold(n_splits=n_splits)
    best_alpha, best_mse = None, np.inf
    for a in alphas:
        mse = 0.0
        for tr_i, va_i in gkf.split(X, Y, groups=groups):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a))
            m.fit(X[tr_i], Y[tr_i])
            mse += float(((m.predict(X[va_i]) - Y[va_i]) ** 2).mean())
        if mse < best_mse:
            best_mse, best_alpha = mse, a
    final = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final.fit(X, Y)
    return final, best_alpha


def raw_ridge():
    """Ridge ไม่มี scaler — ใช้กับ emotion 7 มิติ (สเกลเดียวกันอยู่แล้ว)
    เพื่อให้ weights ตีความ/ถ่ายโอนข้าม user ได้ตรงๆ"""
    return RidgeCV(alphas=ALPHAS)


def trait_interact(traits_u: np.ndarray, E: np.ndarray) -> np.ndarray:
    """สร้าง feature [traits, E, traits⊗E] ต่อแถว — traits_u [T], E [n,7] → [n, T+7+7T]"""
    n = len(E)
    T = np.repeat(traits_u[None, :], n, axis=0)          # [n,T]
    inter = (E[:, :, None] * traits_u[None, None, :]).reshape(n, -1)  # [n,7T]
    return np.concatenate([T, E, inter], axis=1)


def emo_r(E_true, E_pred):
    rs = [np.corrcoef(E_true[:, j], E_pred[:, j])[0, 1]
          for j in range(E_true.shape[1])
          if E_true[:, j].std() > 0 and E_pred[:, j].std() > 0]
    return float(np.nanmean(rs)) if rs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--features_pattern", required=True)
    ap.add_argument("--traits", default="traits.npz")
    ap.add_argument("--n_train_list", default="10,25,50,100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_prefix", default="exp2_trait")
    args = ap.parse_args()
    n_list = [int(x) for x in args.n_train_list.split(",")]

    tz = np.load(PROJ / args.traits, allow_pickle=True)
    trait_of = {int(u): tz["traits"][k] for k, u in enumerate(tz["user_ids"])}

    df = load_interactions(args.data_dir).dropna(subset=CORE7 + ["overall"])
    root = Path(args.data_dir).resolve().parent
    folds = load_official_folds(root)
    sf2sid = dict(zip(df["sample_file"].astype(str), df["stimulus_id"].astype(str)))
    piaa = load_piaa_image_splits(root, sf2sid)

    rows = []
    for fi, fold in enumerate(folds):
        fm = load_features(str(PROJ / args.features_pattern.format(fold=fi + 1)))
        dff = df[df["stimulus_id"].astype(str).isin(fm)]
        for dom in ["art", "fashion", "landscape"]:
            sub = dff[dff["domain"] == dom]
            gen = sub[sub["user_id"].isin(fold["general"])]

            # ── pop emotion model (เหมือน exp1) ──────────────────────────
            pop = gen.groupby("stimulus_id")[CORE7].mean()
            Xpop = np.stack([fm[str(s)] for s in pop.index])
            shared = new_ridge(); shared.fit(Xpop, pop.to_numpy(float))

            # cache E_pop_pred ต่อ stimulus (ใช้ซ้ำทุกที่)
            all_sids = sub["stimulus_id"].astype(str).unique()
            Epop_of = dict(zip(all_sids, shared.predict(
                np.stack([fm[s] for s in all_sids]))))

            # ── PCA ลดมิติ traits (fit บน general users เท่านั้น) ────────
            # เหตุผล: มี user แค่ 104 คน แต่ trait 115 มิติ × interaction 7 อารมณ์
            # → ต้องบีบก่อน ไม่งั้น interaction memorize ตัวตน user
            gen_uids = [int(u) for u in gen["user_id"].unique()
                        if int(u) in trait_of]
            Tgen = np.stack([trait_of[u] for u in gen_uids])
            pca = PCA(n_components=min(20, len(gen_uids) - 1), random_state=0)
            pca.fit(Tgen)
            red_of = {u: pca.transform(trait_of[u][None, :])[0]
                      for u in trait_of}

            # ── trait residual model: เทรนบน general users ──────────────
            Xg, Rg, ug = [], [], []
            per_user_w = []          # (traits_red, weights[8]) สำหรับ zero-shot
            pop_rows_E, pop_rows_y = [], []   # สำหรับ Pop-zero baseline
            for uid, du in gen.groupby("user_id"):
                if int(uid) not in trait_of:
                    continue
                tr_u = red_of[int(uid)]
                agg = du.groupby(du["stimulus_id"].astype(str))[
                    ["overall"] + CORE7].mean()
                E_gt = agg[CORE7].to_numpy(float)
                y = agg["overall"].to_numpy(float)
                Ep = np.stack([Epop_of[s] for s in agg.index])
                Xg.append(trait_interact(tr_u, Ep))
                Rg.append(E_gt - Ep)
                ug += [int(uid)] * len(agg)
                pop_rows_E.append(Ep); pop_rows_y.append(y)
                # per-user personal score formula (GT emotions → score)
                if len(agg) >= 30:
                    m = raw_ridge(); m.fit(E_gt, y)
                    per_user_w.append((tr_u, np.concatenate(
                        [m.coef_, [m.intercept_]])))
            Xg = np.concatenate(Xg); Rg = np.concatenate(Rg)
            ug = np.array(ug)
            trait_model, alpha_t = fit_grouped_ridge(Xg, Rg, ug)

            # traits → personal score weights (zero-shot formula)
            # 1 แถวต่อ user → LOO ระดับ user อยู่แล้ว แต่ขยาย alpha ให้ shrink แรงได้
            Tw = np.stack([t for t, _ in per_user_w])
            Ww = np.stack([w for _, w in per_user_w])
            w_model = make_pipeline(StandardScaler(),
                                    RidgeCV(alphas=TRAIT_ALPHAS))
            w_model.fit(Tw, Ww)
            print(f"  f{fi}/{dom}: trait alpha={alpha_t:.0e}", flush=True)

            # Pop-zero baseline: สูตรประชากรเดียว (E_pop → score) จาก general ratings
            pop_score = raw_ridge()
            pop_score.fit(np.concatenate(pop_rows_E), np.concatenate(pop_rows_y))

            # ── ประเมิน target users ─────────────────────────────────────
            sd = piaa[fi].get(dom, {})
            for uid in fold["target"]:
                su = sd.get(uid)
                if su is None or int(uid) not in trait_of:
                    continue
                tr_u = red_of[int(uid)]   # traits ผ่าน PCA เดียวกับ general
                du = sub[sub["user_id"] == uid]
                agg = du.groupby(du["stimulus_id"].astype(str))[
                    ["overall"] + CORE7].mean()
                tr_avail = [s for s in su["train"] if s in agg.index]
                te_ids = [s for s in su["test"] if s in agg.index]
                if len(tr_avail) < max(n_list) or len(te_ids) < 20:
                    continue
                te = agg.loc[te_ids]
                yte = te["overall"].to_numpy(float)
                Ete_gt = te[CORE7].to_numpy(float)
                Epop_te = np.stack([Epop_of[s] for s in te_ids])
                Etrait_te = Epop_te + trait_model.predict(
                    trait_interact(tr_u, Epop_te))
                Xte_img = np.stack([fm[s] for s in te_ids])

                def rec(setting, n_tr, pred, extra=None):
                    rows.append({"fold": fi, "domain": dom, "user_id": uid,
                                 "n_train": n_tr, "setting": setting,
                                 "ccc": ccc(yte, pred), "scc": scc(yte, pred),
                                 **(extra or {})})

                # ── n = 0 (zero-shot) ────────────────────────────────────
                rec("Pop-zero", 0, pop_score.predict(Epop_te),
                    {"emo_r": emo_r(Ete_gt, Epop_te)})
                w = w_model.predict(tr_u[None, :])[0]
                rec("Trait-zero", 0, Etrait_te @ w[:len(CORE7)] + w[-1],
                    {"emo_r": emo_r(Ete_gt, Etrait_te)})

                # ── n > 0 ────────────────────────────────────────────────
                for n_tr in n_list:
                    tr_ids = tr_avail[:n_tr]
                    trd = agg.loc[tr_ids]
                    ytr = trd["overall"].to_numpy(float)
                    Etr_gt = trd[CORE7].to_numpy(float)
                    Xtr_img = np.stack([fm[s] for s in tr_ids])
                    Epop_tr = np.stack([Epop_of[s] for s in tr_ids])
                    Etrait_tr = Epop_tr + trait_model.predict(
                        trait_interact(tr_u, Epop_tr))

                    for base_name, Btr, Bte in [("", Epop_tr, Epop_te),
                                                ("Trait-", Etrait_tr, Etrait_te)]:
                        # Delta: per-user residual (cross-fitted) บน base
                        D_oof = Btr + cross_fit(Xtr_img, Etr_gt - Btr, seed=args.seed)
                        dm = new_ridge(); dm.fit(Xtr_img, Etr_gt - Btr)
                        E_corr_te = Bte + dm.predict(Xte_img)
                        m2 = new_ridge(); m2.fit(D_oof, ytr)
                        pred_d = m2.predict(E_corr_te)
                        rec(f"{base_name}Delta", n_tr, pred_d,
                            {"emo_r": emo_r(Ete_gt, E_corr_te)})
                        # Hybrid: + image residual บน score
                        resid = ytr - m2.predict(D_oof)
                        g = new_ridge(); g.fit(Xtr_img, resid)
                        rec(f"{base_name}Hybrid", n_tr,
                            pred_d + g.predict(Xte_img))
        print(f"fold {fi} done ({len(rows)} rows)", flush=True)

    pu = pd.DataFrame(rows)
    out = PROJ / "output"
    out.mkdir(exist_ok=True)
    pu.to_csv(out / f"{args.out_prefix}_per_user.csv", index=False)
    summ = (pu.groupby(["setting", "n_train"])
              .agg(CCC=("ccc", "mean"), SCC=("scc", "mean"),
                   emo_r=("emo_r", "mean"), n=("ccc", "size")).reset_index())
    summ.to_csv(out / f"{args.out_prefix}_summary.csv", index=False)
    piv = summ.pivot_table(index="setting", columns="n_train", values="CCC")
    print("\n=== CCC by setting x n_train ===")
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== emo_r (คุณภาพทำนายอารมณ์) ===")
    pe = summ.pivot_table(index="setting", columns="n_train", values="emo_r")
    print(pe.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
