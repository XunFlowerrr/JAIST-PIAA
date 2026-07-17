"""
Exp3: Emotion-Help Case Analysis — emotion-mediation ช่วย "เมื่อไหร่"
=======================================================================
เปลี่ยนจากรายงานค่าเฉลี่ย (+0.073) เป็นเข้าใจกลไก:
  2.1 delta_u = Hybrid−Direct ต่อ user (n=100) — ใครได้/ใครเสีย
  2.2 อะไรทำนาย delta: emo_r, rating variance, Direct CCC, n ratings
  2.3 แยกตาม domain + dominant emotion ของภาพ (เทียบ stability จาก RQ4)
  2.4 case studies: 3 ภาพที่ emotion ช่วยสุด / 3 ภาพที่แย่สุด (พร้อม path รูป)

ทุกตัวเลข: fair split + dedup(mean) + StandardScaler + CLIP frozen, 5 folds
Outputs (output/): emotion_help_analysis.csv, emotion_help_correlations.csv,
  emotion_help_by_domain.csv, emotion_help_by_emotion.csv,
  emotion_help_per_image.csv, emotion_help_case_studies.csv, plots/*.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (load_interactions, load_official_folds,
                               load_piaa_image_splits)
from experiments.exp1_main import (CORE7, cross_fit, fit_shared_emotion_model,
                                   load_features, new_ridge)

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "output"
PLOTS = OUT / "plots"

BLUE = "#2563EB"
GRAY = "#9CA3AF"
INK = "#374151"


def style_ax(ax):
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK)


# ──────────────────────────────────────────────────────────────────────
# Part 1 — user-level (จาก exp1_per_user.csv ที่มีอยู่)
# ──────────────────────────────────────────────────────────────────────
def user_level():
    pu = pd.read_csv(OUT / "exp1_per_user.csv")
    pu = pu[pu.n_train == 100]
    piv = pu.pivot_table(index=["fold", "domain", "user_id"],
                         columns="setting", values="ccc").reset_index()
    emo = (pu.drop_duplicates(["fold", "domain", "user_id"])
             [["fold", "domain", "user_id", "emo_r_delta"]])
    df = piv.merge(emo, on=["fold", "domain", "user_id"])
    df["delta"] = df["Hybrid"] - df["Direct"]

    # rating variance + n unique ต่อ user-domain (dedup mean ก่อน)
    r = load_interactions(str(PROJ / "Dataset" / "maked")).dropna(subset=["overall"])
    g = (r.groupby(["user_id", "domain", "stimulus_id"])["overall"].mean()
          .reset_index())
    stats = (g.groupby(["user_id", "domain"])["overall"]
              .agg(rating_var="var", n_unique="count").reset_index())
    df = df.merge(stats, on=["user_id", "domain"], how="left")
    df = df.rename(columns={"Direct": "direct_ccc", "Hybrid": "hybrid_ccc",
                            "emo_r_delta": "emo_r"})
    keep = ["fold", "domain", "user_id", "direct_ccc", "hybrid_ccc", "delta",
            "emo_r", "rating_var", "n_unique"]
    df[keep].to_csv(OUT / "emotion_help_analysis.csv", index=False)
    return df[keep]


def correlations(df):
    rows = []
    feats = ["emo_r", "rating_var", "direct_ccc", "n_unique"]
    for dom in ["ALL"] + sorted(df.domain.unique()):
        sub = df if dom == "ALL" else df[df.domain == dom]
        for f in feats:
            m = sub[["delta", f]].dropna()
            pr, pp = pearsonr(m["delta"], m[f])
            sr, sp = spearmanr(m["delta"], m[f])
            rows.append({"domain": dom, "feature": f, "n": len(m),
                         "pearson_r": round(pr, 3), "pearson_p": pp,
                         "spearman_r": round(sr, 3), "spearman_p": sp})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "emotion_help_correlations.csv", index=False)
    return out


def plots_user(df, corr):
    PLOTS.mkdir(exist_ok=True)
    # histogram of delta
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(df["delta"], bins=40, color=BLUE, alpha=0.85, edgecolor="white",
            linewidth=0.5)
    ax.axvline(0, color=INK, lw=1.2, ls="--")
    pos = float((df["delta"] > 0).mean() * 100)
    ax.set_xlabel("Δ CCC (Hybrid − Direct), n_train=100")
    ax.set_ylabel("users × domains")
    ax.set_title(f"Who does emotion-mediation help?  positive: {pos:.1f}%")
    style_ax(ax)
    fig.tight_layout(); fig.savefig(PLOTS / "emotion_help_hist.png", dpi=150)
    plt.close(fig)

    labels = {"emo_r": "emotion prediction accuracy (emo_r)",
              "rating_var": "user rating variance",
              "direct_ccc": "Direct CCC (baseline strength)",
              "n_unique": "n unique ratings"}
    for f, lab in labels.items():
        m = df[["delta", f]].dropna()
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.scatter(m[f], m["delta"], s=16, color=BLUE, alpha=0.5,
                   edgecolors="none")
        ax.axhline(0, color=GRAY, lw=1, ls="--")
        b, a = np.polyfit(m[f], m["delta"], 1)
        xs = np.linspace(m[f].min(), m[f].max(), 50)
        ax.plot(xs, a + b * xs, color=INK, lw=1.6)
        r = corr[(corr.domain == "ALL") & (corr.feature == f)].pearson_r.iloc[0]
        ax.set_xlabel(lab); ax.set_ylabel("Δ CCC (Hybrid − Direct)")
        ax.set_title(f"delta vs {f}   (Pearson r = {r:+.2f})")
        style_ax(ax)
        fig.tight_layout()
        fig.savefig(PLOTS / f"emotion_help_scatter_{f}.png", dpi=150)
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# Part 2 — per-image predictions (rerun CLIP frozen, n=100, เก็บ pred ต่อภาพ)
# ──────────────────────────────────────────────────────────────────────
def per_image_predictions(seed=42, n_train=100):
    df = load_interactions(str(PROJ / "Dataset" / "maked")).dropna(
        subset=CORE7 + ["overall"])
    fm = load_features(str(PROJ / "clip_features.npz"))
    df = df[df["stimulus_id"].astype(str).isin(fm)]
    root = (PROJ / "Dataset").resolve()
    folds = load_official_folds(root)
    sf2sid = dict(zip(df["sample_file"].astype(str),
                      df["stimulus_id"].astype(str)))
    piaa = load_piaa_image_splits(root, sf2sid)

    rows = []
    for fi, fold in enumerate(folds):
        for dom in ["art", "fashion", "landscape"]:
            sub = df[df["domain"] == dom]
            shared = fit_shared_emotion_model(
                sub[sub["user_id"].isin(fold["general"])], fm)
            sd = piaa[fi].get(dom, {})
            for uid in fold["target"]:
                su = sd.get(uid)
                if su is None:
                    continue
                du = sub[sub["user_id"] == uid]
                agg = du.groupby(du["stimulus_id"].astype(str))[
                    ["overall"] + CORE7].mean()
                tr_ids = [s for s in su["train"] if s in agg.index][:n_train]
                te_ids = [s for s in su["test"] if s in agg.index]
                if len(tr_ids) < n_train or len(te_ids) < 20:
                    continue
                tr, te = agg.loc[tr_ids], agg.loc[te_ids]
                Xtr = np.stack([fm[s] for s in tr_ids])
                Xte = np.stack([fm[s] for s in te_ids])
                ytr = tr["overall"].to_numpy(float)
                yte = te["overall"].to_numpy(float)
                Etr = tr[CORE7].to_numpy(float)
                Ete = te[CORE7].to_numpy(float)

                m = new_ridge(); m.fit(Xtr, ytr)
                pred_d = m.predict(Xte)                       # Direct
                Ptr, Pte = shared.predict(Xtr), shared.predict(Xte)
                D_oof = Ptr + cross_fit(Xtr, Etr - Ptr, seed=seed)
                dm = new_ridge(); dm.fit(Xtr, Etr - Ptr)
                E_corr_te = Pte + dm.predict(Xte)             # personal emotions
                m2 = new_ridge(); m2.fit(D_oof, ytr)
                pred_delta = m2.predict(E_corr_te)
                resid = ytr - m2.predict(D_oof)
                gres = new_ridge(); gres.fit(Xtr, resid)
                pred_h = pred_delta + gres.predict(Xte)       # Hybrid

                for j, sid in enumerate(te_ids):
                    row = {"fold": fi, "domain": dom, "user_id": uid,
                           "stimulus_id": sid, "y_true": yte[j],
                           "pred_direct": pred_d[j], "pred_hybrid": pred_h[j]}
                    for k, e in enumerate(CORE7):
                        row[f"emoT_{e}"] = Ete[j, k]
                        row[f"emoP_{e}"] = E_corr_te[j, k]
                    rows.append(row)
        print(f"fold {fi} done ({len(rows)} rows)", flush=True)
    pi = pd.DataFrame(rows)
    pi.to_csv(OUT / "emotion_help_per_image_raw.csv", index=False)
    return pi


# ──────────────────────────────────────────────────────────────────────
# Part 3 — image-level aggregation + by-domain/emotion + case studies
# ──────────────────────────────────────────────────────────────────────
def image_level(pi, df_user):
    pi = pi.copy()
    pi["err_d"] = (pi.pred_direct - pi.y_true).abs()
    pi["err_h"] = (pi.pred_hybrid - pi.y_true).abs()
    pi["improve"] = pi.err_d - pi.err_h          # + = emotion ช่วยภาพนี้

    img = (pi.groupby(["domain", "stimulus_id"])
             .agg(n_users=("user_id", "nunique"),
                  improve_mean=("improve", "mean"),
                  err_d=("err_d", "mean"), err_h=("err_h", "mean"),
                  **{f"emoT_{e}": (f"emoT_{e}", "mean") for e in CORE7})
             .reset_index())
    img.to_csv(OUT / "emotion_help_per_image.csv", index=False)

    # by domain (user-level delta + image-level improve)
    bd = (df_user.groupby("domain")
          .agg(n_users=("user_id", "count"), delta_mean=("delta", "mean"),
               delta_median=("delta", "median"),
               pct_positive=("delta", lambda s: float((s > 0).mean() * 100)))
          .reset_index())
    bi = img.groupby("domain")["improve_mean"].mean().rename("img_improve_mean")
    bd = bd.merge(bi, on="domain")
    bd.round(4).to_csv(OUT / "emotion_help_by_domain.csv", index=False)

    # by dominant emotion ของภาพ (z-score ต่อ emotion ก่อน เพราะ base rate ต่างกัน)
    Z = img[[f"emoT_{e}" for e in CORE7]].apply(
        lambda c: (c - c.mean()) / (c.std() + 1e-9))
    img["dominant_emotion"] = Z.idxmax(axis=1).str.replace("emoT_", "")
    be = (img.groupby("dominant_emotion")
             .agg(n_images=("stimulus_id", "count"),
                  improve_mean=("improve_mean", "mean"),
                  improve_median=("improve_mean", "median"))
             .reset_index().sort_values("improve_mean", ascending=False))
    # join RQ4 stability ถ้ามี
    # หมายเหตุ: อย่าเช็ค dtype == object เพื่อหาคอลัมน์ข้อความ — pandas 3.0
    # เปลี่ยน text column เป็น dtype 'str' ทำให้เช็คแบบนั้นไม่เจออะไรเลย
    try:
        rq4 = pd.read_csv(OUT / "rq4_per_emotion_consistency.csv")
        num_cols = [c for c in rq4.columns
                    if pd.api.types.is_numeric_dtype(rq4[c])]
        emo_cols = [c for c in rq4.columns if c not in num_cols]
        if not emo_cols or not num_cols:
            raise ValueError(f"unexpected rq4 schema: {list(rq4.columns)}")
        stab = rq4[[emo_cols[0], num_cols[0]]].copy()
        stab.columns = ["dominant_emotion", "rq4_stability"]
        be = be.merge(stab, on="dominant_emotion", how="left")
        if be["rq4_stability"].isna().all():
            raise ValueError("rq4 join matched 0 emotions (ชื่อ emotion ไม่ตรงกัน?)")
        r_stab = spearmanr(be["improve_mean"], be["rq4_stability"])
        print(f"[2.3] delta vs RQ4 emotion stability: "
              f"Spearman r = {r_stab.statistic:+.3f} (p = {r_stab.pvalue:.3f}, "
              f"n = {len(be)} emotions)")
    except Exception as ex:
        # อย่าเงียบ — 2.3 ใน SPEC ต้องการ join นี้
        print(f"!! rq4 join FAILED: {type(ex).__name__}: {ex}")
        raise
    be.round(4).to_csv(OUT / "emotion_help_by_emotion.csv", index=False)

    # bar plot by dominant emotion
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(be.dominant_emotion, be.improve_mean, color=BLUE, alpha=0.9,
           width=0.62)
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylabel("mean |err_Direct| − |err_Hybrid|  (＋ = emotion helps)")
    ax.set_title("Where does emotion-mediation help? (by image's dominant emotion)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "emotion_help_by_emotion.png", dpi=150)
    plt.close(fig)

    return img, pi


def case_studies(img, pi):
    # ภาพที่มีหลาย user พอ (>=3) เพื่อไม่ให้ case เป็น noise คนเดียว
    solid = img[img.n_users >= 3]
    best = solid.nlargest(3, "improve_mean")
    worst = solid.nsmallest(3, "improve_mean")

    # map path รูป
    r = pd.read_csv(PROJ / "Dataset" / "maked" / "ratings.csv")
    sid2file = dict(zip(r["sample_id"].astype(str), r["sample_file"].astype(str)))
    from data.finetune_clip import build_path_map, resolve
    pmap = build_path_map(PROJ / "Dataset" / "sample")

    rows = []
    for kind, part in [("emotion_helps", best), ("emotion_hurts", worst)]:
        for _, im in part.iterrows():
            sid = im.stimulus_id
            sf = sid2file.get(str(sid), "")
            path = pmap.get(resolve(sf))
            sub = pi[(pi.stimulus_id == sid)]
            row = {"case": kind, "stimulus_id": sid, "domain": im.domain,
                   "sample_file": sf, "image_path": str(path) if path else "",
                   "n_users": int(im.n_users),
                   "improve_mean": round(float(im.improve_mean), 3),
                   "err_direct": round(float(im.err_d), 3),
                   "err_hybrid": round(float(im.err_h), 3),
                   "y_true_mean": round(float(sub.y_true.mean()), 2),
                   "pred_direct_mean": round(float(sub.pred_direct.mean()), 2),
                   "pred_hybrid_mean": round(float(sub.pred_hybrid.mean()), 2)}
            for e in CORE7:
                row[f"emo_true_{e}"] = round(float(sub[f"emoT_{e}"].mean()), 2)
                row[f"emo_pred_{e}"] = round(float(sub[f"emoP_{e}"].mean()), 2)
            rows.append(row)
    cs = pd.DataFrame(rows)
    cs.to_csv(OUT / "emotion_help_case_studies.csv", index=False)
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_rerun", action="store_true",
                    help="ใช้ per_image_raw.csv เดิมถ้ามี")
    args = ap.parse_args()
    PLOTS.mkdir(exist_ok=True)

    print("=== Part 1: user-level ===", flush=True)
    df = user_level()
    n = len(df); pos = (df.delta > 0).mean() * 100
    print(f"user-domain pairs: {n} (129 users x 3 domains, 5 folds partition)")
    print(f"positive delta: {pos:.1f}% | mean {df.delta.mean():+.4f} | "
          f"median {df.delta.median():+.4f}")
    corr = correlations(df)
    print(corr[corr.domain == 'ALL'].to_string(index=False))
    plots_user(df, corr)

    print("=== Part 2: per-image predictions ===", flush=True)
    raw = OUT / "emotion_help_per_image_raw.csv"
    if args.skip_rerun and raw.exists():
        pi = pd.read_csv(raw, dtype={"stimulus_id": str})
    else:
        pi = per_image_predictions()

    print("=== Part 3: image-level + cases ===", flush=True)
    img, pi = image_level(pi, df)
    cs = case_studies(img, pi)
    print(cs[["case", "stimulus_id", "domain", "improve_mean",
              "err_direct", "err_hybrid"]].to_string(index=False))
    print("\nDone. outputs in output/emotion_help_* and output/plots/")


if __name__ == "__main__":
    main()
