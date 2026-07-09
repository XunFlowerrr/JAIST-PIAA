"""
Emotion-Help Case Study (งานที่ 2.4) — per-image analysis
==========================================================
Dump prediction ต่อ (user, test image) ของ CLIP frozen: Direct vs Hybrid
เพื่อหาภาพที่ emotion ช่วยชัดสุด / ทำให้แย่ชัดสุด (สำหรับ paper interpretability)

per-image improvement = |Direct_err| − |Hybrid_err|  (บวก = Hybrid ดีกว่า)
aggregate ต่อ stimulus (เฉลี่ยข้าม users ที่มีภาพนั้นใน test)

Output: emotion_help_perimage.csv (ต่อ user-image),
        emotion_help_case_studies.csv (top/bottom images + emotion breakdown + path)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (load_interactions, load_official_folds,
                               load_piaa_image_splits)
from experiments.exp1_main import (CORE7, cross_fit, fit_shared_emotion_model,
                                   load_features, new_ridge)

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "output"
N = 100


def main():
    df = load_interactions(str(PROJ / "Dataset" / "maked")).dropna(subset=CORE7 + ["overall"])
    fm = load_features(str(PROJ / "clip_features.npz"))
    df = df[df["stimulus_id"].astype(str).isin(fm)]
    root = (PROJ / "Dataset").resolve()
    folds = load_official_folds(root)
    sf2sid = dict(zip(df["sample_file"].astype(str), df["stimulus_id"].astype(str)))
    sid2sf = {v: k for k, v in sf2sid.items()}
    piaa = load_piaa_image_splits(root, sf2sid)

    rows = []
    for fi, fold in enumerate(folds):
        for dom in ["art", "fashion", "landscape"]:
            sub = df[df["domain"] == dom]
            shared = fit_shared_emotion_model(sub[sub["user_id"].isin(fold["general"])], fm)
            sd = piaa[fi].get(dom, {})
            for uid in fold["target"]:
                su = sd.get(uid)
                if su is None:
                    continue
                du = sub[sub["user_id"] == uid]
                agg = du.groupby(du["stimulus_id"].astype(str))[["overall"] + CORE7].mean()
                tr = [s for s in su["train"] if s in agg.index][:N]
                te = [s for s in su["test"] if s in agg.index]
                if len(tr) < N or len(te) < 20:
                    continue
                Xtr = np.stack([fm[s] for s in tr]); Xte = np.stack([fm[s] for s in te])
                ytr = agg.loc[tr, "overall"].to_numpy(float)
                yte = agg.loc[te, "overall"].to_numpy(float)
                Etr = agg.loc[tr, CORE7].to_numpy(float)
                Ete = agg.loc[te, CORE7].to_numpy(float)

                # Direct
                md = new_ridge(); md.fit(Xtr, ytr); dpred = md.predict(Xte)
                # Hybrid (ตาม eval_user)
                Ptr, Pte = shared.predict(Xtr), shared.predict(Xte)
                Dtr_oof = Ptr + cross_fit(Xtr, Etr - Ptr, seed=42)
                delta = new_ridge(); delta.fit(Xtr, Etr - Ptr)
                Ete_pred = Pte + delta.predict(Xte)
                m2 = new_ridge(); m2.fit(Dtr_oof, ytr)
                pdelta_te = m2.predict(Ete_pred)
                resid = ytr - m2.predict(Dtr_oof)
                g = new_ridge(); g.fit(Xtr, resid)
                hpred = pdelta_te + g.predict(Xte)

                for k, sid in enumerate(te):
                    derr = abs(dpred[k] - yte[k]); herr = abs(hpred[k] - yte[k])
                    # อารมณ์เด่นที่ทายได้ (core7) ของภาพนี้
                    j = int(np.argmax(Ete_pred[k]))
                    rows.append({
                        "fold": fi, "domain": dom, "user_id": uid, "stimulus_id": sid,
                        "y_true": yte[k], "direct_pred": dpred[k], "hybrid_pred": hpred[k],
                        "direct_abserr": derr, "hybrid_abserr": herr,
                        "improvement": derr - herr,
                        "top_emotion_pred": CORE7[j],
                        "emo_pred_err": float(np.abs(Ete_pred[k] - Ete[k]).mean()),
                    })
        print(f"fold {fi} done ({len(rows)} rows)", flush=True)

    pi = pd.DataFrame(rows)
    pi.to_csv(OUT / "emotion_help_perimage.csv", index=False)

    # aggregate ต่อ stimulus (เฉพาะภาพที่มี >=5 users ทดสอบ เพื่อความเสถียร)
    ag = (pi.groupby(["stimulus_id", "domain"])
            .agg(mean_improvement=("improvement", "mean"),
                 n_users=("improvement", "size"),
                 mean_true=("y_true", "mean"),
                 mean_emo_err=("emo_pred_err", "mean"),
                 top_emotion=("top_emotion_pred", lambda s: s.mode().iloc[0]))
            .reset_index())
    ag = ag[ag.n_users >= 5]
    ag["sample_file"] = ag["stimulus_id"].map(sid2sf)

    top = ag.nlargest(3, "mean_improvement")
    bot = ag.nsmallest(3, "mean_improvement")
    cases = pd.concat([top.assign(case="emotion_helps"),
                       bot.assign(case="emotion_hurts")])
    cases.to_csv(OUT / "emotion_help_case_studies.csv", index=False)

    print("\n=== TOP 3 images where emotion HELPS ===")
    print(top[["stimulus_id", "domain", "mean_improvement", "n_users",
               "top_emotion", "mean_emo_err", "sample_file"]].to_string(index=False))
    print("\n=== TOP 3 images where emotion HURTS ===")
    print(bot[["stimulus_id", "domain", "mean_improvement", "n_users",
               "top_emotion", "mean_emo_err", "sample_file"]].to_string(index=False))
    print(f"\nSaved emotion_help_perimage.csv ({len(pi)} rows), emotion_help_case_studies.csv")
    # sanity: mean improvement vs known delta
    print(f"\nsanity: mean per-image improvement = {pi.improvement.mean():+.4f} "
          f"(should be >0; emotion helps on average)")


if __name__ == "__main__":
    main()
