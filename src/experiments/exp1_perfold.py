"""
PIAA evaluation ด้วย feature ที่ fine-tune แยกต่อ fold (กัน leakage)
=====================================================================
เหมือน exp1_main แต่โหลด feature คนละไฟล์ต่อ fold (clip_ftpf_*_fold{k}.npz)
เพราะ backbone ถูก fine-tune แยกต่อ fold (general users ของ fold นั้น)

วิธีใช้:
  python src/experiments/exp1_perfold.py --data_dir Dataset/maked \
    --features_pattern "clip_ftpf_overall_fold{fold}.npz" \
    --n_train_list 10,25,50,100 --out_prefix exp1_ftpf_ovr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (load_interactions, load_official_folds,
                               load_piaa_image_splits)
from experiments.exp1_main import (CORE7, SETTINGS, eval_user,
                                   fit_shared_emotion_model, load_features)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--features_pattern", required=True,
                    help='เช่น "clip_ftpf_overall_fold{fold}.npz" ({fold}=1..5)')
    ap.add_argument("--n_train_list", default="100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_prefix", default="exp1_ftpf")
    args = ap.parse_args()
    n_list = [int(x) for x in args.n_train_list.split(",")]

    df = load_interactions(args.data_dir).dropna(subset=CORE7 + ["overall"])
    root = Path(args.data_dir).resolve().parent
    folds = load_official_folds(root)
    sf2sid = dict(zip(df["sample_file"].astype(str), df["stimulus_id"].astype(str)))
    piaa = load_piaa_image_splits(root, sf2sid)
    proj_root = Path(__file__).resolve().parents[2]

    rows = []
    for fi, fold in enumerate(folds):
        fpath = proj_root / args.features_pattern.format(fold=fi + 1)
        fm = load_features(str(fpath))
        dff = df[df["stimulus_id"].astype(str).isin(fm)]
        for dom in ["art", "fashion", "landscape"]:
            sub = dff[dff["domain"] == dom]
            shared = fit_shared_emotion_model(
                sub[sub["user_id"].isin(fold["general"])], fm)
            sd = piaa[fi].get(dom, {})
            for uid in fold["target"]:
                su = sd.get(uid)
                if su is None:
                    continue
                df_u = sub[sub["user_id"] == uid]
                for n_tr in n_list:
                    r = eval_user(df_u, fm, shared, su["train"], su["test"], n_tr, args.seed)
                    if r is None:
                        continue
                    r.pop("_emo_r_delta", None)
                    for setting, v in r.items():
                        rows.append({"fold": fi, "domain": dom, "user_id": uid,
                                     "n_train": n_tr, "setting": setting,
                                     "ccc": v["ccc"], "scc": v["scc"]})
        print(f"fold {fi} done ({len(rows)} rows)", flush=True)

    pu = pd.DataFrame(rows)
    out_dir = proj_root / "output"
    out_dir.mkdir(exist_ok=True)
    pu.to_csv(out_dir / f"{args.out_prefix}_per_user.csv", index=False)
    summary = (pu.groupby(["setting", "n_train", "domain"])
                 .agg(CCC=("ccc", "mean"), SCC=("scc", "mean"), n=("ccc", "size"))
                 .reset_index())
    summary.to_csv(out_dir / f"{args.out_prefix}_summary.csv", index=False)

    for n_tr in n_list:
        s = summary[summary["n_train"] == n_tr]
        piv = s.pivot_table(index="setting", columns="domain", values="CCC").reindex(SETTINGS)
        piv["avg"] = piv.mean(axis=1)
        print(f"\n=== SUPPORT {n_tr} (CCC) ===")
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved output/{args.out_prefix}_summary.csv")


if __name__ == "__main__":
    main()
