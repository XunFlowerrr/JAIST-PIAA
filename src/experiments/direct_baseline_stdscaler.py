"""
Direct condition (image feature → score) ใต้ StandardScaler+RidgeCV
====================================================================
ใช้ downstream เดียวกับเปเปอร์ Ryu&Yanaka (StandardScaler + RidgeCV) กับ feature
2D ใดๆ (clip_features.npz / qwen2vl_features.npz) บน fair split เดียวกับ exp1
→ เทียบ CLIP vs Qwen2-vision vs VLM-LT ได้ apples-to-apples ทั้ง preprocessing

วิธีใช้:
  python src/experiments/direct_baseline_stdscaler.py \
    --features clip_features.npz --data_dir Dataset/maked --label CLIP
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.xpass_loader import (load_interactions, load_official_folds,
                               load_piaa_image_splits)

ALPHAS = np.logspace(-2, 3, 11)


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    cov = np.mean((y - my) * (p - mp))
    d = y.var() + p.var() + (my - mp) ** 2
    return float(2 * cov / d) if d > 0 else 0.0


def scc(y, p):
    s = spearmanr(y, p).statistic
    return float(s) if np.isfinite(s) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--n_train", type=int, default=100)
    args = ap.parse_args()
    label = args.label or Path(args.features).stem

    z = np.load(args.features, allow_pickle=True)
    sids = [str(s) for s in z["stimulus_ids"]]
    fm = {s: z["features"][i].astype(np.float32) for i, s in enumerate(sids)}

    df = load_interactions(args.data_dir).dropna(subset=["overall"])
    df = df[df["stimulus_id"].astype(str).isin(fm)]
    root = Path(args.data_dir).resolve().parent
    folds = load_official_folds(root)
    sf2sid = dict(zip(df["sample_file"].astype(str), df["stimulus_id"].astype(str)))
    piaa = load_piaa_image_splits(root, sf2sid)

    rows = []
    for fi, fold in enumerate(folds):
        for dom in ["art", "fashion", "landscape"]:
            sub = df[df["domain"] == dom]
            sd = piaa[fi].get(dom, {})
            for uid in fold["target"]:
                su = sd.get(uid)
                if su is None:
                    continue
                dfi = sub[sub["user_id"] == uid]
                yb = dfi.groupby(dfi["stimulus_id"].astype(str))["overall"].mean()
                idx = set(yb.index)
                tr = [s for s in su["train"] if s in idx][:args.n_train]
                te = [s for s in su["test"] if s in idx]
                if len(tr) < args.n_train or len(te) < 20:
                    continue
                Xtr = np.stack([fm[s] for s in tr])
                Xte = np.stack([fm[s] for s in te])
                ytr = yb.loc[tr].to_numpy(float)
                yte = yb.loc[te].to_numpy(float)
                m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Xtr, ytr)
                pr = m.predict(Xte)
                rows.append((dom, ccc(yte, pr), scc(yte, pr)))

    r = pd.DataFrame(rows, columns=["domain", "ccc", "scc"])
    g = r.groupby("domain").mean(numeric_only=True)
    g.loc["avg"] = g.mean()
    print(f"\n=== {label}: Direct + StandardScaler (n_train={args.n_train}) ===")
    print(g.rename(columns={"ccc": "CCC", "scc": "SROCC"}).to_string(
        float_format=lambda x: f"{x:.4f}"))
    return g


if __name__ == "__main__":
    main()
