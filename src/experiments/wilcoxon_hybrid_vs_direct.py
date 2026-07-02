"""
Wilcoxon signed-rank test: Hybrid vs Direct ต่อ support size
==============================================================
คำถาม: emotion mediation (Hybrid) ช่วยจริงไหม เทียบกับ Direct (CLIP→score ตรงๆ)
        และช่วยที่ support size ไหน / domain ไหน

ทำ paired test เพราะ Hybrid กับ Direct วัดบน user เดียวกัน + ภาพ test ชุดเดียวกัน
→ จับคู่ (user, fold, domain, n_train) แล้วเทียบ CCC ต่อ pair

รายงาน:
  - n pairs, median Δ(Hybrid−Direct), % ที่ Hybrid ชนะ
  - Wilcoxon p-value (two-sided) + effect size r = Z/sqrt(N)
  - แยกต่อ domain × n_train

วิธีใช้:
  python src/experiments/wilcoxon_hybrid_vs_direct.py \
    --per_user output/exp1_per_user.csv --label CLIP
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def analyze(per_user_csv: str, label: str, metric: str = "ccc"):
    df = pd.read_csv(per_user_csv)
    # pivot: index = (fold,domain,user_id,n_train), columns = setting, values = metric
    key = ["fold", "domain", "user_id", "n_train"]
    piv = df.pivot_table(index=key, columns="setting", values=metric)
    if not {"Hybrid", "Direct"}.issubset(piv.columns):
        raise SystemExit(f"missing settings in {per_user_csv}: {piv.columns.tolist()}")

    rows = []
    domains = sorted(df["domain"].unique())
    n_trains = sorted(df["n_train"].unique())

    for dom in domains + ["ALL"]:
        for n in n_trains + ["ALL"]:
            sub = piv
            if dom != "ALL":
                sub = sub[sub.index.get_level_values("domain") == dom]
            if n != "ALL":
                sub = sub[sub.index.get_level_values("n_train") == n]
            pair = sub[["Hybrid", "Direct"]].dropna()
            if len(pair) < 5:
                continue
            delta = pair["Hybrid"].to_numpy() - pair["Direct"].to_numpy()
            n_pairs = len(delta)
            win = float(np.mean(delta > 0))
            med = float(np.median(delta))
            # Wilcoxon (ถ้า delta เป็น 0 ทั้งหมดจะ error → กัน)
            if np.allclose(delta, 0):
                p, r = 1.0, 0.0
            else:
                stat, p = wilcoxon(delta, alternative="two-sided",
                                   zero_method="wilcox")
                # effect size r = Z / sqrt(N); approximate Z from p (two-sided normal)
                from scipy.stats import norm
                z = norm.isf(p / 2)
                r = float(z / np.sqrt(n_pairs))
            rows.append({
                "domain": dom, "n_train": n, "n_pairs": n_pairs,
                "median_delta": med, "hybrid_win%": round(win * 100, 1),
                "p_value": p, "effect_r": round(r, 3),
                "sig": "***" if p < .001 else "**" if p < .01
                       else "*" if p < .05 else "ns",
            })

    out = pd.DataFrame(rows)
    print(f"\n{'='*78}\n{label}: Hybrid vs Direct  ({metric.upper()}, paired Wilcoxon)\n{'='*78}")
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(out.to_string(index=False,
              formatters={"median_delta": lambda x: f"{x:+.4f}",
                          "p_value": lambda x: f"{x:.2e}"}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_user", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--metric", default="ccc", choices=["ccc", "scc"])
    args = ap.parse_args()
    label = args.label or Path(args.per_user).stem
    out = analyze(args.per_user, label, args.metric)
    out_path = Path(__file__).resolve().parents[2] / "output" / f"wilcoxon_{label}_{args.metric}.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
