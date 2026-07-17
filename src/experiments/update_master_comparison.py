"""เพิ่ม/อัปเดตแถวของ backbone หนึ่งตัวใน master_comparison_full.csv
================================================================================
ทำไมต้องมีสคริปต์นี้: master_comparison_full.csv เดิม **ประกอบด้วยมือ** ไม่มีสคริปต์ไหนเขียน
(build_database.py แค่ *อ่าน* ไปทำ Excel) → พอจะเพิ่ม backbone ใหม่ (เช่น Qwen3-VL-4B ตาม
SPEC งานที่ 1.4) เลยไม่มีทางทำแบบ reproducible ได้ สคริปต์นี้ปิดช่องนั้น

รับ exp1_*_summary.csv (ที่ exp1_main.py / exp1_perfold.py พ่นออกมา) แล้วแปลงเป็น schema
ของ master: model,variant,domain,CCC,SROCC,n_folds  พร้อมคำนวณแถว domain="avg" ให้เอง

- idempotent: รันซ้ำได้ ถ้ามีแถว model เดิมอยู่แล้วจะ **แทนที่** (ไม่ append ซ้ำ)
- ไม่เขียนทับของเดิมเงียบๆ: backup ไป master_comparison_full.bak_<n>.csv ก่อนเสมอ
- ดึงเฉพาะ n_train ที่ระบุ (default 100 = ตัวเลขในตารางหลักของ paper)

วิธีใช้:
  python src/experiments/update_master_comparison.py \
      --summary output/exp1_vlm4b_summary.csv --model Ridge-Qwen3-VL-4B-LT15
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "output"
MASTER = OUT / "master_comparison_full.csv"
DOMAINS = ["art", "fashion", "landscape"]

# setting ใน exp1 summary → variant ใน master (เอาเฉพาะที่ตารางหลักใช้)
KEEP = {"Direct": "Direct", "Hybrid": "Hybrid"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True,
                    help="exp1_*_summary.csv จาก exp1_main.py / exp1_perfold.py")
    ap.add_argument("--model", required=True,
                    help='ชื่อแถวใน master เช่น "Ridge-Qwen3-VL-4B-LT15"')
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)
    sub = df[df["n_train"] == args.n_train]
    if sub.empty:
        raise SystemExit(f"!! ไม่มี n_train={args.n_train} ใน {args.summary} "
                         f"(มี: {sorted(df['n_train'].unique())})")

    rows = []
    for setting, variant in KEEP.items():
        s = sub[sub["setting"] == setting]
        if s.empty:
            print(f"(ข้าม {setting}: ไม่มีใน summary)")
            continue
        per_dom = {}
        for dom in DOMAINS:
            d = s[s["domain"] == dom]
            if d.empty:
                raise SystemExit(f"!! ขาด domain={dom} ของ setting={setting}")
            ccc, scc = float(d["CCC"].iloc[0]), float(d["SCC"].iloc[0])
            per_dom[dom] = (ccc, scc)
            rows.append(dict(model=args.model, variant=variant, domain=dom,
                             CCC=round(ccc, 4), SROCC=round(scc, 4),
                             n_folds=args.n_folds))
        # avg = ค่าเฉลี่ยข้าม 3 domain (เท่ากับวิธีที่ตารางหลักใช้)
        rows.append(dict(
            model=args.model, variant=variant, domain="avg",
            CCC=round(sum(v[0] for v in per_dom.values()) / len(DOMAINS), 4),
            SROCC=round(sum(v[1] for v in per_dom.values()) / len(DOMAINS), 4),
            n_folds=args.n_folds))

    new = pd.DataFrame(rows)
    print(f"\n=== แถวที่จะเขียน (model={args.model}, n_train={args.n_train}) ===")
    print(new.to_string(index=False))

    if args.dry_run:
        print("\n(dry run — ไม่เขียนไฟล์)")
        return

    if MASTER.exists():
        master = pd.read_csv(MASTER)
        n_old = (master["model"] == args.model).sum()
        if n_old:
            print(f"\n(มีแถว {args.model} อยู่แล้ว {n_old} แถว → แทนที่)")
            master = master[master["model"] != args.model]
        # backup ก่อนเขียนทับเสมอ
        i = 1
        while (bak := OUT / f"master_comparison_full.bak_{i}.csv").exists():
            i += 1
        shutil.copy2(MASTER, bak)
        print(f"backup เดิม → {bak.name}")
        master = pd.concat([master, new], ignore_index=True)
    else:
        master = new

    master.to_csv(MASTER, index=False)
    print(f"\nเขียนแล้ว → {MASTER}  (รวม {len(master)} แถว, "
          f"{master['model'].nunique()} models)")


if __name__ == "__main__":
    main()
