"""
สร้าง trait vector ต่อ user — ทำซ้ำ encoding ของ XPASS-Simple เป๊ะ
====================================================================
เพื่อให้เทียบกับ MIR/ICI แฟร์ (input เดียวกัน) เข้ารหัสตาม src/data.py ของพี่:

1) score_fields (13 ฟิลด์): Q1-Q10 + art/fashion/photoVideo_interest
   → one-hot 7 คลาส (ค่า 0-6) = 13×7 = 91 มิติ
2) encoded_trait_columns (7 ฟิลด์): age(5 bins จาก min-max ทุก user),
   gender, edu, nationality, art/fashion/photoVideo_learn
   → one-hot ตามจำนวนค่า unique (sort ตาม str — ตรง build_global_encoders ของพี่)

output: traits.npz  (user_ids [N], traits [N, D])  คาดว่า D=116

วิธีใช้:  python src/data/build_traits.py --users_csv Dataset/maked/users.csv --out traits.npz
"""
import argparse

import numpy as np
import pandas as pd

SCORE_FIELDS = [f"Q{i}" for i in range(1, 11)] + [
    "art_interest", "fashion_interest", "photoVideo_interest"]
ENCODED_COLS = ["age", "gender", "edu", "nationality",
                "art_learn", "fashion_learn", "photoVideo_learn"]
NUM_AGE_BINS = 5


def build_trait_matrix(users: pd.DataFrame):
    """คืน (user_ids, X [N,D], feature_names) — ตาม encoding ของ XPASS-Simple"""
    users = users.sort_values("user_id").reset_index(drop=True)
    blocks, names = [], []

    # 1) one-hot 7 คลาสของ 13 score fields
    for col in SCORE_FIELDS:
        vals = users[col].astype(int).to_numpy()
        assert vals.min() >= 0 and vals.max() <= 6, f"{col} นอกช่วง 0-6"
        oh = np.eye(7, dtype=np.float32)[vals]
        blocks.append(oh)
        names += [f"{col}={k}" for k in range(7)]

    # 2) age → 5 bins (ขอบจาก min/max ทุก user เหมือน build_global_encoders)
    min_age, max_age = users["age"].min(), users["age"].max()
    edges = np.linspace(min_age, max_age, num=NUM_AGE_BINS + 1)
    age_bin = np.clip(np.digitize(users["age"], edges[1:-1]), 0, NUM_AGE_BINS - 1)
    blocks.append(np.eye(NUM_AGE_BINS, dtype=np.float32)[age_bin])
    names += [f"age_bin{k}" for k in range(NUM_AGE_BINS)]

    # 3) categorical columns → one-hot (sort คลาสตาม str ตรงกับของพี่)
    for col in ENCODED_COLS[1:]:
        cats = sorted(users[col].dropna().unique(), key=str)
        idx = {v: i for i, v in enumerate(cats)}
        vals = users[col].map(idx).to_numpy()
        blocks.append(np.eye(len(cats), dtype=np.float32)[vals])
        names += [f"{col}={c}" for c in cats]

    X = np.concatenate(blocks, axis=1)
    return users["user_id"].to_numpy(), X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users_csv", default="Dataset/maked/users.csv")
    ap.add_argument("--out", default="traits.npz")
    args = ap.parse_args()

    users = pd.read_csv(args.users_csv)
    uids, X, names = build_trait_matrix(users)
    np.savez_compressed(args.out, user_ids=uids, traits=X,
                        feature_names=np.array(names))
    print(f"users={len(uids)}  trait_dim={X.shape[1]}")
    # breakdown ต่อกลุ่ม
    from collections import Counter
    prefix = Counter(n.split("=")[0].split("_bin")[0] for n in names)
    print("dims per field:", dict(prefix))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
