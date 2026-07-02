"""
เลือก 1 layer + 1 token-type จาก vlm_features.npz → เขียนเป็น npz 2D
=====================================================================
vlm_features.npz (จาก extract_vlm_features.py) เก็บทุก layer:
  LT [N,n_layers,H] (text tokens) / LV [N,n_layers,H] (image tokens)

สคริปต์นี้ดึงชั้น+แบบที่เลือก แล้ว L2-normalize เขียนเป็น npz รูปแบบเดียวกับ
clip_features.npz (keys: stimulus_ids, features [N,H]) → ป้อน exp1_main.py ได้เลย
→ ใช้ sweep เลือก layer ดีสุดในเครื่องเรา ไม่ต้องรัน VLM ซ้ำ

วิธีใช้:
  python src/data/select_vlm_layer.py --vlm vlm_features.npz \
    --type LT --layer 15 --out vlm_LT15.npz
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--type", choices=["LT", "LV"], default="LT")
    ap.add_argument("--layer", type=int, required=True,
                    help="index ของ hidden_states (0=embeddings)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_norm", action="store_true",
                    help="ไม่ต้อง L2-normalize (default: normalize)")
    args = ap.parse_args()

    z = np.load(args.vlm, allow_pickle=True)
    layers = list(z["layers"])
    if args.layer not in layers:
        raise SystemExit(f"layer {args.layer} ไม่มีในไฟล์; มีแค่ {layers}")
    li = layers.index(args.layer)
    feats = z[args.type][:, li, :].astype(np.float32)   # [N, H]
    if not args.no_norm:
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        feats = feats / np.clip(norms, 1e-8, None)

    np.savez_compressed(args.out,
                        stimulus_ids=z["stimulus_ids"],
                        features=feats)
    print(f"Saved {args.out}  {args.type}_{args.layer}  features{feats.shape}")


if __name__ == "__main__":
    main()
