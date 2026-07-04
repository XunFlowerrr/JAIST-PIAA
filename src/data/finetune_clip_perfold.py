"""
Fine-tune CLIP per-fold แบบกัน leakage (target = general users เท่านั้น)
==========================================================================
ต่างจาก finetune_clip.py (global) ตรงที่:
  - target ต่อรูป = เฉลี่ยเฉพาะ **general users ของ fold นั้น** (ไม่รวม target/test users)
    → ตัด self-leak ของ target user ออก
  - เทรนบน **GIAA train images** (union 3 genres) ตาม protocol GIAA ของพี่
  - extract feature ให้ครบทุก 6526 รูป (inference — ไม่ leak) เพื่อเอาไปรัน PIAA

รันต่อ fold: ได้ clip_ftpf_{target}_fold{k}.npz แล้วเอาไปให้ exp1_perfold.py

วิธีใช้:
  python src/data/finetune_clip_perfold.py --fold 1 --target overall \
    --out clip_ftpf_overall_fold1.npz --epochs 8 --batch_size 12
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import CLIPImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.finetune_clip import (EMO9, CLIPRegressor, ImgDS, build_path_map,
                                resolve)


def read_ids(path, sf2sid):
    out = []
    for l in open(path, encoding="utf-8"):
        if l.strip():
            sf = l.rstrip("\n").split("\t")[-1]
            if sf in sf2sid:
                out.append(sf2sid[sf])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--target", choices=["emotion", "overall"], required=True)
    ap.add_argument("--data_dir", default="Dataset/maked")
    ap.add_argument("--images_dir", default="Dataset/sample")
    ap.add_argument("--split_dir", default="Dataset/split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tgt_cols = EMO9 if args.target == "emotion" else ["Aesthetic"]
    print(f"device={device} fold={args.fold} target={args.target}", flush=True)

    df = pd.read_csv(f"{args.data_dir}/ratings.csv")
    sf2sid = dict(zip(df["sample_file"].astype(str), df["sample_id"].astype(str)))

    fdir = Path(args.split_dir) / f"v3_fold{args.fold}"
    # general users (เหมือนกันทุก genre ใน fold) จาก art
    gen = set()
    for fn in ("train_users_GIAA.txt", "val_users_GIAA.txt"):
        for l in open(fdir / "art" / fn, encoding="utf-8"):
            if l.strip():
                gen.add(int(l.strip()))
    # GIAA train images union 3 genres
    giaa = set()
    for g in ("art", "fashion", "scenery"):
        giaa.update(read_ids(fdir / g / "train_images_GIAA.txt", sf2sid))
    print(f"general users={len(gen)}  GIAA images={len(giaa)}", flush=True)

    # target ต่อรูป = เฉลี่ย general users เท่านั้น
    dgen = df[df["user_id"].isin(gen)].copy()
    dgen["sid"] = dgen["sample_id"].astype(str)
    per = dgen.groupby("sid")[tgt_cols].mean()
    per = per.loc[[s for s in per.index if s in giaa]]   # เฉพาะ GIAA images
    train_ids = per.index.tolist()

    # map path
    path_map = build_path_map(Path(args.images_dir))
    sf_of = dict(zip(df["sample_id"].astype(str), df["sample_file"].astype(str)))
    def pth(sid):
        return path_map.get(resolve(sf_of[sid]))
    keep = [s for s in train_ids if pth(s) is not None]
    Y = per.loc[keep, tgt_cols].to_numpy(np.float32)
    Ymean, Ystd = Y.mean(0), Y.std(0) + 1e-6
    Yn = (Y - Ymean) / Ystd
    paths = [pth(s) for s in keep]
    print(f"train images (with file): {len(keep)}  target_dim={len(tgt_cols)}", flush=True)

    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
    full = ImgDS(keep, paths, Yn, proc)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(keep))
    n_val = int(len(keep) * args.val_frac)
    va, tr = perm[:n_val].tolist(), perm[n_val:].tolist()
    tr_loader = DataLoader(Subset(full, tr), batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(Subset(full, va), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CLIPRegressor(len(tgt_cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    lossf = nn.MSELoss()

    best, best_state = 1e9, None
    for ep in range(args.epochs):
        model.train(); tl = 0.0
        for px, y, _ in tqdm(tr_loader, desc=f"f{args.fold} ep{ep}"):
            px, y = px.to(device), y.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                loss = lossf(model(px), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(px)
        model.eval(); vl = 0.0
        with torch.no_grad():
            for px, y, _ in va_loader:
                px, y = px.to(device), y.to(device)
                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    vl += lossf(model(px), y).item() * len(px)
        tl /= len(tr); vl /= max(1, n_val)
        print(f"fold{args.fold} ep{ep}: train={tl:.4f} val={vl:.4f}", flush=True)
        if vl < best:
            best = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    # extract features ทุก 6526 รูป (inference)
    allsid = df["sample_id"].astype(str).drop_duplicates().tolist()
    allsid = [s for s in allsid if pth(s) is not None]
    allpaths = [pth(s) for s in allsid]
    ds = ImgDS(allsid, allpaths, np.zeros((len(allsid), len(tgt_cols)), np.float32), proc)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    feats = np.zeros((len(allsid), model.vision.config.hidden_size), np.float32)
    model.eval()
    with torch.no_grad():
        for px, _, idxb in tqdm(loader, desc=f"f{args.fold} extract"):
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                f = model(px.to(device), return_feat=True)
            feats[idxb.numpy()] = f.float().cpu().numpy()
    np.savez_compressed(args.out, stimulus_ids=np.array(allsid), features=feats)
    print(f"Saved {args.out}  {feats.shape}  (best val MSE={best:.4f})", flush=True)


if __name__ == "__main__":
    main()
