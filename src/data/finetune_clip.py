"""
Fine-tune CLIP ViT-B/16 บน population target แล้วดึง feature ที่ fine-tune แล้ว
================================================================================
Hypothesis: ถ้า fine-tune CLIP ให้ทำนาย aesthetic-emotion (population) → feature
จะ emotion-aware → ปิด gap กับ Qwen3-VL (ที่ฝัง emotion signal มาในตัว)

--target emotion : ทำนาย 9 aesthetic emotions เฉลี่ยของรูป (population)
--target overall : ทำนาย overall aesthetic score เฉลี่ยของรูป (population, แบบ GIAA/NIMA)

หมายเหตุ leakage: เวอร์ชันนี้ใช้ population = เฉลี่ยทุก user (global) เป็น screen เร็ว
  contribution ของ target user ~1/129 (เล็กมาก). ถ้าผลดี (>0.02 CCC) ค่อยทำ per-fold
  (เฉลี่ยเฉพาะ general users ต่อ fold) ให้เข้มขึ้น

output: <out> .npz (stimulus_ids, features [N,512]) — เอาไปแทน clip_features.npz ใน exp1

วิธีใช้:
  python src/data/finetune_clip.py --target emotion \
    --images_dir Dataset/sample --ratings_csv Dataset/maked/ratings.csv \
    --out clip_ft_emotion.npz --epochs 8 --batch_size 16
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EMO9 = ["Like", "Beautiful", "Distasteful", "Impressed", "Intellectually",
        "Motivated", "Nostalgic", "Sad", "Amused"]


def build_path_map(images_dir: Path) -> dict:
    m = {}
    for p in images_dir.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in IMG_EXTS:
            m[p.name] = p
    return m


def resolve(sf: str) -> str:
    return sf[:-4] + ".jpg" if sf.lower().endswith(".mp4") else sf


class ImgDS(Dataset):
    def __init__(self, ids, paths, targets, proc):
        self.ids, self.paths, self.y, self.proc = ids, paths, targets, proc

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        px = self.proc(images=img, return_tensors="pt")["pixel_values"][0]
        return px, torch.tensor(self.y[i], dtype=torch.float32), i


class CLIPRegressor(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.vision = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
        h = self.vision.config.hidden_size  # 768 (proj later); pooler_output = 768
        self.head = nn.Linear(h, out_dim)

    def forward(self, px, return_feat=False):
        out = self.vision(pixel_values=px)
        feat = out.pooler_output  # [B, 768]
        if return_feat:
            return feat
        return self.head(feat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["emotion", "overall"], required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print(f"device={device} target={args.target}")

    # population targets ต่อรูป (เฉลี่ยทุก user)
    df = pd.read_csv(args.ratings_csv)
    tgt_cols = EMO9 if args.target == "emotion" else ["Aesthetic"]
    per = df.groupby("sample_id")[tgt_cols + ["sample_file"]].agg(
        {**{c: "mean" for c in tgt_cols}, "sample_file": "first"}).reset_index()
    per["sample_id"] = per["sample_id"].astype(str)

    path_map = build_path_map(Path(args.images_dir))
    per["path"] = per["sample_file"].map(resolve).map(path_map.get)
    per = per[per["path"].notna()].reset_index(drop=True)
    print(f"images: {len(per)}  target_dim={len(tgt_cols)}")

    Y = per[tgt_cols].to_numpy(np.float32)
    # standardize targets (คืน scale ทีหลังไม่จำเป็น เพราะเราเอา feature ไม่เอา prediction)
    Ymean, Ystd = Y.mean(0), Y.std(0) + 1e-6
    Yn = (Y - Ymean) / Ystd

    ids = per["sample_id"].tolist()
    paths = per["path"].tolist()

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(ids))
    n_val = int(len(ids) * args.val_frac)
    val_idx, tr_idx = set(perm[:n_val]), perm[n_val:]

    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
    full = ImgDS(ids, paths, Yn, proc)
    tr_loader = DataLoader(torch.utils.data.Subset(full, tr_idx.tolist()),
                           batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(torch.utils.data.Subset(full, list(val_idx)),
                           batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CLIPRegressor(len(tgt_cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    lossf = nn.MSELoss()

    best_val, best_state = 1e9, None
    for ep in range(args.epochs):
        model.train()
        tl = 0.0
        for px, y, _ in tqdm(tr_loader, desc=f"ep{ep} train"):
            px, y = px.to(device), y.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                pred = model(px)
                loss = lossf(pred, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(px)
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for px, y, _ in va_loader:
                px, y = px.to(device), y.to(device)
                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    vl += lossf(model(px), y).item() * len(px)
        tl /= len(tr_idx); vl /= max(1, n_val)
        print(f"ep{ep}: train={tl:.4f} val={vl:.4f}", flush=True)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"best val MSE={best_val:.4f} — extracting features for all {len(ids)} images")

    # ดึง feature (768-dim pooled) ของทุกรูป
    model.eval()
    feats = np.zeros((len(ids), model.vision.config.hidden_size), np.float32)
    ext_loader = DataLoader(full, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for px, _, idxb in tqdm(ext_loader, desc="extract"):
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                f = model(px.to(device), return_feat=True)
            feats[idxb.numpy()] = f.float().cpu().numpy()

    np.savez_compressed(args.out, stimulus_ids=np.array(ids), features=feats)
    print(f"Saved {args.out}  features{feats.shape}")


if __name__ == "__main__":
    main()
