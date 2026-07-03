"""
Pre-download / cache โมเดล VLM ไว้ล่วงหน้า (แยกจากขั้นตอน extract)
================================================================
ดึงน้ำหนักโมเดลจาก HuggingFace Hub ลง cache ในเครื่องไว้ก่อน เพื่อให้ตอนรัน
extract_vlm_features.py / extract_qwen2vl_features.py ไม่ต้องรอโหลดกลางคัน
(เหมาะกับเครื่อง GPU ที่อยากแยกจังหวะ "โหลดโมเดล" กับ "รัน inference")

ใช้ snapshot_download → ดึงไฟล์ลง cache อย่างเดียว ไม่โหลดขึ้น GPU/RAM
จึง **ไม่ต้องมี torch/GPU** ก็รันสคริปต์นี้ได้ (มีแค่ huggingface_hub พอ)

cache อยู่ที่ไหน:
  - default: ~/.cache/huggingface/hub  (Windows: C:\\Users\\<you>\\.cache\\huggingface\\hub)
  - เปลี่ยนได้ด้วย env HF_HOME หรือ flag --cache_dir

ติดตั้ง (มากับ transformers อยู่แล้ว แต่ถ้าไม่มี):
  uv pip install huggingface_hub

วิธีใช้:
  # โหลดทั้งสองตัวที่ pipeline ใช้ (default)
  python src/data/download_models.py

  # เลือกเฉพาะบางตัว
  python src/data/download_models.py --models Qwen/Qwen3-VL-4B-Instruct

  # เผื่อ VRAM เยอะ อยากได้ 8B ด้วย
  python src/data/download_models.py \
    --models Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen2-VL-2B-Instruct
"""
import argparse
import sys
import time

# กัน UnicodeEncodeError ตอนพิมพ์ไทยลง console Windows (cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# โมเดล default = ตัวที่สอง extraction script ใช้เป็น default
DEFAULT_MODELS = [
    "Qwen/Qwen3-VL-4B-Instruct",   # extract_vlm_features.py (Ryu & Yanaka)
    "Qwen/Qwen2-VL-2B-Instruct",   # extract_qwen2vl_features.py
]


def main():
    ap = argparse.ArgumentParser(description="Pre-cache VLM models จาก HuggingFace Hub")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="รายชื่อ model repo id (เว้นวรรคคั่น)")
    ap.add_argument("--cache_dir", default=None,
                    help="โฟลเดอร์ cache (ไม่ใส่ = ใช้ default ~/.cache/huggingface)")
    ap.add_argument("--revision", default=None,
                    help="pin commit/branch/tag เฉพาะ (ไม่ใส่ = main ล่าสุด)")
    ap.add_argument("--token", default=None,
                    help="HF token (เผยแพร่ public ไม่ต้องใส่; หรือใช้ `huggingface-cli login`)")
    args = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("ไม่พบ huggingface_hub — ติดตั้งก่อน: uv pip install huggingface_hub")

    # ข้ามไฟล์ที่ inference ไม่ใช้ ประหยัดเวลา/พื้นที่
    #   *.pth/.h5/.msgpack/.ot = weight format อื่น (เราใช้ safetensors)
    ignore = ["*.pth", "*.h5", "*.msgpack", "*.ot"]

    print(f"จะโหลด {len(args.models)} โมเดล → cache: "
          f"{args.cache_dir or 'default (~/.cache/huggingface/hub)'}")
    print("=" * 64)

    ok, failed = [], []
    for i, model_id in enumerate(args.models, 1):
        print(f"\n[{i}/{len(args.models)}] {model_id}")
        t0 = time.time()
        try:
            path = snapshot_download(
                repo_id=model_id,
                revision=args.revision,
                cache_dir=args.cache_dir,
                token=args.token,
                ignore_patterns=ignore,
            )
            dt = time.time() - t0
            print(f"  ✓ เสร็จ ({dt/60:.1f} นาที) → {path}")
            ok.append(model_id)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ ล้มเหลว: {type(e).__name__}: {e}")
            failed.append((model_id, str(e)))

    print("\n" + "=" * 64)
    print(f"สำเร็จ {len(ok)}/{len(args.models)}")
    for m in ok:
        print(f"  ✓ {m}")
    if failed:
        print(f"ล้มเหลว {len(failed)}:")
        for m, err in failed:
            print(f"  ✗ {m} — {err}")
        sys.exit(1)

    print("\nพร้อมแล้ว — ตอนรัน extract จะดึงจาก cache ทันที ไม่ต้องโหลดใหม่")


if __name__ == "__main__":
    main()
