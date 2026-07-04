"""Driver: per-fold leakage-free CLIP fine-tune (overall + emotion) + PIAA eval.
รันผ่าน subprocess เพื่อความเชื่อถือได้ (เลี่ยงปัญหา PowerShell orchestration)."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\PINWA\PROJECT\JAIST-PIAA")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
STATUS = ROOT / "output" / "perfold_status.log"


def mark(m):
    line = f"{time.strftime('%m-%d %H:%M:%S')}  {m}"
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run(args, logfile):
    with open(logfile, "w", encoding="utf-8") as lf:
        r = subprocess.run([PY] + args, stdout=lf, stderr=subprocess.STDOUT,
                           cwd=str(ROOT))
    return r.returncode


def ft(fold, tgt):
    out = ROOT / f"clip_ftpf_{tgt}_fold{fold}.npz"
    if out.exists():
        mark(f"SKIP ft {tgt} fold{fold}")
        return
    mark(f"START ft {tgt} fold{fold}")
    rc = run([str(ROOT / "src/data/finetune_clip_perfold.py"),
              "--fold", str(fold), "--target", tgt, "--out", str(out),
              "--epochs", "8", "--batch_size", "12"],
             ROOT / "output" / f"ft_{tgt}_fold{fold}.txt")
    if rc != 0:
        mark(f"FAIL ft {tgt} fold{fold} rc={rc}")
        sys.exit(1)
    mark(f"DONE ft {tgt} fold{fold}")


def piaa(tgt, prefix):
    mark(f"START piaa {tgt}")
    rc = run([str(ROOT / "src/experiments/exp1_perfold.py"),
              "--data_dir", str(ROOT / "Dataset/maked"),
              "--features_pattern", f"clip_ftpf_{tgt}_fold{{fold}}.npz",
              "--n_train_list", "10,25,50,100", "--out_prefix", prefix],
             ROOT / "output" / f"piaa_{tgt}.txt")
    if rc != 0:
        mark(f"FAIL piaa {tgt} rc={rc}")
        sys.exit(1)
    mark(f"DONE piaa {tgt}")


if __name__ == "__main__":
    open(STATUS, "w").close()
    mark("=== perfold driver start ===")
    for f in range(1, 6):
        ft(f, "overall")
    piaa("overall", "exp1_ftpf_ovr")
    for f in range(1, 6):
        ft(f, "emotion")
    piaa("emotion", "exp1_ftpf_emo")
    mark("ALL DONE")
