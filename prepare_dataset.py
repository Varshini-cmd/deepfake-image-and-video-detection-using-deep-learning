"""
Dataset Preparation Utility
Organises raw FaceForensics++ / Celeb-DF / DFDC data into:
    dataset/
      train/real/   train/fake/
      val/real/     val/fake/
      test/real/    test/fake/
"""

import os, shutil, argparse, random, glob
from pathlib import Path
from tqdm import tqdm


SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}


def copy_files(files, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in tqdm(files, desc=f"→ {dst_dir}", leave=False):
        shutil.copy2(f, dst_dir)


def prepare_ff(raw_dir: str, out_dir: str, seed: int = 42):
    """FaceForensics++ layout: raw_dir/original_sequences/, manipulated_sequences/"""
    random.seed(seed)

    real_vids = sorted(glob.glob(os.path.join(raw_dir, "original_sequences",
                                               "youtube", "c23", "videos", "*.mp4")))
    fake_vids = sorted(glob.glob(os.path.join(raw_dir, "manipulated_sequences",
                                               "*", "c23", "videos", "*.mp4")))

    def split_and_copy(vids, label):
        random.shuffle(vids)
        n  = len(vids)
        tr = int(n * SPLIT["train"])
        vl = int(n * (SPLIT["train"] + SPLIT["val"]))
        for name, subset in [("train", vids[:tr]),
                              ("val",   vids[tr:vl]),
                              ("test",  vids[vl:])]:
            copy_files(subset, os.path.join(out_dir, name, label))

    split_and_copy(real_vids, "real")
    split_and_copy(fake_vids, "fake")
    print(f"\nFaceForensics++ dataset prepared at {out_dir}")


def prepare_celebdf(raw_dir: str, out_dir: str, seed: int = 42):
    """Celeb-DF layout: raw_dir/Celeb-real/, Celeb-synthesis/"""
    random.seed(seed)

    real = sorted(glob.glob(os.path.join(raw_dir, "Celeb-real", "*.mp4")))
    fake = sorted(glob.glob(os.path.join(raw_dir, "Celeb-synthesis", "*.mp4")))

    def split_and_copy(vids, label):
        random.shuffle(vids)
        n  = len(vids)
        tr = int(n * SPLIT["train"])
        vl = int(n * (SPLIT["train"] + SPLIT["val"]))
        for name, subset in [("train", vids[:tr]),
                              ("val",   vids[tr:vl]),
                              ("test",  vids[vl:])]:
            copy_files(subset, os.path.join(out_dir, name, label))

    split_and_copy(real, "real")
    split_and_copy(fake, "fake")
    print(f"\nCeleb-DF dataset prepared at {out_dir}")


def prepare_custom(real_dir: str, fake_dir: str, out_dir: str, seed: int = 42):
    """Generic: point to any real/ and fake/ image/video folders."""
    random.seed(seed)
    exts = {".jpg", ".jpeg", ".png", ".mp4", ".avi"}

    real = [str(p) for p in Path(real_dir).rglob("*") if p.suffix.lower() in exts]
    fake = [str(p) for p in Path(fake_dir).rglob("*") if p.suffix.lower() in exts]

    def split_and_copy(files, label):
        random.shuffle(files)
        n  = len(files)
        tr = int(n * SPLIT["train"])
        vl = int(n * (SPLIT["train"] + SPLIT["val"]))
        for name, subset in [("train", files[:tr]),
                              ("val",   files[tr:vl]),
                              ("test",  files[vl:])]:
            copy_files(subset, os.path.join(out_dir, name, label))

    split_and_copy(real, "real")
    split_and_copy(fake, "fake")
    print(f"\nCustom dataset prepared at {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ff", "celebdf", "custom"], required=True)
    ap.add_argument("--raw_dir",  default=None, help="For ff / celebdf")
    ap.add_argument("--real_dir", default=None, help="For custom")
    ap.add_argument("--fake_dir", default=None, help="For custom")
    ap.add_argument("--out_dir",  required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.dataset == "ff":
        prepare_ff(args.raw_dir, args.out_dir, args.seed)
    elif args.dataset == "celebdf":
        prepare_celebdf(args.raw_dir, args.out_dir, args.seed)
    else:
        prepare_custom(args.real_dir, args.fake_dir, args.out_dir, args.seed)
