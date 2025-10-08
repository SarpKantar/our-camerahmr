#!/usr/bin/env python3
import os, random, argparse
from pathlib import Path
import numpy as np
import cv2

# ---- import your repo modules ----
# adjust these import paths to match your project layout
from core.datasets.dataset_train import DatasetTrain

def draw_kps(img, kps2d, radius=2, thickness=-1, color=(0,255,0)):
    if kps2d is None:
        return img
    pts = np.asarray(kps2d, dtype=np.float32)
    if pts.ndim == 2 and pts.shape[1] >= 2:
        for (x, y) in pts[:, :2].astype(np.int32):
            cv2.circle(img, (int(x), int(y)), radius, color, thickness)
    return img

def save_overlays(dataset, out_dir, num=20, mode="patch", seed=0, radius=2):
    """
    dataset: an instance of DatasetTrain(cfg, dataset_name, is_train=True/False)
    out_dir: folder to save 20 overlay pngs
    num: how many samples to save
    mode: 'patch' (crop) or 'full' (original image)
    """
    random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    N = len(dataset)
    idxs = random.sample(range(N), min(num, N))

    print(f"[INFO] Saving {len(idxs)} overlays to {out_dir} (mode={mode})")

    count = 0
    for i in idxs:
        item = dataset[i]

        if mode == "patch":
            # item['img_disp'] is a BGR crop from your pipeline
            img = item['img_disp'].copy()
            kps = item['keypoints_2d']  # assumed in crop pixel coords
            img = draw_kps(img, kps, radius=radius)
            tag = "patch"
        else:
            # draw on original full-res image
            img = cv2.imread(item['imgname'], cv2.IMREAD_COLOR)
            if img is None:
                print(f"[WARN] missing original image: {item['imgname']}")
                continue
            kps = item['orig_keypoints_2d']  # original pixel coords
            img = draw_kps(img, kps, radius=radius)
            tag = "full"

        # filename includes dataset name and index for traceability
        base = Path(item['imgname']).stem
        out_path = out_dir / f"{dataset.dataset}_{tag}_{i:06d}_{base}.png"
        cv2.imwrite(str(out_path), img)
        count += 1

    print(f"[DONE] Wrote {count} overlays to {out_dir}")

if __name__ == "__main__":
    # Minimal CLI to run quickly
    parser = argparse.ArgumentParser(description="Save 20 gtkps overlays from DatasetTrain")
    parser.add_argument("--mode", choices=["patch","full"], default="patch",
                        help="Overlay on cropped display image ('patch') or original image ('full').")
    parser.add_argument("--out", type=Path, default=Path("debug_overlays"),
                        help="Output folder")
    parser.add_argument("--n", type=int, default=20, help="Number of samples to save")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--radius", type=int, default=2, help="Keypoint dot radius")
    # You’ll likely wire your cfg & dataset construction below.
    args = parser.parse_args()

    # Example wiring (adjust to your project):
    # from core.configs.cfg import get_cfg
    # cfg = get_cfg()  # however you load your hydra/omegaconf
    # ds = DatasetTrain(cfg, dataset="bedlam", is_train=True)

    # For illustration only; replace with your actual cfg/dataset:
    raise SystemExit("Wire your cfg and dataset, then call save_overlays(ds, args.out, args.n, args.mode, args.seed, args.radius)")
