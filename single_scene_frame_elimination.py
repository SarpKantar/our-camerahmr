#!/usr/bin/env python3
import os
import csv
import numpy as np
from pathlib import Path

# ---- Paths ----
NPZ_ROOT = Path("/home/mkocabas/projects/our-camerahmr/camhmr_data/training-labels/bedlam-labels")
CSV_ROOT = Path("/home/mkocabas/projects/PoseVidGen/vace/dwpose/dwpose_outputs/bedlam_training_labels_dwposed_single_generated_one_npz/pck_valid_frames")
OUT_ROOT = Path("/home/mkocabas/projects/our-camerahmr/camhmr_data/training-labels/bedlam-labels-genframenum")

OUT_ROOT.mkdir(parents=True, exist_ok=True)

def read_valid_list(csv_path: Path):
    """Read a CSV with header 'valid_images' and return a set of strings."""
    valid = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            p = row[0].strip()
            if p:
                valid.append(p)
    return set(valid)

def filter_npz(npz_path: Path, csv_path: Path, out_path: Path):
    with np.load(npz_path, allow_pickle=True) as z:
        if "imgnames" not in z:
            print(f"[WARN] 'imgnames' missing in {npz_path.name}; copying unmodified.")
            np.savez(out_path, **{k: z[k] for k in z.files})
            return

        imgnames = z["imgnames"]
        imgnames_py = [str(x) for x in imgnames.tolist()]
        valid_set = read_valid_list(csv_path)

        keep = np.array([name in valid_set for name in imgnames_py], dtype=bool)
        kept = int(keep.sum())
        total = len(imgnames_py)

        if kept == 0:
            print(f"[WARN] No matches for {npz_path.name}: kept 0 / {total}. Saving empty-filtered arrays.")
        else:
            print(f"[OK] {npz_path.name}: kept {kept} / {total}")

        out_dict = {}
        for k in z.files:
            arr = z[k]
            if arr.shape[:1] == (total,):
                out_dict[k] = arr[keep]
            else:
                out_dict[k] = arr

        if "imgnames" in out_dict:
            out_dict["imgnames"] = out_dict["imgnames"].astype(imgnames.dtype, copy=False)

        np.savez(out_path, **out_dict)

def main():
    npz_paths = sorted(NPZ_ROOT.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files in {NPZ_ROOT}")

    for npz_path in npz_paths:
        scene_with_suffix = npz_path.stem  # e.g., 20221011_1_250_batch01hand_closeup_suburb_a_6fps
        scene = scene_with_suffix.replace("_6fps", "")  # drop suffix for CSV lookup

        csv_path = CSV_ROOT / f"{scene}.csv"
        out_path = OUT_ROOT / f"{scene_with_suffix}.npz"  # keep suffix in output filename

        if not csv_path.exists():
            print(f"[SKIP] Missing CSV for {scene}: {csv_path}")
            continue

        try:
            filter_npz(npz_path, csv_path, out_path)
        except Exception as e:
            print(f"[ERROR] {scene_with_suffix}: {e}")

if __name__ == "__main__":
    main()
