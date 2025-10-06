#!/usr/bin/env python3
import re
import csv
import numpy as np
from pathlib import Path

# ---- Paths ----
NPZ_ROOT = Path("/home/mkocabas/projects/our-camerahmr/data/training-labels/bedlam-labels")
CSV_ROOT = Path("/home/mkocabas/projects/PoseVidGen/vace/dwpose/dwpose_outputs/bedlam_training_labels_dwposed_single_generated_one_npz/pck_valid_frames")
OUT_ROOT = Path("/home/mkocabas/projects/our-camerahmr/data/training-labels/bedlam-labels-pck02_50_matched")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ---- Mapping/config ----
INDEX_STARTS_AT_ONE = False  # You said it starts from 0 → keep False
REMOVE_SCENE_SUFFIX_6FPS = True  # drop "_6fps" segment from path strings if present

# Optional: remap a prefix in the 6fps paths to match the CSV’s 30fps paths
# Leave as empty strings to disable.
PREFIX_6FPS = ""  # e.g., "/data/bedlam_6fps"
PREFIX_30FPS = "" # e.g., "/data/bedlam_30fps"

# ---- Regex helpers ----
DIGIT_TAIL_RE = re.compile(r'(\d+)(?!.*\d)')  # last numeric run in the path

def extract_index_and_span(path_str: str):
    m = DIGIT_TAIL_RE.search(path_str)
    if not m:
        return None, None, None
    s, e = m.span(1)
    return int(m.group(1)), s, e

def replace_index(path_str: str, new_idx: int, width: int):
    m = DIGIT_TAIL_RE.search(path_str)
    if not m:
        return path_str
    s, e = m.span(1)
    return path_str[:s] + f"{new_idx:0{width}d}" + path_str[e:]

def to_30fps_path_from_6fps(path_6: str) -> str:
    """Map a 6fps filename to its 30fps counterpart by updating frame index and path bits."""
    # 1) Optional prefix swap
    if PREFIX_6FPS and PREFIX_30FPS and path_6.startswith(PREFIX_6FPS):
        path_6 = PREFIX_30FPS + path_6[len(PREFIX_6FPS):]

    # 2) Optional removal of '_6fps' from any segment
    if REMOVE_SCENE_SUFFIX_6FPS:
        path_6 = path_6.replace("_6fps", "")

    # 3) Update the frame index at the end
    idx6, s, e = extract_index_and_span(path_6)
    if idx6 is None:
        return path_6  # nothing to change

    width = e - s
    if INDEX_STARTS_AT_ONE:
        # n30 = 5*n6 - 4  (for 1-indexed)
        idx30 = 5 * idx6 - 4
    else:
        # i30 = 5 * i6  (for 0-indexed)
        idx30 = 5 * idx6

    return replace_index(path_6, idx30, width)

def read_csv_set(csv_path: Path) -> set:
    """Read first column of CSV into a set; tolerate/skip a simple header."""
    items = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first:
            cand = (first[0] or "").strip()
            if cand.lower() not in {"valid_images", "image", "path", "file"} and cand != "":
                items.append(cand)
        for row in reader:
            if row and row[0].strip():
                items.append(row[0].strip())
    return set(items)

def process_one(npz_path: Path, csv_path: Path, out_path: Path):
    valid_30 = read_csv_set(csv_path)

    with np.load(npz_path, allow_pickle=True) as z:
        if "imgname" not in z:
            print(f"[WARN] 'imgname' missing in {npz_path.name}; copying unmodified.")
            np.savez(out_path, **{k: z[k] for k in z.files})
            return

        imgnames = z["imgname"]
        imgnames_py = [str(x) for x in imgnames.tolist()]

        # Map each 6fps name → 30fps name
        mapped_30 = [to_30fps_path_from_6fps(p) for p in imgnames_py]

        # Keep rows whose mapped 30fps name is in CSV
        keep = np.array([m in valid_30 for m in mapped_30], dtype=bool)
        kept = int(keep.sum())
        total = len(imgnames_py)

        if kept == 0:
            print(f"[WARN] {npz_path.stem}: kept 0 / {total}")
        else:
            print(f"[OK] {npz_path.stem}: kept {kept} / {total} ({100.0*kept/max(1,total):.1f}%)")

        # Build output dict: slice along first dim when it matches N
        out_dict = {}
        for k in z.files:
            arr = z[k]
            if arr.shape[:1] == (total,):
                out_dict[k] = arr[keep]
            else:
                out_dict[k] = arr

        # Overwrite imgname with the **30fps-mapped** names (only kept rows)
        out_imgnames_30 = np.array([mapped_30[i] for i in range(total) if keep[i]], dtype=imgnames.dtype)
        out_dict["imgname"] = out_imgnames_30

        np.savez(out_path, **out_dict)

def main():
    npz_paths = sorted(NPZ_ROOT.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files in {NPZ_ROOT}")

    for npz_path in npz_paths:
        # Example: scene filename might contain "_6fps"; CSV uses scene without it
        scene_with_suffix = npz_path.stem
        scene_base = scene_with_suffix.replace("_6fps", "") if REMOVE_SCENE_SUFFIX_6FPS else scene_with_suffix

        csv_path = CSV_ROOT / f"{scene_base}.csv"
        out_path = OUT_ROOT / f"{scene_with_suffix}.npz"

        if not csv_path.exists():
            print(f"[SKIP] Missing CSV for {scene_base}: {csv_path}")
            continue

        try:
            process_one(npz_path, csv_path, out_path)
        except Exception as e:
            print(f"[ERROR] {scene_with_suffix}: {e}")

if __name__ == "__main__":
    main()
