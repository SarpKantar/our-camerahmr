#!/usr/bin/env python3
import argparse, os, random, re
from pathlib import Path
import numpy as np
import cv2

DEFAULT_BASE_30 = "data/training-images/BEDLAM_30fps"

def load_npz(npz_path: Path):
    z = np.load(npz_path, allow_pickle=True)
    keys = set(z.files)
    if 'imgname' in keys:
        imgnames = z['imgname']
    elif 'imgnames' in keys:
        imgnames = z['imgnames']
    else:
        raise KeyError("NPZ must contain 'imgname' or 'imgnames'")

    # normalize strings
    if imgnames.dtype.kind == "S":
        imgnames_py = [x.decode("utf-8") for x in imgnames.tolist()]
    else:
        imgnames_py = [str(x) for x in imgnames.tolist()]

    if 'gtkps' not in keys:
        raise KeyError("NPZ must contain 'gtkps' (2D keypoints).")
    kps = z['gtkps']
    # normalize to (N,K,2)
    if kps.ndim == 3 and kps.shape[-1] >= 2:
        kps = kps[..., :2].astype(np.float32)
    elif kps.ndim == 2 and kps.shape[1] % 2 == 0:
        K = kps.shape[1] // 2
        kps = kps.reshape(kps.shape[0], K, 2).astype(np.float32)
    else:
        raise ValueError(f"Unsupported 'gtkps' shape: {kps.shape}")

    return z, imgnames_py, kps

def draw_kps(img, kps2d, radius=2, thickness=-1, color=(0,255,0)):
    for (x, y) in kps2d.astype(np.int32):
        cv2.circle(img, (int(x), int(y)), radius, color, thickness)
    return img

def parse_frame_selector(spec: str):
    """
    Parse strings like:
      "12,34,100-120,5-50:5"
    Returns a set of ints.
    """
    frames = set()
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for p in parts:
        m = re.fullmatch(r"(\d+)-(\d+)(?::(\d+))?", p)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            step = int(m.group(3)) if m.group(3) else 1
            if a <= b:
                frames.update(range(a, b+1, step))
            else:
                frames.update(range(a, b-1, -step))
        else:
            # single int
            frames.add(int(p))
    return frames

def extract_seq_and_frame(rel_path: str):
    """
    Expecting something like: {seq}/{seq}_{frame}.png
    Returns (seq_name, frame_int) if possible, else (None, None).
    """
    try:
        p = Path(rel_path)
        seq = p.parts[0]  # directory name
        stem = p.stem     # e.g., seq_000123
        # frame is the last underscore-separated token
        frame_token = stem.split("_")[-1]
        frame = int(frame_token)
        return seq, frame
    except Exception:
        return None, None

def main():
    ap = argparse.ArgumentParser(
        description="NPZ → draw gtkps on images (no matching); supports selecting seqs and frames. "
                    "Images expected at <base>/<scene>/png/<rel>."
    )
    ap.add_argument("--npz", required=True, type=Path, help="Path to NPZ (relative or absolute)")
    ap.add_argument("--npz-root", type=Path, default=None,
                    help="If provided and --npz is relative, resolved as <npz_root>/<npz>")
    ap.add_argument("--base30", default=DEFAULT_BASE_30, type=Path,
                    help="Root folder for images (expects <base>/<scene>/png/<rel>)")
    ap.add_argument("--scene", default=None,
                    help="Scene name (defaults to NPZ stem with '_6fps' removed)")
    ap.add_argument("--seqs", nargs="*", default=None,
                    help="One or more sequence names to include (e.g., seq_000001 seq_000007). If omitted, includes all.")
    ap.add_argument("--frames", type=str, default=None,
                    help="Frame selector string, e.g. '12,34,100-120,5-50:5'. If omitted, includes all frames.")
    ap.add_argument("--n", type=int, default=16, help="Max samples to render (after filtering)")
    ap.add_argument("--out", type=Path, default=Path("npz_quickcheck_out"), help="Output folder")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--radius", type=int, default=2, help="Keypoint dot radius")
    args = ap.parse_args()

    random.seed(args.seed)

    # Resolve NPZ path with optional root
    npz_path: Path = args.npz
    if not npz_path.is_absolute() and args.npz_root is not None:
        npz_path = args.npz_root / npz_path
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")

    scene = args.scene or npz_path.stem.replace("_6fps", "")
    base30 = args.base30
    out_dir: Path = args.out / scene
    out_dir.mkdir(parents=True, exist_ok=True)

    z, imgnames, kps = load_npz(npz_path)
    N = len(imgnames)
    print(f"[INFO] NPZ: {npz_path.name}  N={N}  scene={scene}")

    # Optional filters
    seq_filter = set(args.seqs) if args.seqs else None
    frame_filter = parse_frame_selector(args.frames) if args.frames else None

    # Build records with (index, rel, full_path, seq, frame)
    records = []
    for i, rel in enumerate(imgnames):
        seq, frame = extract_seq_and_frame(rel)
        # apply filters
        if seq_filter is not None and seq not in seq_filter:
            continue
        if frame_filter is not None and frame not in frame_filter:
            continue
        full = base30 / scene / "png" / rel
        records.append((i, rel, full, seq, frame))

    if not records:
        msg = "[ERROR] No samples left after filtering."
        if args.seqs:
            msg += f" Seqs={args.seqs}."
        if args.frames:
            msg += f" Frames='{args.frames}'."
        raise SystemExit(msg)

    print(f"[INFO] After filtering: {len(records)} samples")

    # Warn missing images
    missing = [rel for (_, rel, full, _, _) in records if not full.exists()]
    if missing:
        print(f"[WARN] Missing {len(missing)} images under {base30}/{scene}/png/. Showing first 10:")
        for m in missing[:10]:
            print("   missing:", m)
    else:
        print("[OK] All filtered image files found.")

    # Choose indices to render (cap by n)
    if len(records) > args.n:
        records = random.sample(records, args.n)

    # Create tiles
    tiles = []
    for (i, rel, full, seq, frame) in records:
        img = cv2.imread(str(full), cv2.IMREAD_COLOR)
        if img is None:
            img = 255 * np.ones((256, 256, 3), dtype=np.uint8)
            cv2.putText(img, "MISSING", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        else:
            # optional scene-specific rotation
            if 'closeup' in scene:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            img = draw_kps(img, kps[i], radius=args.radius)

        # label tail like seq/seq_000123.png
        tail = os.path.join(*full.parts[-2:])
        cv2.putText(img, tail, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(img)

    # Grid layout
    K = len(tiles)
    grid_w = int(np.ceil(np.sqrt(K)))
    grid_h = int(np.ceil(K / grid_w))

    # Normalize tile sizes
    h0, w0 = tiles[0].shape[:2]
    tiles = [cv2.resize(t, (w0, h0), interpolation=cv2.INTER_AREA) for t in tiles]

    rows = []
    for r in range(grid_h):
        row_imgs = tiles[r*grid_w:(r+1)*grid_w]
        if not row_imgs:
            break
        while len(row_imgs) < grid_w:
            row_imgs.append(255*np.ones_like(tiles[0]))
        rows.append(cv2.hconcat(row_imgs))
    grid = cv2.vconcat(rows)

    out_img = out_dir / f"{scene}_quickcheck_{K}.png"
    cv2.imwrite(str(out_img), grid)
    print(f"[DONE] Wrote {out_img}")

if __name__ == "__main__":
    main()
