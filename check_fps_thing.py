#!/usr/bin/env python3
import argparse, os, random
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

    # strings
    if imgnames.dtype.kind == "S":
        imgnames_py = [x.decode("utf-8") for x in imgnames.tolist()]
    else:
        imgnames_py = [str(x) for x in imgnames.tolist()]

    # strictly require gtkps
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

def main():
    ap = argparse.ArgumentParser(description="NPZ → draw gtkps on images, no matching; uses <base>/<scene>/png/<rel>")
    ap.add_argument("--npz", required=True, type=Path, help="Path to NPZ (relative or absolute)")
    ap.add_argument("--npz-root", type=Path, default=None,
                    help="If provided and --npz is relative, resolved as <npz_root>/<npz>")
    ap.add_argument("--base30", default=DEFAULT_BASE_30, type=Path,
                    help="Root folder for images (expects <base>/<scene>/png/<rel>)")
    ap.add_argument("--scene", default=None,
                    help="Scene name (defaults to NPZ stem with '_6fps' removed)")
    ap.add_argument("--n", type=int, default=16, help="How many samples to render")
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

    # Warn if first-dim mismatch for arrays (informational)
    bad_shapes = []
    for k in z.files:
        arr = z[k]
        if arr.ndim >= 1 and arr.shape[0] != N:
            bad_shapes.append((k, arr.shape))
    if bad_shapes:
        print("[WARN] Arrays whose first dim != N (may be constants; FYI):")
        for k, shp in bad_shapes:
            print(f"   - {k}: shape={shp}")

    # Build full image paths as <base>/<scene>/png/<rel>
    full_paths = []
    missing = []
    for rel in imgnames:
        full = base30 / scene / "png" / rel
        full_paths.append(full)
        if not full.exists():
            missing.append(rel)

    if missing:
        print(f"[WARN] Missing {len(missing)} images under {base30}/{scene}/png/. Showing first 10:")
        for m in missing[:10]:
            print("   missing:", m)
    else:
        print("[OK] All image files found.")

    # Pick samples
    K = min(args.n, N)
    idxs = random.sample(range(N), K) if N > K else list(range(N))

    # Make tiles
    tiles = []
    for i in idxs:
        img_path = str(full_paths[i])
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        
        if 'closeup' in scene:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            
        if img is None:
            img = 255 * np.ones((256, 256, 3), dtype=np.uint8)
            cv2.putText(img, "MISSING", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        else:
            img = draw_kps(img, kps[i], radius=args.radius)
        # label tail like seq/seq_000123.png
        tail = os.path.join(*full_paths[i].parts[-2:])
        cv2.putText(img, tail, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(img)

    # Grid layout
    grid_w = int(np.ceil(np.sqrt(K)))
    grid_h = int(np.ceil(K / grid_w))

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
