#!/usr/bin/env python3
import argparse, os, sys, random
from pathlib import Path
import numpy as np
import cv2

# Expected image root for 30 fps
DEFAULT_BASE_30 = "data/training-images/BEDLAM_30fps"

def load_npz(npz_path: Path):
    z = np.load(npz_path, allow_pickle=True)
    keys = set(z.files)
    # Accept either 'imgname' or 'imgnames'
    if 'imgname' in keys:
        imgnames = z['imgname']
    elif 'imgnames' in keys:
        imgnames = z['imgnames']
    else:
        raise KeyError("NPZ must contain 'imgname' or 'imgnames'")

    # Normalize to python strings
    if imgnames.dtype.kind == "S":  # bytes
        imgnames_py = [x.decode("utf-8") for x in imgnames.tolist()]
    else:
        imgnames_py = [str(x) for x in imgnames.tolist()]
    return z, imgnames_py

def draw_kps(img, kps2d, radius=2, thickness=-1):
    import ipdb; ipdb.set_trace()
    # kps2d shape (K,2) in pixel coords
    for (x, y) in kps2d.astype(np.int32):
        cv2.circle(img, (int(x), int(y)), radius, (0, 255, 0), thickness)
    return img

def main():
    ap = argparse.ArgumentParser(description="Quick sanity check & visualization for BEDLAM NPZ")
    ap.add_argument("--npz", required=True, type=Path, help="Path to your new NPZ")
    ap.add_argument("--base30", default=DEFAULT_BASE_30, type=Path,
                    help="Root folder for 30fps images (scene/png/seq/seq_frame.png)")
    ap.add_argument("--scene", default=None,
                    help="Scene name (defaults to NPZ stem with '_6fps' removed)")
    ap.add_argument("--n", type=int, default=16, help="How many samples to render")
    ap.add_argument("--out", type=Path, default=Path("npz_quickcheck_out"), help="Output folder")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    args = ap.parse_args()

    random.seed(args.seed)

    npz_path: Path = args.npz
    scene = args.scene or npz_path.stem.replace("_6fps", "")
    base30 = args.base30
    out_dir: Path = args.out / scene
    out_dir.mkdir(parents=True, exist_ok=True)

    z, imgnames = load_npz(npz_path)
    N = len(imgnames)
    print(f"[INFO] NPZ: {npz_path.name}  N={N}  scene={scene}")

    # Basic consistency checks: all (N, …) arrays should share N
    bad_shapes = []
    for k in z.files:
        arr = z[k]
        if arr.shape[:1] == (N,) or arr.ndim == 0:
            continue
        # allow constants and non-aligned arrays quietly; flag obviously mismatched first dim
        if arr.ndim >= 1 and arr.shape[0] not in (N,):
            bad_shapes.append((k, arr.shape))
    if bad_shapes:
        print("[WARN] Arrays whose first dim != N (might be fine if truly per-file constants):")
        for k, shp in bad_shapes:
            print(f"   - {k}: shape={shp}")

    # Check files exist & collect missing
    missing = []
    full_paths = []
    for rel in imgnames:
        # imgnames expected like: "{seq}/{seq}_{frame}.png"
        full = base30 / scene / "png" / rel
        full_paths.append(full)
        if not full.exists():
            missing.append(rel)

    if missing:
        print(f"[WARN] Missing {len(missing)} images under {base30}/{scene}/png/")
        # Show a few examples to help debug
        for m in missing[:10]:
            print("   missing:", m)
    else:
        print("[OK] All image files found.")

    # Pick K samples to visualize
    K = min(args.n, N)
    idxs = random.sample(range(N), K) if N > K else list(range(N))

    # Try to use 'gtkps' if available; otherwise just show images
    has_kps = 'gtkps' in z.files
    if has_kps:
        kps = z['gtkps']  # shape (N, K, 2)

    grid_w = int(np.ceil(np.sqrt(K)))
    grid_h = int(np.ceil(K / grid_w))
    tiles = []

    # Create labeled tiles
    for i in idxs:
        img_path = str(full_paths[i])
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            # red placeholder for missing
            img = 255 * np.ones((256, 256, 3), dtype=np.uint8)
            cv2.putText(img, "MISSING", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        else:
            if has_kps and i < kps.shape[0]:
                import ipdb; ipdb.set_trace()
                img = draw_kps(img, kps[i][:2])
        # label with the relative path tail
        tail = os.path.join(*full_paths[i].parts[-2:])  # seq/seq_frame.png
        cv2.putText(img, tail, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(img)

    # Make a grid canvas (simple row-wise concatenation)
    # Normalize tile sizes
    h0, w0 = tiles[0].shape[:2]
    tiles = [cv2.resize(t, (w0, h0), interpolation=cv2.INTER_AREA) for t in tiles]
    rows = []
    for r in range(grid_h):
        row_imgs = tiles[r*grid_w:(r+1)*grid_w]
        if not row_imgs:
            break
        # pad row to grid_w
        while len(row_imgs) < grid_w:
            row_imgs.append(255*np.ones_like(tiles[0]))
        rows.append(cv2.hconcat(row_imgs))
    grid = cv2.vconcat(rows)

    out_img = out_dir / f"{scene}_quickcheck_{K}.png"
    cv2.imwrite(str(out_img), grid)
    print(f"[DONE] Wrote {out_img}")

if __name__ == "__main__":
    main()
