#!/usr/bin/env python3
import argparse, os, random
from pathlib import Path
import numpy as np
import cv2
from core.constants import SMPL_MODEL_PATH

# ---- Optional high-quality renderer (if available) ----
RENDERER_OK = True
try:
    from core.utils.renderer_pyrd import Renderer
except Exception:
    RENDERER_OK = False

import smplx
import torch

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
    if imgnames.dtype.kind == "S":
        imgnames_py = [x.decode("utf-8") for x in imgnames.tolist()]
    else:
        imgnames_py = [str(x) for x in imgnames.tolist()]
    return z, imgnames_py

# ---------- helpers ----------
def to_torch(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    return x.to(device)

def ensure_u8_contig(img: np.ndarray) -> np.ndarray:
    """Make sure array is uint8 and C-contiguous for OpenCV drawing/saving."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if not img.flags['C_CONTIGUOUS']:
        img = np.ascontiguousarray(img)
    return img

# ---------- SMPL helpers ----------
def smpl_from_params(model, pose_cam, betas, trans_cam, device):
    """
    pose_cam: (72,) SMPL axis-angle (global 3 + body 69)
    betas: (>=10,)
    trans_cam: (3,) camera-space translation
    """
    global_orient = to_torch(pose_cam[:3][None], device)          # (1,3)
    body_pose     = to_torch(pose_cam[3:3+69][None], device)       # (1,69)
    betas10       = to_torch(betas[:10][None], device)             # (1,10)
    transl        = to_torch(trans_cam[None], device)              # (1,3)

    out = model(betas=betas10, global_orient=global_orient, body_pose=body_pose, transl=transl)
    verts  = out.vertices[0].detach().cpu().numpy()   # (V,3) in camera coords
    joints = out.joints[0].detach().cpu().numpy()
    return verts, joints

def smpl_pose_from_smplx(pose_x):
    """Convert SMPL-X 165D → SMPL 72D (drop hands/face/eyes, pad 2 extra body joints with 0)."""
    smpl = np.zeros((72,), dtype=np.float32)
    smpl[:3]      = pose_x[:3]          # global
    smpl[3:3+63]  = pose_x[3:66]        # body 21*3
    # last 6 remain zero
    return smpl

def project_pts(cam_int_3x3, pts_cam):
    """pts_cam: (V,3) in camera coords. Returns (V,2) px."""
    pts = pts_cam / np.clip(pts_cam[:, 2:3], 1e-6, None)
    K   = cam_int_3x3
    uv  = (K @ pts.T).T
    return uv[:, :2]

def overlay_wireframe(img, uv, faces, color=(0,255,255), step=10, thickness=1):
    """Draw every 'step'-th triangle as wireframe for speed."""
    uv_i = uv.astype(np.int32)
    for fi in range(0, faces.shape[0], step):
        f = faces[fi]
        pts = uv_i[f]
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), color, thickness, cv2.LINE_AA)
        cv2.line(img, tuple(pts[1]), tuple(pts[2]), color, thickness, cv2.LINE_AA)
        cv2.line(img, tuple(pts[2]), tuple(pts[0]), color, thickness, cv2.LINE_AA)
    return img

def _decode_gender(g):
    # Handle np.bytes_, bytes, numpy scalars, etc.
    if isinstance(g, (bytes, np.bytes_)):
        g = g.decode("utf-8")
    if isinstance(g, np.ndarray):
        g = g.item()
    return str(g)

def main():
    ap = argparse.ArgumentParser(description="NPZ mesh overlay (SMPL)")
    ap.add_argument("--npz", required=True, type=Path, help="Path to NPZ")
    ap.add_argument("--base30", default=DEFAULT_BASE_30, type=Path, help="Root for 30fps images")
    ap.add_argument("--scene", default=None, help="Scene name (defaults to NPZ stem without '_6fps')")
    ap.add_argument("--n", type=int, default=12, help="How many samples to render")
    ap.add_argument("--out", type=Path, default=Path("npz_meshcheck_out"), help="Output folder")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--rotate90", action="store_true", help="Rotate image 90° clockwise before drawing")
    ap.add_argument("--pose_is_smplx", action="store_true", help="If pose_cam is 165D SMPL-X, convert to SMPL")
    ap.add_argument("--use_renderer", action="store_true", help="Use pyrd Renderer if available")
    ap.add_argument("--wire_step", type=int, default=10, help="Draw every k-th triangle in wireframe fallback")
    ap.add_argument("--save_individual", action="store_true",
                    help="Save per-frame overlays mirroring seq/seq_frame layout instead of a grid")
    ap.add_argument("--suffix", default="_mesh", help="Suffix to append before .png when saving per-frame")
    args = ap.parse_args()

    random.seed(args.seed)

    # Load NPZ
    z, imgnames = load_npz(args.npz)
    N = len(imgnames)
    scene = args.scene or args.npz.stem.replace("_6fps","")
    out_scene_root = args.out / scene
    out_scene_root.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] NPZ={args.npz.name} N={N} scene={scene}")

    # Load SMPL (gender = first entry if present, else neutral)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "gender" in z.files and len(z["gender"]) > 0:
        g0 = _decode_gender(z["gender"][0])
        gender = g0 if g0 in ("neutral","male","female") else "neutral"
    else:
        gender = "neutral"

    smpl_model = smplx.create(
        str(SMPL_MODEL_PATH),
        model_type="smpl",
        gender=gender,
        ext="npz",
        num_betas=10
    ).to(device)
    faces = smpl_model.faces

    # Grab arrays
    pose_cam = z["pose_cam"]          # (N,72) if SMPL, or (N,165) if SMPL-X
    betas    = z["shape"]             # (N,>=10)
    trans    = z["trans_cam"]         # (N,3)
    K_all    = z["cam_int"]           # (N,3,3)

    # Sample indices
    K = min(args.n, N)
    idxs = random.sample(range(N), K) if N > K else list(range(N))

    # Renderer cache to avoid re-creating per frame
    renderer_cache = {}  # key: (w,h,int(K[0,0])) -> Renderer

    tiles = []
    for i in idxs:
        # paths like seq/seq_frame.png
        img_rel = Path(imgnames[i])
        img_path = Path(args.base30) / scene / "png" / img_rel
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((720, 1280, 3), 255, dtype=np.uint8)
            cv2.putText(img, "MISSING", (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)
        if args.rotate90:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

        # pose: SMPL or SMPL-X?
        p = pose_cam[i]
        if args.pose_is_smplx:
            if p.shape[0] < 165:
                raise ValueError("pose_is_smplx set, but pose_cam length < 165.")
            p_smpl = smpl_pose_from_smplx(p)
        else:
            if p.shape[0] < 72:
                raise ValueError("pose_cam must be 72D SMPL if --pose_is_smplx is not set.")
            p_smpl = p[:72]

        verts_cam, _ = smpl_from_params(smpl_model, p_smpl, betas[i], trans[i], device)
        Kmat = K_all[i]

        if args.use_renderer and RENDERER_OK:
            h, w = img.shape[:2]
            focal = float(Kmat[0,0])
            key = (w, h, int(round(focal)))
            if key not in renderer_cache:
                renderer_cache[key] = Renderer(focal_length=focal, img_w=w, img_h=h, faces=faces)
            renderer = renderer_cache[key]
            rgb = img[:, :, ::-1].copy()  # BGR->RGB
            front = renderer.render_front_view(verts_cam[None, ...], bg_img_rgb=rgb)
            out_img = front[:, :, ::-1].copy()  # back to BGR + contiguous
        else:
            uv = project_pts(Kmat, verts_cam)
            out_img = img.copy()
            overlay_wireframe(out_img, uv, faces, color=(0,255,255), step=args.wire_step, thickness=1)

        # ensure cv2-friendly buffer
        out_img = ensure_u8_contig(out_img)

        # label
        tail = os.path.join(*img_path.parts[-2:])
        cv2.putText(out_img, tail, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)

        if args.save_individual:
            # Mirror the image layout: out/<scene>/png/<seq>/<seq>_<frame>_mesh.png
            out_dir = out_scene_root / "png" / img_rel.parent.name
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = img_rel.stem + args.suffix  # <seq>_<frame>_mesh
            cv2.imwrite(str(out_dir / f"{stem}.png"), ensure_u8_contig(out_img))
        else:
            tiles.append(out_img)

    if not args.save_individual:
        # Make a grid
        if not tiles:
            print("[WARN] No tiles to grid (maybe images missing?)")
            return
        grid_w = int(np.ceil(np.sqrt(len(tiles))))
        grid_h = int(np.ceil(len(tiles) / grid_w))
        h0, w0 = tiles[0].shape[:2]
        tiles = [cv2.resize(t, (w0, h0), interpolation=cv2.INTER_AREA) for t in tiles]
        rows = []
        for r in range(grid_h):
            row_imgs = tiles[r*grid_w:(r+1)*grid_w]
            if not row_imgs: break
            while len(row_imgs) < grid_w:
                row_imgs.append(np.full_like(tiles[0], 255))
            rows.append(cv2.hconcat(row_imgs))
        grid = cv2.vconcat(rows)
        grid = ensure_u8_contig(grid)

        out_img = out_scene_root / f"{scene}_meshcheck_{len(tiles)}.png"
        cv2.imwrite(str(out_img), grid)
        print(f"[DONE] wrote {out_img}")
    else:
        print(f"[DONE] wrote per-frame overlays under: {out_scene_root}/png/")

if __name__ == "__main__":
    main()
