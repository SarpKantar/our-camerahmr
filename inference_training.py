import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import imageio  # imageio v2 API

import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

from core.camerahmr_model import CameraHMR
from core.configs import DATASET_FOLDERS, DATASET_FILES
from core.constants import SMPL_MODEL_PATH, NUM_BETAS, IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD
from core.utils.renderer_pyrd import Renderer
from core.utils import recursive_to
from core.cam_model.fl_net import FLNet
from core.constants import CAM_MODEL_CKPT
from torchvision.transforms import Normalize
import smplx


def save_one_video(file_path, videos, fps=30, quality=8, macro_block_size=None):
    try:
        writer = imageio.get_writer(
            file_path, fps=fps, codec='libx264',
            quality=quality, macro_block_size=macro_block_size
        )
        for frame in videos:
            writer.append_data(frame)
        writer.close()
        return True
    except Exception as e:
        print(f"Video save error: {e}")
        return False


class TrainingDatasetToVideos:
    def __init__(self, checkpoint_path: str, output_dir: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model = self._load_model()
        self.cam_model = self._load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

        print(f"Models loaded successfully on device: {self.device}")

    # ---------- model helpers ----------
    def _load_model(self):
        print(f"Loading model from: {self.checkpoint_path}")
        model = CameraHMR.load_from_checkpoint(self.checkpoint_path, strict=False)
        model = model.to(self.device)
        model.eval()
        return model

    def _load_cam_model(self):
        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model

    # ---------- image/cam helpers ----------
    def _resize_square_letterbox(self, img: np.ndarray, target_size: int) -> np.ndarray:
        """Return letterboxed square image of size (target_size, target_size, 3)."""
        h, w = img.shape[:2]
        ar = w / h
        if ar > 1:
            new_w = target_size
            new_h = int(target_size / ar)
        else:
            new_w = int(target_size * ar)
            new_h = target_size
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
        sx = (target_size - new_w) // 2
        sy = (target_size - new_h) // 2
        canvas[sy:sy+new_h, sx:sx+new_w] = resized
        return canvas

    def _get_cam_intrinsics(self, img_bgr: np.ndarray) -> np.ndarray:
        """Estimate intrinsics via FLNet (per-frame)."""
        img_h, img_w, _ = img_bgr.shape
        sq = self._resize_square_letterbox(img_bgr, IMAGE_SIZE)
        sq = np.transpose(sq.astype('float32'), (2, 0, 1)) / 255.0
        sq = self.normalize_img(torch.from_numpy(sq).float())
        with torch.no_grad():
            estimated_fov, _ = self.cam_model(sq.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]], dtype=np.float32)
        return cam_int

    @staticmethod
    def _convert_to_full_img_cam(pare_cam: torch.Tensor,
                                 bbox_height: torch.Tensor,
                                 bbox_center: torch.Tensor,
                                 img_w: int,
                                 img_h: int,
                                 focal_length: torch.Tensor) -> torch.Tensor:
        s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
        tz = 2. * focal_length / (bbox_height * s)
        cx = 2. * (bbox_center[:, 0] - (img_w / 2.)) / (s * bbox_height)
        cy = 2. * (bbox_center[:, 1] - (img_h / 2.)) / (s * bbox_height)
        cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        return cam_t

    # ---------- core render ----------
    def _render_overlay_frame(self, img_bgr: np.ndarray, center: np.ndarray, scale: float, cam_int: np.ndarray) -> np.ndarray:
        """Build and render a single overlay frame (BGR) — no saving."""
        from core.datasets.dataset import Dataset
        dataset = Dataset(img_bgr, center.reshape(1, -1), np.array([scale]), cam_int, False, "")
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        for batch in loader:
            batch = recursive_to(batch, self.device)
            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)

            smpl_output = self.smpl_model(**{k: v.float() for k, v in out_smpl_params.items()})
            vertices = smpl_output.vertices
            img_h, img_w = batch['img_size'][0]
            cam_trans = self._convert_to_full_img_cam(
                pare_cam=out_cam,
                bbox_height=batch['box_size'],
                bbox_center=batch['box_center'],
                img_w=img_w,
                img_h=img_h,
                focal_length=batch['cam_int'][:, 0, 0]
            )

            pred_vertices_array = (vertices + cam_trans.unsqueeze(1)).detach().cpu().numpy()
            renderer = Renderer(
                focal_length=float(focal_length_[0].item()),
                img_w=img_w,
                img_h=img_h,
                faces=self.smpl_model.faces,
                same_mesh_color=True
            )
            frame = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_bgr.copy())
            renderer.delete()
            return frame

        return img_bgr  # fallback

    # ---------- sequence video export (imageio) ----------
    def process_dataset_to_videos(self, dataset_name: str, max_sequences: Optional[int] = None,
                                  fps: int = 30, quality: int = 8, macro_block_size: Optional[int] = 16):
        """
        Group frames by sequence and save each sequence as MP4 via imageio+libx264.
        Assumes imgname entries look like .../<seq_dir>/<seq_dir>_<frame>.png
        """
        print(f"\n[Video] Processing dataset: {dataset_name}")

        img_dir = DATASET_FOLDERS.get(dataset_name)
        if img_dir is None:
            print(f"Dataset {dataset_name} not found in DATASET_FOLDERS")
            return

        dataset_files = DATASET_FILES[1]  # training split dict
        npz_file = dataset_files.get(dataset_name)
        if npz_file is None or not os.path.exists(npz_file):
            print(f"Dataset file for {dataset_name} missing: {npz_file}")
            return

        data = np.load(npz_file, allow_pickle=True)
        img_names = data['imgname']
        centers   = data['center']
        scales    = data['scale']

        def _parse_seq_and_frame(rel: str) -> Tuple[str, int]:
            parts = rel.split('/')
            seq_dir = parts[-2] if len(parts) >= 2 else "000000"
            base = os.path.splitext(parts[-1])[0]
            try:
                frame_idx = int(base.split('_')[-1])
            except Exception:
                frame_idx = 0
            return seq_dir, frame_idx

        # group (frame_idx, global_idx) by sequence dir
        seq_to_idxs: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, rel in enumerate(img_names):
            sd, fi = _parse_seq_and_frame(rel)
            seq_to_idxs[sd].append((fi, i))
        for sd in seq_to_idxs:
            seq_to_idxs[sd].sort(key=lambda t: t[0])

        out_dir = os.path.join(self.output_dir, dataset_name)
        os.makedirs(out_dir, exist_ok=True)

        seq_keys = sorted(seq_to_idxs.keys())
        if max_sequences is not None:
            seq_keys = seq_keys[:max_sequences]

        total_seqs = len(seq_keys)
        written = 0

        for sidx, sd in enumerate(seq_keys):
            indices = [i for _, i in seq_to_idxs[sd]]
            out_path = os.path.join(out_dir, f"seq_{sd}.mp4")
            print(f"[{sidx+1}/{total_seqs}] Building {out_path} ({len(indices)} frames @ {fps} fps)")

            frames_rgb = []  # collect frames for this sequence (note: memory use ~ H*W*3*len)
            for i in tqdm(indices, leave=False):
                rel = img_names[i]
                img_path = os.path.join(img_dir, rel)
                if not os.path.exists(img_path):
                    continue
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    continue

                cam_int = self._get_cam_intrinsics(img_bgr)
                frame_bgr = self._render_overlay_frame(
                    img_bgr=img_bgr,
                    center=centers[i],
                    scale=scales[i],
                    cam_int=cam_int
                )

                # imageio expects RGB uint8
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames_rgb.append(frame_rgb)

            if len(frames_rgb) == 0:
                print(f"  [skip] No valid frames for sequence {sd}")
                continue

            ok = save_one_video(out_path, frames_rgb, fps=fps, quality=quality, macro_block_size=macro_block_size)
            if ok:
                written += 1
            else:
                print(f"  [warn] Failed to save {out_path}")

            # free memory explicitly
            del frames_rgb

        print(f"[Video] Wrote {written}/{total_seqs} sequences for {dataset_name} to {out_dir}")

    def process_all_training_datasets_to_videos(self, max_sequences_per_dataset: Optional[int] = None,
                                                fps: int = 30, quality: int = 8, macro_block_size: Optional[int] = 16):
        training_datasets = [
            'closeup-suburba-bbox44',
            'closeup-suburbb-bbox44',
            'closeup-suburbc-bbox44',
            'closeup-suburbd-bbox44',
            'closeup-gym-bbox44',
            'zoom-suburbb-frameocc-bbox44',
            'closeup-suburbb-bmi-bbox44',
            'closeup-suburbc-bmi-bbox44'
        ]
        for dataset_name in training_datasets:
            if dataset_name in DATASET_FOLDERS:
                self.process_dataset_to_videos(
                    dataset_name,
                    max_sequences=max_sequences_per_dataset,
                    fps=fps, quality=quality, macro_block_size=macro_block_size
                )
            else:
                print(f"Skipping {dataset_name} - not available")

        print("\nCompleted per-sequence video export for all training datasets!")
        print(f"Results saved in: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Export per-sequence MP4 overlays (imageio/libx264)')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--dataset', type=str, default=None, help='Specific dataset to process (if None, processes all)')
    parser.add_argument('--max_seqs', type=int, default=None, help='Maximum number of sequences to export per dataset')
    parser.add_argument('--fps', type=int, default=30, help='FPS for MP4 outputs')
    parser.add_argument('--quality', type=int, default=8, help='imageio/libx264 quality (0 worst, 10 best)')
    parser.add_argument('--macro_block_size', type=int, default=16, help='H.264 macro block size (use 16 for compatibility)')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file {args.checkpoint} does not exist")
        return

    runner = TrainingDatasetToVideos(args.checkpoint, args.output_dir)

    if args.dataset:
        runner.process_dataset_to_videos(
            args.dataset,
            max_sequences=args.max_seqs,
            fps=args.fps,
            quality=args.quality,
            macro_block_size=args.macro_block_size
        )
    else:
        runner.process_all_training_datasets_to_videos(
            max_sequences_per_dataset=args.max_seqs,
            fps=args.fps,
            quality=args.quality,
            macro_block_size=args.macro_block_size
        )


if __name__ == "__main__":
    main()
