import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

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

class TrainingDatasetInference:
    def __init__(self, checkpoint_path: str, output_dir: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model = self.load_model()
        self.cam_model = self.load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

        print(f"Models loaded successfully on device: {self.device}")

    def load_model(self):
        print(f"Loading model from: {self.checkpoint_path}")
        model = CameraHMR.load_from_checkpoint(self.checkpoint_path, strict=False)
        model = model.to(self.device)
        model.eval()
        return model

    def load_cam_model(self):
        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model

    def resize_image(self, img: np.ndarray, target_size: int) -> Tuple[float, np.ndarray]:
        height, width = img.shape[:2]
        aspect_ratio = width / height

        if aspect_ratio > 1:
            new_width = target_size
            new_height = int(target_size / aspect_ratio)
        else:
            new_width = int(target_size * aspect_ratio)
            new_height = target_size

        resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        final_img = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255

        start_x = (target_size - new_width) // 2
        start_y = (target_size - new_height) // 2
        final_img[start_y:start_y + new_height, start_x:start_x + new_width] = resized_img
        return aspect_ratio, final_img

    def get_cam_intrinsics(self, img: np.ndarray) -> np.ndarray:
        img_h, img_w, _ = img.shape
        _, img_full_resized = self.resize_image(img, IMAGE_SIZE)
        img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1)) / 255.0
        img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())

        with torch.no_grad():
            estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]]).astype(np.float32)
        return cam_int

    @staticmethod
    def convert_to_full_img_cam(pare_cam: torch.Tensor,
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

    def render_overlay_frame(self, img_bgr: np.ndarray, center: np.ndarray, scale: float, cam_int: np.ndarray) -> np.ndarray:
        """
        Return a single overlay frame (BGR) for a given image.
        """
        from core.datasets.dataset import Dataset
        dataset = Dataset(img_bgr, center.reshape(1, -1), np.array([scale]), cam_int, False, "")
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        for batch in dataloader:
            batch = recursive_to(batch, self.device)
            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)

            smpl_output = self.smpl_model(**{k: v.float() for k, v in out_smpl_params.items()})
            vertices = smpl_output.vertices
            img_h, img_w = batch['img_size'][0]
            cam_trans = self.convert_to_full_img_cam(
                pare_cam=out_cam,
                bbox_height=batch['box_size'],
                bbox_center=batch['box_center'],
                img_w=img_w,
                img_h=img_h,
                focal_length=batch['cam_int'][:, 0, 0]
            )

            pred_vertices_array = (vertices + cam_trans.unsqueeze(1)).detach().cpu().numpy()
            renderer = Renderer(
                focal_length=focal_length_[0].item(),
                img_w=img_w,
                img_h=img_h,
                faces=self.smpl_model.faces,
                same_mesh_color=True
            )
            frame = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_bgr.copy())
            renderer.delete()
            return frame

        # Fallback (should not hit)
        return img_bgr

    def process_single_image(self,
                             img_path: str,
                             center: np.ndarray,
                             scale: float,
                             cam_int: np.ndarray,
                             dataset_name: str,
                             img_idx: int) -> bool:
        """
        Legacy path: process a single image and save an overlay JPG.
        """
        try:
            img_cv2 = cv2.imread(str(img_path))
            if img_cv2 is None:
                print(f"Warning: Could not load image {img_path}")
                return False

            # Build overlay via the video-frame path to keep results consistent
            frame = self.render_overlay_frame(img_cv2, center, scale, cam_int)

            img_name = Path(img_path).stem
            output_img_folder = os.path.join(self.output_dir, dataset_name)
            os.makedirs(output_img_folder, exist_ok=True)
            overlay_fname = os.path.join(output_img_folder, f'{img_name}_{img_idx:06d}_overlay.jpg')
            cv2.imwrite(overlay_fname, frame)
            return True

        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False

    def process_dataset(self, dataset_name: str, max_images: Optional[int] = None):
        """
        Legacy path: process images and write per-frame JPG overlays.
        """
        print(f"\nProcessing dataset (images): {dataset_name}")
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
        centers = data['center']
        scales = data['scale']

        print(f"Found {len(img_names)} images in dataset")

        success_count = 0
        total_images = len(img_names) if max_images is None else min(max_images, len(img_names))

        for idx in tqdm(range(total_images), desc=f"Processing {dataset_name}"):
            rel = img_names[idx]
            img_path = os.path.join(img_dir, rel)
            if not os.path.exists(img_path):
                print(f"Warning: Image {img_path} does not exist")
                continue

            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                continue

            cam_int = self.get_cam_intrinsics(img_cv2)

            if self.process_single_image(img_path, centers[idx], scales[idx], cam_int, dataset_name, idx):
                success_count += 1

        print(f"Successfully processed {success_count}/{total_images} images from {dataset_name}")

    def process_dataset_to_videos(self, dataset_name: str, max_sequences: Optional[int] = None, fps: int = 30):
        """
        NEW: group frames by sequence and save each sequence as MP4: seq_<seq_dir>.mp4
        Assumes imgname entries are like ".../<seq_dir>/<seq_dir>_<frame>.png"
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
        centers = data['center']
        scales = data['scale']

        # 1) group (frame_idx, global_idx) by seq_dir
        def _parse_seq_and_frame(rel: str) -> Tuple[str, int]:
            parts = rel.split('/')
            seq_dir = parts[-2] if len(parts) >= 2 else "000000"
            base = os.path.splitext(parts[-1])[0]
            try:
                frame_idx = int(base.split('_')[-1])
            except Exception:
                frame_idx = 0
            return seq_dir, frame_idx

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
            print(f"[{sidx+1}/{total_seqs}] Writing {out_path} ({len(indices)} frames @ {fps} fps)")

            writer = None
            for i in indices:
                rel = img_names[i]
                img_path = os.path.join(img_dir, rel)
                if not os.path.exists(img_path):
                    continue
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    continue

                cam_int = self.get_cam_intrinsics(img_bgr)
                frame_bgr = self.render_overlay_frame(
                    img_bgr=img_bgr,
                    center=centers[i],
                    scale=scales[i],
                    cam_int=cam_int
                )

                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

                writer.write(frame_bgr)

            if writer is not None:
                writer.release()
                written += 1
            else:
                print(f"  [skip] No valid frames for sequence {sd}")

        print(f"[Video] Wrote {written}/{total_seqs} sequences for {dataset_name} to {out_dir}")

    def process_all_training_datasets(self, max_images_per_dataset: Optional[int] = None):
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
                self.process_dataset(dataset_name, max_images_per_dataset)
            else:
                print(f"Skipping {dataset_name} - not available")

        print("\nCompleted processing all training datasets!")
        print(f"Results saved in: {self.output_dir}")

    def process_all_training_datasets_to_videos(self, max_sequences_per_dataset: Optional[int] = None, fps: int = 30):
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
                self.process_dataset_to_videos(dataset_name, max_sequences_per_dataset, fps=fps)
            else:
                print(f"Skipping {dataset_name} - not available")

        print("\nCompleted per-sequence video export for all training datasets!")
        print(f"Results saved in: {self.output_dir}")

class TrainingDatasetComparison:
    def __init__(self, checkpoint_path: str, output_dir: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model = self.load_model()
        self.cam_model = self.load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

        # BEDLAM original image roots (adjust as needed)
        self.bedlam_original_paths = {
            'closeup-suburba-bbox44': 'data/training-images/BEDLAM_30fps/20221011_1_250_batch01hand_closeup_suburb_a/png',
            'closeup-suburbb-bbox44': 'data/training-images/BEDLAM_30fps/20221011_1_250_batch01hand_closeup_suburb_b/png',
            'closeup-suburbc-bbox44': 'data/training-images/BEDLAM_30fps/20221011_1_250_batch01hand_closeup_suburb_c/png',
            'closeup-suburbd-bbox44': 'data/training-images/BEDLAM_30fps/20221011_1_250_batch01hand_closeup_suburb_d/png',
            'closeup-gym-bbox44': 'data/training-images/BEDLAM_30fps/20221012_1_500_batch01hand_closeup_highSchoolGym/png',
            'zoom-suburbb-frameocc-bbox44': 'data/training-images/BEDLAM_30fps/20221018_1_250_batch01hand_zoom_suburb_b/png',
            'closeup-suburbb-bmi-bbox44': 'data/training-images/BEDLAM_30fps/20221019_1_250_highbmihand_closeup_suburb_b/png',
            'closeup-suburbc-bmi-bbox44': 'data/training-images/BEDLAM_30fps/20221019_1_250_highbmihand_closeup_suburb_c/png'
        }

        print(f"Models loaded successfully on device: {self.device}")

    def load_model(self):
        print(f"Loading model from: {self.checkpoint_path}")
        model = CameraHMR.load_from_checkpoint(self.checkpoint_path, strict=False)
        model = model.to(self.device)
        model.eval()
        return model

    def load_cam_model(self):
        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model

    def resize_image(self, img: np.ndarray, target_size: int) -> Tuple[float, np.ndarray]:
        height, width = img.shape[:2]
        aspect_ratio = width / height
        if aspect_ratio > 1:
            new_width = target_size
            new_height = int(target_size / aspect_ratio)
        else:
            new_width = int(target_size * aspect_ratio)
            new_height = target_size
        resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        final_img = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
        start_x = (target_size - new_width) // 2
        start_y = (target_size - new_height) // 2
        final_img[start_y:start_y + new_height, start_x:start_x + new_width] = resized_img
        return aspect_ratio, final_img

    def get_cam_intrinsics(self, img: np.ndarray) -> np.ndarray:
        img_h, img_w, _ = img.shape
        _, img_full_resized = self.resize_image(img, IMAGE_SIZE)
        img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1)) / 255.0
        img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())
        with torch.no_grad():
            estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]]).astype(np.float32)
        return cam_int

    @staticmethod
    def convert_to_full_img_cam(pare_cam: torch.Tensor,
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

    def render_mesh_overlay(self, vertices: torch.Tensor, cam_trans: torch.Tensor,
                            img: np.ndarray, focal_length: float, img_w: int, img_h: int, faces: np.ndarray) -> np.ndarray:
        pred_vertices_array = (vertices + cam_trans.unsqueeze(1)).detach().cpu().numpy()
        renderer = Renderer(
            focal_length=focal_length,
            img_w=img_w,
            img_h=img_h,
            faces=faces,
            same_mesh_color=True
        )
        front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img.copy())
        renderer.delete()
        return front_view

    def find_corresponding_bedlam_image(self, rel_img_name: str, dataset_name: str) -> Optional[str]:
        parts = rel_img_name.split('/')
        if len(parts) >= 2:
            seq_dir = parts[-2]
            frame_file = parts[-1]
            root = self.bedlam_original_paths.get(dataset_name)
            if root:
                return os.path.join(root, seq_dir, frame_file)
        return None

    def create_side_by_side_comparison(self, img_path: str, center: np.ndarray, scale: float,
                                       cam_int: np.ndarray, dataset_name: str, img_idx: int) -> bool:
        try:
            training_img = cv2.imread(str(img_path))
            if training_img is None:
                print(f"Warning: Could not load training image {img_path}")
                return False

            rel = os.path.relpath(img_path, DATASET_FOLDERS[dataset_name])
            bedlam_img_path = self.find_corresponding_bedlam_image(rel, dataset_name)
            if bedlam_img_path is None or not os.path.exists(bedlam_img_path):
                print(f"Warning: BEDLAM pair not found for {rel}")
                return False

            bedlam_img = cv2.imread(bedlam_img_path)
            if bedlam_img is None:
                print(f"Warning: Could not load BEDLAM image {bedlam_img_path}")
                return False

            if "closeup" in dataset_name:
                bedlam_img = cv2.rotate(bedlam_img, cv2.ROTATE_90_CLOCKWISE)

            from core.datasets.dataset import Dataset
            dataset = Dataset(training_img, center.reshape(1, -1), np.array([scale]), cam_int, False, img_path)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

            for batch in dataloader:
                batch = recursive_to(batch, self.device)
                with torch.no_grad():
                    out_smpl_params, out_cam, focal_length_ = self.model(batch)

                smpl_output = self.smpl_model(**{k: v.float() for k, v in out_smpl_params.items()})
                vertices = smpl_output.vertices
                img_h, img_w = batch['img_size'][0]
                cam_trans = self.convert_to_full_img_cam(
                    pare_cam=out_cam,
                    bbox_height=batch['box_size'],
                    bbox_center=batch['box_center'],
                    img_w=img_w,
                    img_h=img_h,
                    focal_length=batch['cam_int'][:, 0, 0]
                )

                focal_length = float(focal_length_[0].item())
                pred_overlay = self.render_mesh_overlay(vertices, cam_trans, training_img, focal_length, img_w, img_h, self.smpl_model.faces)
                gt_overlay = self.render_mesh_overlay(vertices, cam_trans, bedlam_img, focal_length, img_w, img_h, self.smpl_model.faces)

                comparison = np.concatenate([pred_overlay, gt_overlay], axis=1)
                img_name = Path(img_path).stem
                output_img_folder = os.path.join(self.output_dir, dataset_name)
                os.makedirs(output_img_folder, exist_ok=True)
                comparison_fname = os.path.join(output_img_folder, f'{img_name}_{img_idx:06d}_comparison.jpg')
                cv2.imwrite(comparison_fname, comparison)
                return True

        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False

    def process_dataset_comparison(self, dataset_name: str, max_images: Optional[int] = None):
        print(f"\nProcessing dataset comparison: {dataset_name}")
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
        centers = data['center']
        scales = data['scale']

        print(f"Found {len(img_names)} images in dataset")

        success_count = 0
        total_images = len(img_names) if max_images is None else min(max_images, len(img_names))

        for idx in tqdm(range(total_images), desc=f"Processing {dataset_name} comparison"):
            rel = img_names[idx]
            img_path = os.path.join(img_dir, rel)
            if not os.path.exists(img_path):
                print(f"Warning: Image {img_path} does not exist")
                continue

            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                continue
            cam_int = self.get_cam_intrinsics(img_cv2)

            if self.create_side_by_side_comparison(img_path, centers[idx], scales[idx], cam_int, dataset_name, idx):
                success_count += 1

        print(f"Successfully processed {success_count}/{total_images} comparison images from {dataset_name}")

    def process_all_comparisons(self, max_images_per_dataset: Optional[int] = None):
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
                self.process_dataset_comparison(dataset_name, max_images_per_dataset)
            else:
                print(f"Skipping {dataset_name} - not available")

        print("\nCompleted processing all training dataset comparisons!")
        print(f"Results saved in: {self.output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Run inference on training dataset with mesh overlay')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--dataset', type=str, default=None, help='Specific dataset to process (if None, processes all)')
    parser.add_argument('--comparison', action='store_true', help='Create side-by-side comparison with ground truth (pairs)')

    # Legacy image export
    parser.add_argument('--max_images', type=int, default=None, help='[legacy] Maximum number of images to process per dataset')

    # New per-sequence video export
    parser.add_argument('--max_seqs', type=int, default=None, help='Maximum number of sequences to export per dataset (videos)')
    parser.add_argument('--fps', type=int, default=30, help='FPS for MP4 outputs')

    args = parser.parse_args()

    # Validate checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file {args.checkpoint} does not exist")
        return

    if args.comparison:
        # Comparison mode
        comparison = TrainingDatasetComparison(args.checkpoint, args.output_dir)
        if args.dataset:
            comparison.process_dataset_comparison(args.dataset, args.max_images)
        else:
            comparison.process_all_comparisons(args.max_images)
        return

    # Inference mode (images or per-sequence videos)
    inference = TrainingDatasetInference(args.checkpoint, args.output_dir)

    if args.dataset:
        # Prefer per-sequence export when --max_seqs is provided, else legacy images
        if args.max_seqs is not None or args.fps is not None:
            inference.process_dataset_to_videos(args.dataset, max_sequences=args.max_seqs, fps=args.fps)
        else:
            inference.process_dataset(args.dataset, args.max_images)
    else:
        # All datasets
        if args.max_seqs is not None or args.fps is not None:
            inference.process_all_training_datasets_to_videos(max_sequences_per_dataset=args.max_seqs, fps=args.fps)
        else:
            inference.process_all_training_datasets(args.max_images)


if __name__ == "__main__":
    main()
