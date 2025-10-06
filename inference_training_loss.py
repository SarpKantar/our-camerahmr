#!/usr/bin/env python3
"""
Script to run inference on all images in the training dataset and overlay mesh results.
This script loads your trained checkpoint and processes every image in your training datasets.
Now uses imageio.get_writer (libx264) via save_one_video(...) for video saving.
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from glob import glob
from tqdm import tqdm
import argparse
from typing import List, Dict, Iterable, Optional

import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import imageio  # <- use imageio.get_writer (v2 API)

from core.camerahmr_model import CameraHMR
from core.configs import DATASET_FOLDERS, DATASET_FILES
from core.constants import SMPL_MODEL_PATH, NUM_BETAS, IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, NUM_JOINTS
from core.utils.renderer_pyrd import Renderer
from core.utils import recursive_to
from core.utils.geometry import batch_rot2aa
from core.cam_model.fl_net import FLNet
from core.constants import CAM_MODEL_CKPT
from core.datasets.dataset_train import DatasetTrain
from torchvision.transforms import Normalize
from core.losses import Keypoint3DLoss, Keypoint2DLoss, VerticesLoss
from core.utils.train_utils import perspective_projection, trans_points2d_parallel
from core.datasets.utils import gen_trans_from_patch_cv
import smplx
import trimesh

# ---------- Video writer helper (as requested) ----------
def save_one_video(file_path, videos, fps=30, quality=8, macro_block_size=None):
    try:
        video_writer = imageio.get_writer(
            file_path,
            fps=fps,
            codec='libx264',
            quality=quality,
            macro_block_size=macro_block_size
        )
        for frame in videos:
            video_writer.append_data(frame)
        video_writer.close()
        return True
    except Exception as e:
        print(f"Video save error: {e}")
        return False
# --------------------------------------------------------


def _group_indices_by_sequence(img_names: np.ndarray) -> Dict[str, List[int]]:
    """
    Groups dataset indices by sequence directory.
    Expects paths like '000001/000001_000000.png'.
    Returns dict: { '000001': [indices...] }
    """
    seq_to_idxs: Dict[str, List[int]] = {}
    for i, p in enumerate(img_names):
        parts = str(p).split('/')
        seq = parts[-2] if len(parts) >= 2 else 'unknown'
        seq_to_idxs.setdefault(seq, []).append(i)
    # Ensure frame order in each sequence
    for seq in seq_to_idxs:
        seq_to_idxs[seq].sort(key=lambda i: int(Path(img_names[i]).stem.split('_')[-1]))
    return seq_to_idxs


def _ensure_u8_image(img: np.ndarray) -> np.ndarray:
    """
    Make sure the image is contiguous uint8 in [0,255] for encoders.
    Handles float [0,1] or [0,255], and other dtypes.
    """
    if img is None:
        return img
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    # if floats, scale if likely in [0,1]
    if arr.dtype in (np.float32, np.float64):
        m = float(arr.max()) if arr.size else 1.0
        if m <= 1.0 + 1e-6:
            arr = arr * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    return np.ascontiguousarray(arr)


class TrainingDatasetInference:
    def __init__(self, checkpoint_path: str, output_dir: str,  fps: int = 30):
        """
        Initialize the inference pipeline for training dataset.
        
        Args:
            checkpoint_path: Path to your trained checkpoint
            output_dir: Directory to save mesh overlay results
        """
        self.fps = fps
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load models
        self.model = self.load_model()
        self.cam_model = self.load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
        
        print(f"Models loaded successfully on device: {self.device}")
    
    def load_model(self):
        """Load the trained CameraHMR model from checkpoint."""
        print(f"Loading model from: {self.checkpoint_path}")
        model = CameraHMR.load_from_checkpoint(self.checkpoint_path, strict=False)
        model = model.to(self.device)
        model.eval()
        return model
    
    def load_cam_model(self):
        """Load the camera focal length estimation model."""
        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model
    
    def get_cam_intrinsics(self, img):
        """Estimate camera intrinsics from image using the FLNet model."""
        img_h, img_w, c = img.shape
        aspect_ratio, img_full_resized = self.resize_image(img, IMAGE_SIZE)
        img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1))/255.0
        img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())

        estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w/2], [0, fl_h, img_h / 2], [0, 0, 1]]).astype(np.float32)
        return cam_int
    
    def resize_image(self, img, target_size):
        """Resize image while maintaining aspect ratio."""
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
    
    def convert_to_full_img_cam(self, pare_cam, bbox_height, bbox_center, img_w, img_h, focal_length):
        """Convert camera parameters to full image coordinates."""
        s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
        tz = 2. * focal_length / (bbox_height * s)
        cx = 2. * (bbox_center[:, 0] - (img_w / 2.)) / (s * bbox_height)
        cy = 2. * (bbox_center[:, 1] - (img_h / 2.)) / (s * bbox_height)
        cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        return cam_t
    
    def get_output_mesh(self, params, pred_cam, batch):
        """Generate mesh from SMPL parameters and camera."""
        smpl_output = self.smpl_model(**{k: v.float() for k, v in params.items()})
        pred_keypoints_3d = smpl_output.joints
        pred_vertices = smpl_output.vertices
        img_h, img_w = batch['img_size'][0]
        cam_trans = self.convert_to_full_img_cam(
            pare_cam=pred_cam,
            bbox_height=batch['box_size'],
            bbox_center=batch['box_center'],
            img_w=img_w,
            img_h=img_h,
            focal_length=batch['cam_int'][:, 0, 0]
        )
        return pred_vertices, pred_keypoints_3d, cam_trans
    
    def process_single_image(self, img_path: str, center: np.ndarray, scale: float, cam_int: np.ndarray, 
                           dataset_name: str, img_idx: int) -> bool:
        """
        Process a single image and generate mesh overlay (saves a JPG overlay).
        """
        try:
            # Load image
            img_cv2 = cv2.imread(str(img_path))
            if img_cv2 is None:
                print(f"Warning: Could not load image {img_path}")
                return False
            
            # Create dataset entry
            from core.datasets.dataset import Dataset
            dataset = Dataset(img_cv2, center.reshape(1, -1), np.array([scale]), cam_int, False, img_path)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

            for batch in dataloader:
                batch = recursive_to(batch, self.device)
                
                with torch.no_grad():
                    out_smpl_params, out_cam, focal_length_ = self.model(batch)

                # Get mesh output
                output_vertices, output_joints, output_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

                # Generate filenames
                img_name = Path(img_path).stem
                output_img_folder = os.path.join(self.output_dir, dataset_name)
                os.makedirs(output_img_folder, exist_ok=True)
                
                overlay_fname = os.path.join(output_img_folder, f'{img_name}_{img_idx:06d}_overlay.jpg')

                # Render overlay using the original CameraHMR approach (same as mesh_estimator.py)
                img_h, img_w = batch['img_size'][0]
                focal_length = (focal_length_[0], focal_length_[0])
                pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
                
                # Use the same Renderer class as the original demo
                renderer = Renderer(
                    focal_length=focal_length[0], 
                    img_w=img_w, 
                    img_h=img_h, 
                    faces=self.smpl_model.faces, 
                    same_mesh_color=True
                )
                
                front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
                overlay_fname = cv2.cvtColor(overlay_fname, cv2.COLOR_BGR2RGB)
                front_view = cv2.cvtColor(front_view, cv2.COLOR_BGR2RGB)
                cv2.imwrite(overlay_fname, front_view)
                renderer.delete()

                return True
                
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False
    
    def process_dataset(self, dataset_name: str, max_sequences: int = None):
        print(f"\nProcessing dataset (sequence videos): {dataset_name}")

        img_dir = DATASET_FOLDERS.get(dataset_name)
        if img_dir is None:
            print(f"Dataset {dataset_name} not found in DATASET_FOLDERS")
            return

        dataset_files = DATASET_FILES[1]  # Training datasets
        npz_file = dataset_files.get(dataset_name)
        if npz_file is None or not os.path.exists(npz_file):
            print(f"Dataset file for {dataset_name} missing")
            return

        data = np.load(npz_file, allow_pickle=True)
        img_names = data['imgname']
        centers   = data['center']
        scales    = data['scale']

        seq_to_idxs = _group_indices_by_sequence(img_names)
        all_seqs = sorted(seq_to_idxs.keys())
        if max_sequences is not None:
            all_seqs = all_seqs[:max_sequences]

        # Prepare dataset folder
        output_img_folder = os.path.join(self.output_dir, dataset_name)
        os.makedirs(output_img_folder, exist_ok=True)

        done = 0
        for seq_count, seq in enumerate(all_seqs):
            idxs = seq_to_idxs[seq]
            video_name = os.path.join(output_img_folder, f"seq_{seq_count:06d}.mp4")
            frames: List[np.ndarray] = []

            for j, idx in enumerate(idxs):
                img_rel = img_names[idx]
                img_path = os.path.join(img_dir, img_rel)
                if not os.path.exists(img_path):
                    print(f"Warning: Image missing {img_path}")
                    continue

                center = centers[idx]
                scale  = scales[idx]

                img_cv2 = cv2.imread(img_path)
                if img_cv2 is None:
                    print(f"Warning: Could not read {img_path}")
                    continue

                cam_int = self.get_cam_intrinsics(img_cv2)

                # Build the dataset sample and run the model
                from core.datasets.dataset import Dataset
                dataset = Dataset(img_cv2, center.reshape(1, -1), np.array([scale]), cam_int, False, img_path)
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

                with torch.no_grad():
                    for batch in dataloader:
                        batch = recursive_to(batch, self.device)
                        out_smpl_params, out_cam, focal_length_ = self.model(batch)
                        output_vertices, _, output_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

                        img_h, img_w = batch['img_size'][0]
                        focal_length = (focal_length_[0].item(), focal_length_[0].item())
                        pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()

                        renderer = Renderer(
                            focal_length=focal_length[0],
                            img_w=img_w,
                            img_h=img_h,
                            faces=self.smpl_model.faces,
                            same_mesh_color=True
                        )
                        frame = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
                        renderer.delete()

                        frame = _ensure_u8_image(frame)
                        frames.append(frame)

            if len(frames) > 0:
                ok = save_one_video(video_name, frames, fps=self.fps, quality=8, macro_block_size=None)
                if ok:
                    print(f"Wrote {video_name}")
                    done += 1
                else:
                    print(f"Failed writing {video_name}")
            else:
                print(f"Skipped sequence {seq} (no valid frames)")

        print(f"Finished {done}/{len(all_seqs)} sequences in {dataset_name}")

    
    
    def process_all_training_datasets(self, max_sequences_per_dataset: int = None):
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
                self.process_dataset(dataset_name, max_sequences_per_dataset)
            else:
                print(f"Skipping {dataset_name} - not available")
        print("\nCompleted processing all training datasets!")
        print(f"Results saved in: {self.output_dir}")


class TrainingDatasetComparison:
    def __init__(self, checkpoint_path: str, output_dir: str, fps: int = 30):
        self.fps = fps
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load models
        self.model = self.load_model()
        self.cam_model = self.load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
        # Loss modules (mirror training)
        self.kp3d_loss = Keypoint3DLoss(loss_type='l1')
        self.kp2d_loss = Keypoint2DLoss(loss_type='l1')
        self.verts_loss = VerticesLoss(loss_type='l1')
        
        # Define BEDLAM original image paths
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
        """Load the trained CameraHMR model from checkpoint."""
        print(f"Loading model from: {self.checkpoint_path}")
        model = CameraHMR.load_from_checkpoint(self.checkpoint_path, strict=False)
        model = model.to(self.device)
        model.eval()
        return model
    
    def load_cam_model(self):
        """Load the camera focal length estimation model."""
        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model
    
    def convert_gt_smpl_params(self, gt_smpl_params):
        """Convert ground truth SMPL parameters to match model output format."""
        from core.utils.geometry import aa_to_rotmat
        
        # Convert global_orient from axis-angle to rotation matrix
        gt_global_orient_aa = torch.from_numpy(gt_smpl_params['global_orient']).to(self.device)
        gt_global_orient_rotmat = aa_to_rotmat(gt_global_orient_aa.view(-1, 3)).view(1, 1, 3, 3)
        
        # Convert body_pose from axis-angle to rotation matrix
        gt_body_pose_aa = torch.from_numpy(gt_smpl_params['body_pose']).to(self.device)
        gt_body_pose_rotmat = aa_to_rotmat(gt_body_pose_aa.view(-1, 3)).view(1, 23, 3, 3)
        
        # Handle betas - take only first 10 parameters if GT has 11
        gt_betas = torch.from_numpy(gt_smpl_params['betas']).to(self.device)
        if gt_betas.shape[-1] == 11:
            gt_betas = gt_betas[:, :10]  # Take only first 10 shape parameters
        gt_betas = gt_betas.view(1, 10)  # Reshape to match model output
        
        converted_params = {
            'global_orient': gt_global_orient_rotmat,
            'body_pose': gt_body_pose_rotmat,
            'betas': gt_betas
        }
        
        return converted_params
    
    def get_cam_intrinsics(self, img):
        """Estimate camera intrinsics from image using the FLNet model."""
        img_h, img_w, c = img.shape
        aspect_ratio, img_full_resized = self.resize_image(img, IMAGE_SIZE)
        img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1))/255.0
        img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())

        estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w/2], [0, fl_h, img_h / 2], [0, 0, 1]]).astype(np.float32)
        return cam_int
    
    def resize_image(self, img, target_size):
        """Resize image while maintaining aspect ratio."""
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
    
    def convert_to_full_img_cam(self, pare_cam, bbox_height, bbox_center, img_w, img_h, focal_length):
        """Convert camera parameters to full image coordinates."""
        s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
        tz = 2. * focal_length / (bbox_height * s)
        cx = 2. * (bbox_center[:, 0] - (img_w / 2.)) / (s * bbox_height)
        cy = 2. * (bbox_center[:, 1] - (img_h / 2.)) / (s * bbox_height)
        cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        return cam_t
    
    def get_output_mesh(self, params, pred_cam, batch):
        """Generate mesh from SMPL parameters and camera."""
        smpl_output = self.smpl_model(**{k: v.float() for k, v in params.items()})
        pred_keypoints_3d = smpl_output.joints
        pred_vertices = smpl_output.vertices
        img_h, img_w = batch['img_size'][0]
        cam_trans = self.convert_to_full_img_cam(
            pare_cam=pred_cam,
            bbox_height=batch['box_size'],
            bbox_center=batch['box_center'],
            img_w=img_w,
            img_h=img_h,
            focal_length=batch['cam_int'][:, 0, 0]
        )
        return pred_vertices, pred_keypoints_3d, cam_trans
    
    def get_ground_truth_mesh(self, smpl_params, batch, cam_trans):
        """Generate ground truth mesh from SMPL parameters in npz file."""
        smpl_output = self.smpl_model(**{k: v.float() for k, v in smpl_params.items()})
        pred_keypoints_3d = smpl_output.joints
        pred_vertices = smpl_output.vertices
        
        gt_cam_trans = torch.from_numpy(cam_trans).to(self.device).float()

        return pred_vertices, pred_keypoints_3d, gt_cam_trans
    
    def render_mesh_overlay(self, vertices, cam_trans, img, focal_length, img_w, img_h, faces):
        """Render mesh overlay on image."""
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
    
    def find_corresponding_bedlam_image(self, img_name, dataset_name):
        """Find the corresponding original BEDLAM image."""
        # Extract sequence and frame information from img_name
        # Format: seq_number/seq_number_frame_number.png
        parts = img_name.split('/')
        if len(parts) >= 2:
            seq_dir = parts[-2]  # e.g., "000001"
            frame_file = parts[-1]  # e.g., "000001_000000.png"
            
            bedlam_path = self.bedlam_original_paths.get(dataset_name)
            if bedlam_path:
                bedlam_img_path = os.path.join(bedlam_path, seq_dir, frame_file)
                return bedlam_img_path
        return None
    
    def create_side_by_side_comparison(self, img_path: str, center: np.ndarray, scale: float, 
                                     cam_int: np.ndarray, smpl_params: dict, dataset_name: str, 
                                     img_idx: int) -> bool:
        """
        Create side-by-side comparison between predicted and ground truth mesh overlays.
        """
        try:
            # Load training image
            training_img = cv2.imread(str(img_path))
            if training_img is None:
                print(f"Warning: Could not load training image {img_path}")
                return False
            
            # Find corresponding BEDLAM original image
            img_name = os.path.relpath(img_path, DATASET_FOLDERS[dataset_name])
            bedlam_img_path = self.find_corresponding_bedlam_image(img_name, dataset_name)
            
            if bedlam_img_path is None or not os.path.exists(bedlam_img_path):
                print(f"Warning: Could not find corresponding BEDLAM image for {img_name}")
                return False
            
            bedlam_img = cv2.imread(bedlam_img_path)
            if bedlam_img is None:
                print(f"Warning: Could not load BEDLAM image {bedlam_img_path}")
                return False
            
            if "closeup" in dataset_name:
                bedlam_img = cv2.rotate(bedlam_img, cv2.ROTATE_90_CLOCKWISE)
            
            # Process with your trained model (LEFT SIDE)
            from core.datasets.dataset import Dataset
            dataset = Dataset(training_img, center.reshape(1, -1), np.array([scale]), cam_int, False, img_path)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

            for batch in dataloader:
                batch = recursive_to(batch, self.device)
                
                with torch.no_grad():
                    out_smpl_params, out_cam, focal_length_ = self.model(batch)

                # Get predicted mesh output
                pred_vertices, pred_joints, pred_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
                
                # Render predicted mesh overlay
                img_h, img_w = batch['img_size'][0]
                focal_length = focal_length_[0].item()
                pred_overlay = self.render_mesh_overlay(pred_vertices, pred_cam_trans, training_img, 
                                                      focal_length, img_w, img_h, self.smpl_model.faces)
                
                # Prepare ground truth mesh using SMPL GT params
                converted_gt_params = self.convert_gt_smpl_params(smpl_params)
                gt_out = self.smpl_model(**{k: v.float() for k, v in converted_gt_params.items()})
                gt_vertices = gt_out.vertices
                gt_joints = gt_out.joints
                gt_cam_trans = torch.as_tensor(smpl_params['transl'], device=self.device, dtype=pred_cam_trans.dtype)
                gt_focal_length = float(smpl_params['f'][0])

                # Render ground truth mesh overlay (fix: use GT vertices & GT cam)
                gt_overlay = self.render_mesh_overlay(pred_vertices, pred_cam_trans, bedlam_img,
                                                      focal_length, img_w, img_h, self.smpl_model.faces)

                # Compute training-style losses
                # 3D keypoints loss (use first NUM_JOINTS joints + conf=1)
                ones_conf = torch.ones((1, NUM_JOINTS, 1), device=self.device, dtype=pred_joints.dtype)
                gt_kp3d_for_loss = torch.cat((gt_joints[:, :NUM_JOINTS, :], ones_conf), dim=-1)
                loss_kp3d = self.kp3d_loss(pred_joints[:, :NUM_JOINTS, :], gt_kp3d_for_loss, pelvis_id=25+14)

                # Vertices loss
                loss_verts = self.verts_loss(pred_vertices, gt_vertices)

                # 2D cropped keypoints loss
                K = batch['cam_int']  # [1,3,3]
                I = torch.eye(3, device=self.device).unsqueeze(0)
                pred_kp2d = perspective_projection(
                    pred_joints,
                    rotation=I,
                    translation=pred_cam_trans,
                    cam_intrinsics=K,
                )
                gt_kp2d = perspective_projection(
                    gt_joints,
                    rotation=I,
                    translation=gt_cam_trans,
                    cam_intrinsics=K,
                )

                # Build crop transform identical to Dataset cropping
                bbox_size = float(batch['box_size'][0])
                c_x = float(batch['box_center'][0, 0])
                c_y = float(batch['box_center'][0, 1])
                trans_2x3 = gen_trans_from_patch_cv(c_x, c_y, bbox_size, bbox_size, IMAGE_SIZE, IMAGE_SIZE, 1.0, 0)
                trans_3x3 = np.eye(3, dtype=np.float64)
                trans_3x3[:2, :] = trans_2x3
                trans_tensor = torch.from_numpy(trans_3x3).to(self.device).unsqueeze(0)

                pred_kp2d_crop = trans_points2d_parallel(pred_kp2d, trans_tensor) / IMAGE_SIZE - 0.5
                gt_kp2d_crop = trans_points2d_parallel(gt_kp2d, trans_tensor) / IMAGE_SIZE - 0.5
                # Attach confidence 1.0 to GT 2D
                gt_kp2d_crop_conf = torch.cat([gt_kp2d_crop, torch.ones((1, gt_kp2d_crop.shape[1], 1), device=self.device, dtype=gt_kp2d_crop.dtype)], dim=-1)
                loss_kp2d_crop = self.kp2d_loss(pred_kp2d_crop, gt_kp2d_crop_conf)
            
                # Create side-by-side comparison and overlay loss values
                comparison = np.concatenate([pred_overlay, gt_overlay], axis=1)
                txt = f"kp3d: {loss_kp3d.item():.3f}  kp2d_crop: {loss_kp2d_crop.item():.3f}  verts: {loss_verts.item():.3f}"
                cv2.putText(comparison, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                
                # Save comparison
                img_name = Path(img_path).stem
                output_img_folder = os.path.join(self.output_dir, dataset_name)
                os.makedirs(output_img_folder, exist_ok=True)
                
                comparison_fname = os.path.join(output_img_folder, f'{img_name}_{img_idx:06d}_comparison.jpg')
                comparison_fname = cv2.cvtColor(comparison_fname, cv2.COLOR_BGR2RGB)
                cv2.imwrite(comparison_fname, _ensure_u8_image(comparison))
                
                return True
                
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False
    
    def process_dataset_comparison(self, dataset_name: str, max_sequences: int = None):
        print(f"\nProcessing dataset comparison (sequence videos): {dataset_name}")

        img_dir = DATASET_FOLDERS.get(dataset_name)
        if img_dir is None:
            print(f"Dataset {dataset_name} not found in DATASET_FOLDERS")
            return

        dataset_files = DATASET_FILES[1]
        npz_file = dataset_files.get(dataset_name)
        if npz_file is None or not os.path.exists(npz_file):
            print(f"Dataset file missing for {dataset_name}")
            return

        data = np.load(npz_file, allow_pickle=True)
        img_names = data['imgname']
        centers   = data['center']
        scales    = data['scale']

        if not all(k in data for k in ['pose_cam', 'shape', 'trans_cam', 'cam_int']):
            print("Warning: No ground truth SMPL parameters found in dataset")
            return

        gt_smpl_params = {
            'global_orient': data['pose_cam'][:, :3],
            'body_pose': data['pose_cam'][:, 3:],
            'betas': data['shape'],
            'cam_trans': data['trans_cam'],
            'f': data['cam_int'][:, 0, 0],
        }

        seq_to_idxs = _group_indices_by_sequence(img_names)
        all_seqs = sorted(seq_to_idxs.keys())
        if max_sequences is not None:
            all_seqs = all_seqs[:max_sequences]

        output_img_folder = os.path.join(self.output_dir, dataset_name)
        os.makedirs(output_img_folder, exist_ok=True)

        done = 0
        for seq_count, seq in enumerate(all_seqs):
            idxs = seq_to_idxs[seq]
            video_name = os.path.join(output_img_folder, f"seq_{seq_count:06d}.mp4")
            comparison_frames: List[np.ndarray] = []

            for idx in idxs:
                img_rel = img_names[idx]
                img_path = os.path.join(img_dir, img_rel)
                if not os.path.exists(img_path):
                    print(f"Missing image {img_path}")
                    continue

                center = centers[idx]
                scale  = scales[idx]

                training_img = cv2.imread(str(img_path))
                if training_img is None:
                    continue

                bedlam_img_path = self.find_corresponding_bedlam_image(
                    os.path.relpath(img_path, DATASET_FOLDERS[dataset_name]),
                    dataset_name
                )
                if bedlam_img_path is None or not os.path.exists(bedlam_img_path):
                    continue
                bedlam_img = cv2.imread(bedlam_img_path)
                if bedlam_img is None:
                    continue
                if "closeup" in dataset_name:
                    bedlam_img = cv2.rotate(bedlam_img, cv2.ROTATE_90_CLOCKWISE)

                cam_int = self.get_cam_intrinsics(training_img)

                # Build a batch and run model for prediction
                from core.datasets.dataset import Dataset
                dataset = Dataset(training_img, center.reshape(1, -1), np.array([scale]), cam_int, False, img_path)
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

                with torch.no_grad():
                    for batch in dataloader:
                        batch = recursive_to(batch, self.device)
                        out_smpl_params, out_cam, focal_length_ = self.model(batch)

                        # Pred mesh
                        pred_vertices, pred_joints, pred_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
                        img_h, img_w = batch['img_size'][0]
                        focal_length = float(focal_length_[0].item())

                        pred_overlay = self.render_mesh_overlay(
                            pred_vertices, pred_cam_trans, training_img, focal_length, img_w, img_h, self.smpl_model.faces
                        )

                        # GT mesh
                        gt_params = {
                            'global_orient': gt_smpl_params['global_orient'][idx:idx+1],
                            'body_pose': gt_smpl_params['body_pose'][idx:idx+1],
                            'betas': gt_smpl_params['betas'][idx:idx+1],
                            'transl': gt_smpl_params['cam_trans'][idx:idx+1],
                            'f': gt_smpl_params['f'][idx:idx+1],
                        }
                        converted_gt = self.convert_gt_smpl_params(gt_params)
                        gt_out = self.smpl_model(**{k: v.float() for k, v in converted_gt.items()})
                        gt_vertices = gt_out.vertices
                        gt_joints   = gt_out.joints
                        gt_cam_trans = torch.as_tensor(gt_params['transl'], device=self.device, dtype=pred_cam_trans.dtype)

                        gt_overlay = self.render_mesh_overlay(
                            pred_vertices, pred_cam_trans, bedlam_img, focal_length, img_w, img_h, self.smpl_model.faces
                        )

                        comparison = np.concatenate([pred_overlay, gt_overlay], axis=1)
                        comparison_frames.append(_ensure_u8_image(comparison))

            if len(comparison_frames) > 0:
                ok = save_one_video(video_name, comparison_frames, fps=self.fps, quality=8, macro_block_size=None)
                if ok:
                    print(f"Wrote {video_name}")
                    done += 1
                else:
                    print(f"Failed writing {video_name}")
            else:
                print(f"Skipped sequence {seq} (no valid frames)")

        print(f"Finished {done}/{len(all_seqs)} sequences for comparison in {dataset_name}")

        
    def process_all_comparisons(self, max_sequences_per_dataset: int = None):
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
                self.process_dataset_comparison(dataset_name, max_sequences_per_dataset)
            else:
                print(f"Skipping {dataset_name} - not available")
        print("\nCompleted processing all training dataset comparisons!")
        print(f"Results saved in: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Run inference on training dataset with mesh overlay')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--dataset', type=str, default=None, help='Specific dataset to process (if None, processes all)')
    parser.add_argument('--max_sequences', type=int, default=None, help='Maximum number of SEQUENCES to process per dataset')
    parser.add_argument('--fps', type=int, default=30, help='Output video FPS')
    parser.add_argument('--comparison', action='store_true', help='Create side-by-side comparison with ground truth')

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file {args.checkpoint} does not exist")
        return

    if args.comparison:
        comparison = TrainingDatasetComparison(args.checkpoint, args.output_dir, fps=args.fps)
        if args.dataset:
            comparison.process_dataset_comparison(args.dataset, args.max_sequences)
        else:
            comparison.process_all_comparisons(args.max_sequences)
    else:
        inference = TrainingDatasetInference(args.checkpoint, args.output_dir, fps=args.fps)
        if args.dataset:
            inference.process_dataset(args.dataset, args.max_sequences)
        else:
            inference.process_all_training_datasets(args.max_sequences)

if __name__ == "__main__":
    main()
