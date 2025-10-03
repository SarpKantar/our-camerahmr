#!/usr/bin/env python3
"""
Script to run inference on all images in the training dataset and overlay mesh results.
This script loads your trained checkpoint and processes every image in your training datasets.
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from glob import glob
from tqdm import tqdm
import argparse
from typing import List, Dict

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
from core.utils.geometry import batch_rot2aa
from core.cam_model.fl_net import FLNet
from core.constants import CAM_MODEL_CKPT
from core.datasets.dataset_train import DatasetTrain
from torchvision.transforms import Normalize
import smplx 
import trimesh


class TrainingDatasetInference:
    def __init__(self, checkpoint_path: str, output_dir: str):
        """
        Initialize the inference pipeline for training dataset.
        
        Args:
            checkpoint_path: Path to your trained checkpoint
            output_dir: Directory to save mesh overlay results
        """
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
                           dataset_name: str, img_idx: int, gt_smpl_params: dict = None) -> bool:
        """
        Process a single image and generate mesh overlay with loss information.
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

                # Calculate losses if ground truth is provided
                losses = None
                if gt_smpl_params is not None:
                    # Create output dict similar to training
                    output = {
                        'pred_smpl_params': out_smpl_params,
                        'pred_keypoints_3d': output_joints,
                        'pred_vertices': output_vertices
                    }
                    
                    # Add ground truth to batch
                    batch['gt_vertices'] = self.smpl_model(**{k: v.float() for k, v in gt_smpl_params.items()}).vertices
                    
                    losses = self.calculate_inference_losses(batch, output, gt_smpl_params)
                    print(f"Losses for {img_path}:")
                    for loss_name, loss_val in losses.items():
                        if isinstance(loss_val, dict):
                            print(f"  {loss_name}:")
                            for k, v in loss_val.items():
                                print(f"    {k}: {v:.4f}")
                        else:
                            print(f"  {loss_name}: {loss_val:.4f}")

                # Generate filenames
                img_name = Path(img_path).stem
                output_img_folder = os.path.join(self.output_dir, dataset_name)
                os.makedirs(output_img_folder, exist_ok=True)
                
                overlay_fname = os.path.join(output_img_folder, f'{img_name}_{img_idx:06d}_overlay.jpg')

                # Render overlay using the original CameraHMR approach
                img_h, img_w = batch['img_size'][0]
                focal_length = (focal_length_[0], focal_length_[0])
                pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
                
                renderer = Renderer(
                    focal_length=focal_length[0], 
                    img_w=img_w, 
                    img_h=img_h, 
                    faces=self.smpl_model.faces, 
                    same_mesh_color=True
                )
                
                front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
                
                # Overlay losses on image if available
                if losses is not None:
                    front_view = self.overlay_losses_on_image(front_view, losses)
                
                cv2.imwrite(overlay_fname, front_view)
                renderer.delete()

                return True
                
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False
    
    def process_dataset(self, dataset_name: str, max_images: int = None):
        """Process all images in a specific dataset with loss calculation."""
        print(f"\nProcessing dataset: {dataset_name}")
        
        # Get dataset paths
        img_dir = DATASET_FOLDERS.get(dataset_name)
        if img_dir is None:
            print(f"Dataset {dataset_name} not found in DATASET_FOLDERS")
            return
        
        # Load dataset data
        dataset_files = DATASET_FILES[1]  # Training datasets
        npz_file = dataset_files.get(dataset_name)
        if npz_file is None:
            print(f"Dataset file for {dataset_name} not found")
            return
        
        if not os.path.exists(npz_file):
            print(f"Dataset file {npz_file} does not exist")
            return
        
        # Load dataset
        data = np.load(npz_file, allow_pickle=True)
        img_names = data['imgname']
        centers = data['center']
        scales = data['scale']
        
        # Load ground truth SMPL parameters for loss calculation
        gt_smpl_params = None
        if 'pose_cam' in data and 'shape' in data:
            gt_smpl_params = {
                'global_orient': data['pose_cam'][:, :3],
                'body_pose': data['pose_cam'][:, 3:],
                'betas': data['shape']
            }
            print(f"Found ground truth SMPL parameters for loss calculation")
        
        print(f"Found {len(img_names)} images in dataset")
        
        # Process images
        success_count = 0
        total_images = len(img_names) if max_images is None else min(max_images, len(img_names))
        
        for idx in tqdm(range(total_images), desc=f"Processing {dataset_name}"):
            img_name = img_names[idx]
            img_path = os.path.join(img_dir, img_name)
            
            if not os.path.exists(img_path):
                print(f"Warning: Image {img_path} does not exist")
                continue
            
            center = centers[idx]
            scale = scales[idx]
            
            # Get ground truth SMPL params for this image
            gt_params = None
            if gt_smpl_params is not None:
                gt_params = {
                    'global_orient': torch.from_numpy(gt_smpl_params['global_orient'][idx:idx+1]).to(self.device),
                    'body_pose': torch.from_numpy(gt_smpl_params['body_pose'][idx:idx+1]).to(self.device),
                    'betas': torch.from_numpy(gt_smpl_params['betas'][idx:idx+1]).to(self.device)
                }
            
            # Estimate camera intrinsics
            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                continue
                
            cam_int = self.get_cam_intrinsics(img_cv2)
            
            # Process the image with loss calculation
            if self.process_single_image(img_path, center, scale, cam_int, dataset_name, idx, gt_params):
                success_count += 1
        
        print(f"Successfully processed {success_count}/{total_images} images from {dataset_name}")
    
    def process_all_training_datasets(self, max_images_per_dataset: int = None):
        """
        Process all training datasets.
        
        Args:
            max_images_per_dataset: Maximum number of images to process per dataset
        """
        # Get all training dataset names from the config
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
        
        print(f"\nCompleted processing all training datasets!")
        print(f"Results saved in: {self.output_dir}")

class TrainingDatasetComparison:
    def __init__(self, checkpoint_path: str, output_dir: str):
        """
        Initialize the comparison pipeline for training dataset.
        
        Args:
            checkpoint_path: Path to your trained checkpoint
            output_dir: Directory to save side-by-side comparison results
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.output_dir = Path(output_dir) # Use Path for easier file operations
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load models
        self.model = self.load_model()
        self.cam_model = self.load_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
        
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
        from core.utils.renderer_pyrd import Renderer
        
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
    
    def get_bedlam_image_path(self, img_path, dataset_name):
        """Find the corresponding original BEDLAM image path."""
        # Extract sequence and frame information from img_path
        # Format: data/training-images/BEDLAM_30fps/.../seq_number/seq_number_frame_number.png
        bedlam_path = self.bedlam_original_paths.get(dataset_name)
        if bedlam_path:
            # Remove the leading 'data/' from img_path
            img_path_relative = os.path.relpath(img_path, DATASET_FOLDERS[dataset_name])
            # Extract seq_number and frame_number
            parts = img_path_relative.split(os.sep)
            if len(parts) >= 4: # data/training-images/BEDLAM_30fps/seq_number/seq_number_frame_number.png
                seq_dir = parts[-3]
                frame_file = parts[-1]
                bedlam_img_path = os.path.join(bedlam_path, seq_dir, frame_file)
                return bedlam_img_path
        return None
    
    def create_side_by_side_comparison(self, img_path: str, center: np.ndarray, scale: float, 
                                     cam_int: np.ndarray, smpl_params: dict, dataset_name: str, 
                                     img_idx: int) -> bool:
        """
        Create side-by-side comparison between predicted and ground truth mesh overlays with loss information.
        """
        try:
            # Load training image
            training_img = cv2.imread(str(img_path))
            if training_img is None:
                print(f"Warning: Could not load training image {img_path}")
                return False
            training_img = cv2.cvtColor(training_img, cv2.COLOR_BGR2RGB)
            
            # Load corresponding BEDLAM image
            bedlam_img_path = self.get_bedlam_image_path(img_path, dataset_name)
            if bedlam_img_path is None:
                print(f"Warning: Could not find BEDLAM image for {img_path}")
                return False
                
            bedlam_img = cv2.imread(bedlam_img_path)
            if bedlam_img is None:
                print(f"Warning: Could not load BEDLAM image {bedlam_img_path}")
                return False
            bedlam_img = cv2.cvtColor(bedlam_img, cv2.COLOR_BGR2RGB)
            
            # Rotate BEDLAM image if it's a closeup scene
            if 'closeup' in dataset_name.lower():
                bedlam_img = cv2.rotate(bedlam_img, cv2.ROTATE_90_CLOCKWISE)
            
            # Get model prediction
            batch = self.prepare_batch(img_path, center, scale, cam_int)
            with torch.no_grad():
                output = self.model(batch)
                out_smpl_params, out_cam, focal_length_ = output['pred_smpl_params'], output['pred_cam'], output['focal_length']
            
            # Get predicted mesh
            pred_vertices, pred_joints, pred_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, focal_length_, batch)
            
            # Convert GT SMPL parameters and get GT mesh
            converted_gt_params = self.convert_gt_smpl_params(smpl_params)
            gt_vertices, gt_joints, gt_cam_trans = self.get_ground_truth_mesh(converted_gt_params, batch, smpl_params['trans_cam'])
            
            # Calculate losses
            losses = self.calculate_comparison_losses(batch, output, smpl_params, converted_gt_params)
            
            # Render mesh overlays
            img_h, img_w = batch['img_size'][0]
            focal_length = focal_length_[0].item()
            gt_focal_length = cam_int[0, 0]
            
            # Render predicted mesh overlay
            pred_overlay = self.render_mesh_overlay(pred_vertices, pred_cam_trans, training_img, 
                                                  focal_length, img_w, img_h, self.smpl_model.faces)
            
            # Render GT mesh overlay on BEDLAM image
            gt_overlay = self.render_mesh_overlay(gt_vertices, gt_cam_trans, bedlam_img, 
                                                gt_focal_length, img_w, img_h, self.smpl_model.faces)
            
            # Add loss information as text overlay
            pred_overlay = self.add_loss_text_overlay(pred_overlay, losses, is_prediction=True)
            gt_overlay = self.add_loss_text_overlay(gt_overlay, losses, is_prediction=False)
            
            # Create side-by-side comparison
            comparison_img = np.concatenate([pred_overlay, gt_overlay], axis=1)
            
            # Save comparison
            output_path = self.output_dir / f"{dataset_name}_comparison_{img_idx:06d}.jpg"
            cv2.imwrite(str(output_path), cv2.cvtColor(comparison_img, cv2.COLOR_RGB2BGR))
            
            return True
            
        except Exception as e:
            print(f"Error creating comparison for {img_path}: {e}")
            return False
    
    def calculate_comparison_losses(self, batch, output, gt_smpl_params, converted_gt_params):
        """Calculate losses between predicted and ground truth for comparison."""
        from core.losses import Keypoint3DLoss, VerticesLoss, Keypoint2DLoss, ParameterLoss
        from core.utils.geometry import aa_to_rotmat
        
        # Initialize loss functions
        keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        vertices_loss = VerticesLoss(loss_type='l1')
        keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')
        smpl_parameter_loss = ParameterLoss()
        
        # Get predicted outputs
        pred_smpl_params = output['pred_smpl_params']
        pred_cam = output['pred_cam']
        focal_length = output['focal_length']
        
        # Get predicted mesh
        pred_vertices, pred_joints, pred_cam_trans = self.get_output_mesh(pred_smpl_params, pred_cam, focal_length, batch)
        
        # Get ground truth mesh
        gt_vertices, gt_joints, gt_cam_trans = self.get_ground_truth_mesh(converted_gt_params, batch, gt_smpl_params['trans_cam'])
        
        # Calculate 3D keypoint loss
        kp3d_loss = keypoint_3d_loss(pred_joints, gt_joints)
        
        # Calculate vertices loss
        vert_loss = vertices_loss(pred_vertices, gt_vertices)
        
        # Calculate 2D keypoint loss (projected)
        pred_kp2d = self.project_keypoints(pred_joints, pred_cam_trans, focal_length, batch['img_size'][0])
        gt_kp2d = self.project_keypoints(gt_joints, gt_cam_trans, gt_smpl_params['cam_int'][0, 0], batch['img_size'][0])
        kp2d_loss = keypoint_2d_loss(pred_kp2d, gt_kp2d)
        
        # Calculate SMPL parameter loss
        smpl_loss = smpl_parameter_loss(pred_smpl_params, converted_gt_params)
        
        return {
            'kp3d_loss': kp3d_loss.item(),
            'vertices_loss': vert_loss.item(),
            'kp2d_loss': kp2d_loss.item(),
            'smpl_loss': smpl_loss.item()
        }
    
    def project_keypoints(self, joints, cam_trans, focal_length, img_size):
        """Project 3D keypoints to 2D."""
        img_h, img_w = img_size
        
        # Add camera translation to joints
        joints_cam = joints + cam_trans.unsqueeze(1)
        
        # Project to 2D
        x_2d = (joints_cam[:, :, 0] * focal_length / joints_cam[:, :, 2]) + img_w / 2
        y_2d = (joints_cam[:, :, 1] * focal_length / joints_cam[:, :, 2]) + img_h / 2
        
        return torch.stack([x_2d, y_2d], dim=-1)
    
    def add_loss_text_overlay(self, img, losses, is_prediction=True):
        """Add loss information as text overlay on the image."""
        img_with_text = img.copy()
        
        # Choose text color and position
        text_color = (255, 255, 255)  # White text
        bg_color = (0, 0, 0)  # Black background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Text position
        x_pos = 10
        y_pos = 30
        line_height = 25
        
        # Add title
        title = "PREDICTED" if is_prediction else "GROUND TRUTH"
        cv2.rectangle(img_with_text, (x_pos-5, y_pos-20), (x_pos+200, y_pos+5), bg_color, -1)
        cv2.putText(img_with_text, title, (x_pos, y_pos), font, font_scale, text_color, thickness)
        
        # Add loss values
        if is_prediction:
            y_pos += line_height
            cv2.rectangle(img_with_text, (x_pos-5, y_pos-20), (x_pos+250, y_pos+80), bg_color, -1)
            
            cv2.putText(img_with_text, f"3D KP Loss: {losses['kp3d_loss']:.3f}", 
                       (x_pos, y_pos), font, font_scale, text_color, thickness)
            y_pos += line_height
            
            cv2.putText(img_with_text, f"Vertices Loss: {losses['vertices_loss']:.3f}", 
                       (x_pos, y_pos), font, font_scale, text_color, thickness)
            y_pos += line_height
            
            cv2.putText(img_with_text, f"2D KP Loss: {losses['kp2d_loss']:.3f}", 
                       (x_pos, y_pos), font, font_scale, text_color, thickness)
            y_pos += line_height
            
            cv2.putText(img_with_text, f"SMPL Loss: {losses['smpl_loss']:.3f}", 
                       (x_pos, y_pos), font, font_scale, text_color, thickness)
        
        return img_with_text
    
    def process_dataset_comparison(self, dataset_name: str, max_images: int = None):
        """
        Process all images in a specific dataset for side-by-side comparison.
        """
        print(f"\nProcessing dataset comparison: {dataset_name}")
        
        # Get dataset paths
        img_dir = DATASET_FOLDERS.get(dataset_name)
        if img_dir is None:
            print(f"Dataset {dataset_name} not found in DATASET_FOLDERS")
            return
        
        # Load dataset data
        dataset_files = DATASET_FILES[1]  # Training datasets
        npz_file = dataset_files.get(dataset_name)
        if npz_file is None:
            print(f"Dataset file for {dataset_name} not found")
            return
        
        if not os.path.exists(npz_file):
            print(f"Dataset file {npz_file} does not exist")
            return
        
        # Load dataset
        data = np.load(npz_file, allow_pickle=True)
        img_names = data['imgname']
        centers = data['center']
        scales = data['scale']
        
        # Load ground truth SMPL parameters if available
        gt_smpl_params = None
        if 'pose_cam' in data and 'shape' in data:
            gt_smpl_params = {
                'global_orient': data['pose_cam'][:, :3],
                'body_pose': data['pose_cam'][:, 3:],
                'betas': data['shape'],
                'cam_trans': data['trans_cam'],
                'f': data['cam_int'][:,0,0]
            }
            print(f"Found ground truth SMPL parameters in dataset")
        else:
            print(f"Warning: No ground truth SMPL parameters found in dataset")
            return
        
        print(f"Found {len(img_names)} images in dataset")
        
        # Process images
        success_count = 0
        total_images = len(img_names) if max_images is None else min(max_images, len(img_names))
        
        for idx in tqdm(range(total_images), desc=f"Processing {dataset_name} comparison"):
            img_name = img_names[idx]
            img_path = os.path.join(img_dir, img_name)
            
            if not os.path.exists(img_path):
                print(f"Warning: Image {img_path} does not exist")
                continue
            
            center = centers[idx]
            scale = scales[idx]
  
            # Get ground truth SMPL params for this image
            gt_params = {
                'global_orient': gt_smpl_params['global_orient'][idx:idx+1],
                'body_pose': gt_smpl_params['body_pose'][idx:idx+1],
                'betas': gt_smpl_params['betas'][idx:idx+1],
                'transl': gt_smpl_params['cam_trans'][idx:idx+1],
                'f': gt_smpl_params['f'][idx:idx+1]
            }
            
            # Estimate camera intrinsics
            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                continue
                
            cam_int = self.get_cam_intrinsics(img_cv2)
            
            # Process the image for comparison
            if self.create_side_by_side_comparison(img_path, center, scale, cam_int, gt_params, dataset_name, idx):
                success_count += 1
        
        print(f"Successfully processed {success_count}/{total_images} comparison images from {dataset_name}")
    
    def process_all_comparisons(self, max_images_per_dataset: int = None):
        """
        Process all training datasets for side-by-side comparison.
        """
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
        
        print(f"\nCompleted processing all training dataset comparisons!")
        print(f"Results saved in: {self.output_dir}")

    def calculate_inference_losses(self, batch, output, smpl_params):
        """Calculate losses similar to training step for inference analysis."""
        from core.losses import Keypoint3DLoss, VerticesLoss, Keypoint2DLoss, ParameterLoss
        from core.utils.geometry import aa_to_rotmat
        
        # Initialize loss functions
        keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        vertices_loss = VerticesLoss(loss_type='l1')
        keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')
        smpl_parameter_loss = ParameterLoss()
        
        pred_smpl_params = output['pred_smpl_params']
        pred_keypoints_3d = output['pred_keypoints_3d']
        pred_vertices = output['pred_vertices']
        
        # Get ground truth data
        gt_keypoints_3d = batch['keypoints_3d']
        gt_vertices = batch['gt_vertices']
        gt_smpl_params = smpl_params
        
        # Calculate 3D keypoint loss
        loss_keypoints_3d = keypoint_3d_loss(pred_keypoints_3d, gt_keypoints_3d, pelvis_id=39)
        
        # Calculate vertices loss
        loss_vertices = vertices_loss(pred_vertices, gt_vertices)
        
        # Calculate SMPL parameter losses
        loss_smpl_params = {}
        batch_size = pred_smpl_params['body_pose'].shape[0]
        
        for k, pred in pred_smpl_params.items():
            if k in gt_smpl_params:
                gt = gt_smpl_params[k].view(batch_size, -1)
                if 'beta' not in k:
                    gt = aa_to_rotmat(gt.reshape(-1, 3)).view(batch_size, -1, 3, 3)
                loss_smpl_params[k] = smpl_parameter_loss(pred.reshape(batch_size, -1), gt.reshape(batch_size, -1))
        
        # Calculate 2D keypoint loss if available
        loss_keypoints_2d = None
        if 'pred_keypoints_2d' in output and 'keypoints_2d' in batch:
            loss_keypoints_2d = keypoint_2d_loss(output['pred_keypoints_2d'], batch['keypoints_2d'])
        
        return {
            'loss_keypoints_3d': loss_keypoints_3d.item(),
            'loss_vertices': loss_vertices.item(),
            'loss_smpl_params': {k: v.item() for k, v in loss_smpl_params.items()},
            'loss_keypoints_2d': loss_keypoints_2d.item() if loss_keypoints_2d is not None else None
        }
    
    def overlay_losses_on_image(self, img, losses):
        """Overlay loss values on the image."""
        # Create a copy of the image
        img_with_losses = img.copy()
        
        # Define text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        color = (255, 255, 255)  # White text
        thickness = 2
        
        # Position for text
        y_offset = 30
        line_height = 25
        
        # Add loss values
        cv2.putText(img_with_losses, f"3D KP Loss: {losses['loss_keypoints_3d']:.3f}", 
                   (10, y_offset), font, font_scale, color, thickness)
        
        cv2.putText(img_with_losses, f"Vertices Loss: {losses['loss_vertices']:.3f}", 
                   (10, y_offset + line_height), font, font_scale, color, thickness)
        
        if losses['loss_keypoints_2d'] is not None:
            cv2.putText(img_with_losses, f"2D KP Loss: {losses['loss_keypoints_2d']:.3f}", 
                       (10, y_offset + 2*line_height), font, font_scale, color, thickness)
        
        # Add SMPL parameter losses
        y_pos = y_offset + 3*line_height
        for param_name, loss_val in losses['loss_smpl_params'].items():
            cv2.putText(img_with_losses, f"{param_name}: {loss_val:.3f}", 
                       (10, y_pos), font, font_scale, color, thickness)
            y_pos += line_height
        
        return img_with_losses


def main():
    parser = argparse.ArgumentParser(description='Run inference on training dataset with mesh overlay')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to trained checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for mesh overlays')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Specific dataset to process (if None, processes all)')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to process per dataset')
    parser.add_argument('--comparison', action='store_true',
                       help='Create side-by-side comparison with ground truth')
    
    args = parser.parse_args()
    
    # Validate checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file {args.checkpoint} does not exist")
        return
    
    if args.comparison:
        # Initialize comparison pipeline
        comparison = TrainingDatasetComparison(args.checkpoint, args.output_dir)
        
        # Process datasets for comparison
        if args.dataset:
            comparison.process_dataset_comparison(args.dataset, args.max_images)
        else:
            comparison.process_all_comparisons(args.max_images)
    else:
        # Initialize regular inference pipeline
        inference = TrainingDatasetInference(args.checkpoint, args.output_dir)
        
        # Process datasets
        if args.dataset:
            inference.process_dataset(args.dataset, args.max_images)
        else:
            inference.process_all_training_datasets(args.max_images)


if __name__ == "__main__":
    main()
