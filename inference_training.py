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
                           dataset_name: str, img_idx: int) -> bool:
        """
        Process a single image and generate mesh overlay.
        
        Args:
            img_path: Path to the image
            center: Bounding box center
            scale: Bounding box scale
            cam_int: Camera intrinsics
            dataset_name: Name of the dataset
            img_idx: Index of the image
            
        Returns:
            bool: True if successful, False otherwise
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

                # Render overlay using the original CameraHMR approach
                img_h, img_w = batch['img_size'][0]
                focal_length = (focal_length_[0], focal_length_[0])
                pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
                
                # Use the original CameraHMR rendering function
                from core.utils.renderer_cam import render_overlay_image
                
                # Convert image to float32 and normalize to [0,1] if needed
                img_for_render = img_cv2.copy().astype(np.float32)
                if np.max(img_for_render) > 1.0:
                    img_for_render = img_for_render / 255.0
                
                # Use the original render function with proper parameters
                front_view = render_overlay_image(
                    image=img_for_render,
                    camera_translation=output_cam_trans[0].cpu().numpy(),
                    vertices=pred_vertices_array[0],
                    camera_rotation=None,  # No rotation needed for front view
                    focal_length=focal_length,
                    camera_center=(img_w/2, img_h/2),
                    mesh_color='pinkish',  # Good visible color from the original
                    alpha=1.0,
                    faces=self.smpl_model.faces,
                    sideview_angle=0,
                    mesh_filename=None,
                    add_ground_plane=False,
                    correct_ori=True,
                )
                
                # Convert back to uint8 for saving
                if np.max(front_view) <= 1.0:
                    front_view = (front_view * 255).astype(np.uint8)
                else:
                    front_view = front_view.astype(np.uint8)
                
                cv2.imwrite(overlay_fname, front_view)

                return True
                
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            return False
    
    def process_dataset(self, dataset_name: str, max_images: int = None):
        """
        Process all images in a specific dataset.
        
        Args:
            dataset_name: Name of the dataset to process
            max_images: Maximum number of images to process (None for all)
        """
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
            
            # Estimate camera intrinsics
            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                continue
                
            cam_int = self.get_cam_intrinsics(img_cv2)
            
            # Process the image
            if self.process_single_image(img_path, center, scale, cam_int, dataset_name, idx):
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
    
    args = parser.parse_args()
    
    # Validate checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file {args.checkpoint} does not exist")
        return
    
    # Initialize inference pipeline
    inference = TrainingDatasetInference(args.checkpoint, args.output_dir)
    
    # Process datasets
    if args.dataset:
        inference.process_dataset(args.dataset, args.max_images)
    else:
        inference.process_all_training_datasets(args.max_images)


if __name__ == "__main__":
    main()
