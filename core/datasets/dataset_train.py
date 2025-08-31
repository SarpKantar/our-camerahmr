
import os
import cv2
import torch
import copy
import numpy as np
from torch.utils.data import Dataset
from ..utils.pylogger import get_pylogger
from ..configs import DATASET_FOLDERS, DATASET_FILES
from ..constants import FLIP_KEYPOINT_PERMUTATION, NUM_JOINTS, NUM_BETAS, NUM_PARAMS_SMPL
from .utils import expand_to_aspect_ratio, get_example, resize_image
from torchvision.transforms import Normalize

import smplx
from ..constants import NUM_PARAMS_SMPLX, SMPLX2SMPL, SMPLX_MODEL_DIR, SMPL_MODEL_DIR
from .smpl_family.renderer_pyrd import Renderer

log = get_pylogger(__name__)

DEBUG = True
DEBUG_FOLDER = '/home/mkocabas/projects/our-camerahmr/logs/camhmr_output/bedlam_prep_debug_images'
os.makedirs(DEBUG_FOLDER, exist_ok=True)

class DatasetTrain(Dataset):
    def __init__(self, cfg, dataset, is_train=True):
        super(DatasetTrain, self).__init__()

        self.dataset = dataset
        self.is_train = is_train
        self.cfg = cfg
        self.IMG_SIZE = cfg.MODEL.IMAGE_SIZE
        self.BBOX_SHAPE = cfg.MODEL.get('BBOX_SHAPE', None)
        self.MEAN = 255. * np.array(cfg.MODEL.IMAGE_MEAN)
        self.STD = 255. * np.array(cfg.MODEL.IMAGE_STD)
        self.normalize_img = Normalize(mean=cfg.MODEL.IMAGE_MEAN,
                                    std=cfg.MODEL.IMAGE_STD)
        self.use_skimage_antialias = cfg.DATASETS.get('USE_SKIMAGE_ANTIALIAS', False)
        self.border_mode = {
            'constant': cv2.BORDER_CONSTANT,
            'replicate': cv2.BORDER_REPLICATE,
        }[cfg.DATASETS.get('BORDER_MODE', 'constant')]

        self.img_dir = DATASET_FOLDERS[dataset] 
        self.data = np.load(DATASET_FILES[is_train][dataset], allow_pickle=True)
        self.rotate_flag = 'closeup' in DATASET_FILES[is_train][dataset] 
        self.imgname = self.data['imgnames']
        self.scale = self.data['scales']
        self.center = self.data['centers']
        if 'poses_cam' in self.data:
            self.body_pose = self.data['poses_cam'][:, :NUM_PARAMS_SMPL*3].astype(np.float) #Change 24 
        elif 'pose' in self.data:
            self.body_pose = self.data['pose'][:, :NUM_PARAMS_SMPL*3].astype(np.float) #Change 24 
        else:
            self.body_pose = np.zeros((len(self.imgname), NUM_PARAMS_SMPL*3), dtype=np.float32)  

        if self.body_pose.shape[1] == NUM_PARAMS_SMPL:
            self.body_pose = self.body_pose.reshape(-1,NUM_PARAMS_SMPL*3)      
        self.betas = self.data['betas'].astype(np.float)[:,:NUM_BETAS] 
        self.cam_int = self.data['cam_int']
        self.keypoints = self.data['gtkps'][:,:NUM_JOINTS]
        self.length = self.scale.shape[0]
        if 'cam_ext' in self.data:
            self.cam_ext = self.data['cam_ext']
        else:
            self.cam_ext = np.zeros((self.imgname.shape[0], 4, 4))

        #Only for BEDLAM and AGORA
        if 'trans_cam' in self.data:
            self.trans_cam = self.data['trans_cam']
        else:
            self.trans_cam = np.zeros((self.imgname.shape[0],3))
            
        self.smplx_gt_neutral = smplx.SMPLX(SMPLX_MODEL_DIR,
                                    gender='neutral')
        self.smplx_faces = np.asarray(getattr(self.smplx_gt_neutral, "faces", None))

        
        log.info(f'Loaded {self.dataset} dataset, num samples {self.length}')

    def __getitem__(self, index):
        item = {}
        scale = self.scale[index].copy()
        center = self.center[index].copy()
        keypoints_2d = self.keypoints[index].copy()
        orig_keypoints_2d = self.keypoints[index].copy()
        center_x = center[0]
        center_y = center[1]
        bbox_size = expand_to_aspect_ratio(scale*200, target_aspect_ratio=self.BBOX_SHAPE).max()
        if bbox_size < 1:
            #Todo raise proper error
            breakpoint()

        augm_config = copy.deepcopy(self.cfg.DATASETS.CONFIG)
        imgname = os.path.join(self.img_dir, self.imgname[index])
        cv_img = cv2.imread(imgname, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        cv_img = cv_img[:, :, ::-1]
        aspect_ratio, img_full_resized = resize_image(cv_img, 256)
        img_full_resized = np.transpose(img_full_resized.astype('float32'),
                        (2, 0, 1))/255.0
        item['img_full_resized'] = self.normalize_img(torch.from_numpy(img_full_resized).float())

        item['pose'] = self.body_pose[index]
        item['betas'] = self.betas[index]

        smpl_params = {'global_orient': self.body_pose[index][:3].astype(np.float32),
                    'body_pose': self.body_pose[index][3:].astype(np.float32),
                    'betas': self.betas[index].astype(np.float32)
                    }
        item['smpl_params'] = smpl_params
        item['translation'] = self.cam_ext[index][:, 3]
        if 'trans_cam' in self.data.files:
            item['translation'][:3] += self.trans_cam[index]
            
        #debug image
        if DEBUG: 
            def get_dbg_img_path(image_path, type):
                dbg_img_path = os.path.join(
                    DEBUG_FOLDER,
                    image_path.split('/')[-4],           # scene bucket
                    f'{type}_' + image_path.split('/')[-1]
                )
                os.makedirs(os.path.dirname(dbg_img_path), exist_ok=True)
                base_path, ext = os.path.splitext(dbg_img_path)
                counter = 1
                while os.path.exists(dbg_img_path):
                    dbg_img_path = f"{base_path}_{counter}{ext}"
                    counter += 1
                return dbg_img_path

            def visualize(image_path, verts, focal_length, smpl_faces):
                img = cv2.imread(image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if img is None:
                    return  # silently skip missing files
                if self.rotate_flag:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

                h, w = img.shape[:2]
                renderer = Renderer(
                    focal_length=float(focal_length),
                    img_w=int(w),
                    img_h=int(h),
                    faces=smpl_faces
                )

                # verts: torch.Tensor (V,3) -> (1,V,3) numpy
                v = verts
                if v.ndim == 2:
                    v = v.unsqueeze(0)
                v_np = v.detach().cpu().numpy()

                front_view = renderer.render_front_view(
                    v_np,
                    bg_img_rgb=img[:, :, ::-1].copy()   # BGR->RGB
                )
                dbg_img_path = get_dbg_img_path(image_path, 'full3d')
                cv2.imwrite(dbg_img_path, front_view[:, :, ::-1])  # RGB->BGR

            # ---- Build SMPL-X verts for this item ----
            model = self.smplx_gt_neutral
            import ipdb; ipdb.set_trace()
            go = torch.from_numpy(item['smpl_params']['global_orient']).float().unsqueeze(0)  # (1,3)
            bp = torch.from_numpy(item['smpl_params']['body_pose']).float().unsqueeze(0)      # (1, 63 for SMPL, 63+hands if present)
            bet = torch.from_numpy(item['smpl_params']['betas']).float().unsqueeze(0)         # (1,B)

            # Optional translation: item['translation'] is 4 elements (cam_ext[:,3]); use first 3
            transl = None
            if isinstance(item.get('translation', None), np.ndarray) and item['translation'].shape[0] >= 3:
                transl = torch.from_numpy(item['translation'][:3]).float().unsqueeze(0)

            # Forward SMPL-X
            if transl is not None:
                smplx_out = model(global_orient=go, body_pose=bp, betas=bet, transl=transl)
            else:
                smplx_out = model(global_orient=go, body_pose=bp, betas=bet)

            verts = smplx_out.vertices[0]  # (V,3) torch

            # Intrinsics -> focal length
            K = np.asarray(self.cam_int[index]).astype(np.float32)
            focal_length = float(K[0, 0])

            # Faces to match verts (SMPL-X)
            faces = self.smplx_faces
            if faces is None:
                # If faces aren’t available for some reason, skip rendering safely
                faces = np.zeros((0, 3), dtype=np.int32)

            # Call visualize
            visualize(
                image_path=imgname,
                verts=verts,
                focal_length=focal_length,
                smpl_faces=faces
            )
            
        
        img_patch_rgba = None
        img_patch_cv = None
        img_patch_rgba, \
        img_patch_cv,\
        keypoints_2d, \
        img_size, cx, cy, bbox_w, bbox_h, trans, scale_aug = get_example(imgname,
                                      center_x, center_y,
                                      bbox_size, bbox_size,
                                      keypoints_2d,
                                      FLIP_KEYPOINT_PERMUTATION,
                                      self.IMG_SIZE, self.IMG_SIZE,
                                      self.MEAN, self.STD, self.is_train, augm_config,
                                      is_bgr=True, return_trans=True,
                                      use_skimage_antialias=self.use_skimage_antialias,
                                      border_mode=self.border_mode,
                                      dataset=self.dataset
                                      )
        new_center = np.array([cx, cy])
        img_patch = img_patch_rgba[:3,:,:]
        item['cam_int'] = np.array(self.cam_int[index]).astype(np.float32)
        item['img_disp'] = img_patch_cv
        item['img'] = img_patch
        item['keypoints_2d'] = keypoints_2d.astype(np.float32)
        item['orig_keypoints_2d'] = orig_keypoints_2d
        item['box_center'] = new_center
        item['box_size'] = bbox_w * scale_aug
        item['img_size'] = 1.0 * img_size.copy()
        item['_scale'] = scale
        item['_trans'] = trans
        item['imgname'] = imgname
        item['dataset'] = self.dataset
        return item

    def __len__(self):
        return int(len(self.imgname))
        
       