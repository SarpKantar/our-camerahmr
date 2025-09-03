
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

import re 

log = get_pylogger(__name__)

DEBUG = True
DEBUG_FOLDER = '/home/mkocabas/projects/our-camerahmr/logs/camhmr_output/bedlam_prep_debug_images_generated_compare'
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
            self.body_pose = self.data['poses_cam'][:, :NUM_PARAMS_SMPL*3].astype(np.float)
        elif 'pose' in self.data:
            self.body_pose = self.data['pose'][:, :NUM_PARAMS_SMPL*3].astype(np.float) 
        else:
            self.body_pose = np.zeros((len(self.imgname), NUM_PARAMS_SMPL*3), dtype=np.float32)  

        if self.body_pose.shape[1] == NUM_PARAMS_SMPL:
            self.body_pose = self.body_pose.reshape(-1,NUM_PARAMS_SMPL*3)      
        self.betas = self.data['betas'].astype(np.float)[:,:NUM_BETAS] 
        self.shapes = self.data['betas'].astype(np.float)[:,:11] 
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
        
        self.smplx = smplx.create(
            SMPLX_MODEL_DIR,
            model_type='smplx',   # SMPL (72D) since you slice to NUM_PARAMS_SMPL*3
            gender='neutral',
            ext='npz',
            num_betas=NUM_BETAS,
            flat_hand_mean=True,
            use_pca=False
        ).eval()
        self.smplx_faces = self.smplx.faces

        log.info(f'Loaded {self.dataset} dataset, num samples {self.length}')
    
    def _maybe_rotate(self, img_bgr):
        if self.rotate_flag:
            return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
        return img_bgr

    @torch.no_grad()
    def _render_mesh_on_full_image(self, item, tag='train'):

        # --- read original ---
        img = cv2.imread(item['imgname'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise FileNotFoundError(f"Could not read: {item['imgname']}")
        img_rgb = img[:, :, ::-1].copy()

        # --- map to 30fps path and read ---
        def remap_bedlam_path(path: str) -> str:
            new = path.replace("/BEDLAM_generated/", "/BEDLAM_30fps/", 1)
            if not re.search(r"/BEDLAM_30fps/[^/]+/png/", new):
                new = re.sub(r"(/BEDLAM_30fps/[^/]+/)", r"\1png/", new, count=1)
            return new

        path_30 = remap_bedlam_path(item['imgname'])
        img_30 = cv2.imread(path_30, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img_30 is None:
            raise FileNotFoundError(f"Could not read 30fps image: {path_30}")
        img_30 = self._maybe_rotate(img_30)
        img_rgb_30 = img_30[:, :, ::-1].copy()

        # --- SMPL forward ---
        K = item['cam_int'].astype(np.float32)  # (3,3)
        go   = torch.from_numpy(item['smpl_params']['global_orient']).float().view(1, 3)
        body = torch.from_numpy(item['smpl_params']['body_pose']).float().view(1, (NUM_PARAMS_SMPL-3)*3)
        bet  = torch.from_numpy(item['smpl_params']['betas']).float().view(1, -1)
        c_tr = torch.from_numpy(item['translation'][:3]).float().view(1, 3)

        out = self.smplx(global_orient=go, body_pose=body, betas=bet, transl=c_tr)
        verts = out.vertices[0]  # (V,3)

        # camera-space translation
        t = torch.from_numpy(item['translation_visual'][:3]).float().view(1, 3)
        verts_cam = verts + t  # (V,3)

        # --- projection ---
        def project(points, cam_int):
            cam_int = torch.as_tensor(cam_int, dtype=torch.float32)
            if cam_int.ndim == 2: cam_int = cam_int.unsqueeze(0)     # (1,3,3)
            if points.ndim == 2: points = points.unsqueeze(0)        # (1,N,3)
            norm = points / points[..., -1:].clamp_min(1e-8)         # [x/z,y/z,1]
            pix = torch.einsum('bij,bkj->bki', cam_int, norm.float())# (1,N,3)
            return pix[0].detach().cpu().numpy()                     # (N,3)

        p2d = project(verts_cam, K)  # (N,3), homogeneous pixels

        # --- helpers ---
        def _to_hwc_uint8(img):
            if isinstance(img, torch.Tensor): img = img.detach().cpu().numpy()
            img = np.array(img)
            if img.ndim == 3 and img.shape[0] in (1,3) and img.shape[0] < img.shape[-1]:
                img = np.transpose(img, (1,2,0))  # CHW->HWC
            if img.dtype != np.uint8:
                mx = float(img.max()) if img.size else 1.0
                img = (img * 255.0 if mx <= 1.0 else img).clip(0,255).astype(np.uint8)
            return img

        def _pts_to_pixels(pts, w, h):
            if isinstance(pts, torch.Tensor): pts = pts.detach().cpu().numpy()
            pts = np.squeeze(np.array(pts))
            if pts.ndim != 2 or pts.shape[-1] not in (2,3):
                raise ValueError(f"p2d expected [N,2] or [N,3], got {pts.shape}")
            if pts.shape[-1] == 3:
                z = np.maximum(pts[:,2:3], 1e-8)
                pts = pts[:,:2] / z
            if np.all(pts >= 0) and np.all(pts <= 1.1):
                pts = pts * np.array([w, h])[None, :]
            return np.round(pts).astype(int)

        def _draw_points(img_rgb, pts, color=(0,255,0), radius=2, thickness=-1, alpha=None):
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            canvas = bgr.copy()
            for (x, y) in pts:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(canvas, (int(x), int(y)), radius, color, thickness, lineType=cv2.LINE_AA)
            if alpha is not None:
                canvas = cv2.addWeighted(canvas, alpha, bgr, 1 - alpha, 0)
            return canvas  # BGR

        def save_side_by_side(img_left_rgb, img_right_rgb, pts, out_path, sep_px=8):
            im1 = _to_hwc_uint8(img_left_rgb)
            im2 = _to_hwc_uint8(img_right_rgb)

            pts1 = _pts_to_pixels(pts, im1.shape[1], im1.shape[0])
            pts2 = _pts_to_pixels(pts, im2.shape[1], im2.shape[0])

            canv1 = _draw_points(im1, pts1)
            canv2 = _draw_points(im2, pts2)

            # match heights
            if canv1.shape[0] != canv2.shape[0]:
                new_w2 = int(canv2.shape[1] * (canv1.shape[0] / canv2.shape[0]))
                canv2 = cv2.resize(canv2, (new_w2, canv1.shape[0]), interpolation=cv2.INTER_AREA)

            # concat
            if sep_px > 0:
                sep = np.full((canv1.shape[0], sep_px, 3), 32, dtype=np.uint8)
                out = np.hstack([canv1, sep, canv2])
            else:
                out = np.hstack([canv1, canv2])

            # ensure path & write
            d = os.path.dirname(out_path)
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
            ok = cv2.imwrite(out_path, out)
            if not ok:
                raise IOError(f"cv2.imwrite failed for: {out_path}")
            # quick read-back to verify file is readable (helps catch NFS/permission issues)
            chk = cv2.imread(out_path)
            if chk is None:
                raise IOError(f"Saved file is not readable: {out_path}")

        # --- save combined ---
        combined = os.path.join(DEBUG_FOLDER, f"2d_side_by_side_{tag}_{os.path.basename(item['imgname'])}")
        save_side_by_side(img_rgb, img_rgb_30, p2d, combined, sep_px=8)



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
                    'body_pose': self.body_pose[index][3:66].astype(np.float32),
                    'betas': self.betas[index].astype(np.float32),
                    }
        item['smpl_params'] = smpl_params
        #item['translation'] = self.cam_ext[index][:, 3]
        # cam_ext, cam_trans, vertices + trans
        item['translation_visual'] = self.cam_ext[index][:, 3]
        if 'trans_cam' in self.data.files:
            #c_trans, trans_cam, smplx parameter
            item['translation'] = self.trans_cam[index]
        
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
        #debug image
        if DEBUG:
            self._render_mesh_on_full_image(item, tag='train')
        return item

    def __len__(self):
        return int(len(self.imgname))
        
       