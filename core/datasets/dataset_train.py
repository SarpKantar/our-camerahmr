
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
from .smpl_family.smpl_wrapper import smplx_44_joints
import re 

log = get_pylogger(__name__)

DEBUG = False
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
        # 1) read full-res image
        img = cv2.imread(item['imgname'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            return None
        #img = self._maybe_rotate(img)  
        img_rgb = img[:, :, ::-1].copy()
        
        def remap_bedlam_path(path: str) -> str:
            # 1) replace dataset bucket
            new = path.replace("/BEDLAM_generated/", "/BEDLAM_30fps/", 1)

            # 2) insert /png/ after the scene folder (right after .../BEDLAM_30fps/<scene>/)
            # do it only if not already present
            if not re.search(r"/BEDLAM_30fps/[^/]+/png/", new):
                new = re.sub(r"(/BEDLAM_30fps/[^/]+/)", r"\1png/", new, count=1)
            return new
        
        img_30fps = cv2.imread(remap_bedlam_path(item['imgname']), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img_30fps is None:
            return None
        img_30fps = self._maybe_rotate(img_30fps)  
        img_rgb_30fps = img_30fps[:, :, ::-1].copy()

        h, w = img_rgb.shape[:2]
  
        # 2) intrinsics from file (original image frame)
        K = item['cam_int'].astype(np.float32)
        fx = float(K[0, 0]) 

        # 3) SMPL forward
        go = torch.from_numpy(item['smpl_params']['global_orient']).float().view(1, 3)
        body = torch.from_numpy(item['smpl_params']['body_pose']).float().view(1, (NUM_PARAMS_SMPL - 3) * 3)
        bet = torch.from_numpy(item['smpl_params']['betas']).float().view(1, -1)
        #c_trans, trans_cam, smplx parameter
        c_trans = torch.from_numpy(item['translation'][:3]).float().view(1, 3)
        out = self.smplx(global_orient=go, body_pose=body, betas=bet, transl=c_trans)  
        verts = out.vertices[0]  
        
        # 4) camera-space translation 
        # cam_ext, cam_trans, vertices + trans
        t = torch.from_numpy(item['translation_visual'][:3]).float().view(1, 3)
        verts_cam = verts + t
        
        def project(points, cam_int):
            # points = points + cam_trans.unsqueeze(1)
            cam_int = torch.tensor(cam_int).float()

            projected_points = points / points[...,-1].unsqueeze(-1)
            projected_points = torch.einsum('bij, bkj->bki', cam_int, projected_points.float())

            return projected_points.detach().cpu().numpy()
        
        def visualize_2d(img_rgb, joints2d):
            from matplotlib import pyplot as plt

            img = img_rgb
            
            img = img[:, :, ::-1]
            fig = plt.figure(dpi=300)
            ax = fig.add_subplot(111)
            ax.imshow(img)
            for i in range(len(joints2d)):
                ax.scatter(joints2d[i, 0], joints2d[i, 1], s=0.2)
            plt.axis('off')
            return plt
        '''
        p2d = project(verts_cam[None], K[None])
        plt = visualize_2d(img_rgb, p2d)
        out_path = os.path.join(DEBUG_FOLDER, f"2d_{tag}_{os.path.basename(item['imgname'])}")
        plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        '''
        #opencv saving 
        #40-50 photos
        
        def _to_hwc_uint8(img):
            try:
                if isinstance(img, torch.Tensor):
                    img = img.detach().cpu().numpy()
            except Exception:
                pass
            img = np.array(img)
            if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[0] < img.shape[-1]:
                img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
            if img.dtype != np.uint8:
                img = (img * 255.0 if img.max() <= 1.0 else img).clip(0, 255).astype(np.uint8)
            return img

        def _pts_to_pixels(pts, w, h):
            try:
                if isinstance(pts, torch.Tensor):
                    pts = pts.detach().cpu().numpy()
            except Exception:
                pass
            pts = np.array(pts)
            pts = np.squeeze(pts)  # [N,2] or [N,3]
            if pts.ndim != 2 or pts.shape[-1] not in (2, 3):
                raise ValueError(f"p2d expected [N,2] or [N,3], got shape {pts.shape}")
            if pts.shape[-1] == 3:
                z = np.maximum(pts[:, 2:3], 1e-8)
                pts = pts[:, :2] / z
            # If appears normalized, scale to pixels
            if np.all(pts >= 0) and np.all(pts <= 1.1):
                pts = pts * np.array([w, h])[None, :]
            return np.round(pts).astype(int)

        def _draw_points(img_rgb, pts_pixels, color=(0,255,0), radius=2, thickness=-1, alpha=None, label=None):
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            canvas = bgr.copy()
            for (x, y) in pts_pixels:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(canvas, (x, y), radius, color, thickness, lineType=cv2.LINE_AA)
            if alpha is not None:
                canvas = cv2.addWeighted(canvas, alpha, bgr, 1 - alpha, 0)
            if label:
                cv2.rectangle(canvas, (8, 8), (8 + 140, 8 + 28), (0,0,0), -1)
                cv2.putText(canvas, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
            return canvas  # BGR

        def visualize_2d_cv_side_by_side(
            img_rgb, img_rgb_30fps, p2d, combined_path, *,
            color=(0, 255, 0), radius=2, thickness=-1, alpha=None,
            labels=None, sep_px=8
        ):
            """
            Draw points on both images and save a single side-by-side image.
            - img_rgb, img_rgb_30fps: HxWx3 RGB (np/torch) or CHW tensors
            - p2d: Nx2 (pixels or [0,1]) or Nx3 (homogeneous), or [1,N,2/3]
            - combined_path: output path for the concatenated image
            """
            # Normalize & prepare
            im1 = _to_hwc_uint8(img_rgb)
            im2 = _to_hwc_uint8(img_rgb_30fps)
            h1, w1 = im1.shape[:2]
            h2, w2 = im2.shape[:2]

            # Points per image (handles normalized coords per-image size)
            pts1 = _pts_to_pixels(p2d, w1, h1)
            pts2 = _pts_to_pixels(p2d, w2, h2)

            # Draw overlays (returns BGR)
            canv1 = _draw_points(im1, pts1, color=color, radius=radius, thickness=thickness, alpha=alpha, label=labels[0] if labels else None)
            canv2 = _draw_points(im2, pts2, color=color, radius=radius, thickness=thickness, alpha=alpha, label=labels[1] if labels else None)

            # Match heights for clean hconcat
            if h1 != h2:
                new_w2 = int(w2 * (h1 / h2))
                canv2 = cv2.resize(canv2, (new_w2, h1), interpolation=cv2.INTER_AREA)

            # Optional separator
            if sep_px > 0:
                sep = np.full((canv1.shape[0], sep_px, 3), 32, dtype=np.uint8)
                out = np.hstack([canv1, sep, canv2])
            else:
                out = np.hstack([canv1, canv2])

            os.makedirs(os.path.dirname(combined_path), exist_ok=True)
            cv2.imwrite(combined_path, out)
        
        p2d = project(verts_cam[None], K[None])
        combined = os.path.join(DEBUG_FOLDER, f"2d_side_by_side_{tag}_{os.path.basename(item['imgname'])}")
        visualize_2d_cv_side_by_side(img_rgb, img_rgb_30fps, p2d, combined)

    def __getitem__(self, index):
        item = {}
        scale = self.scale[index].copy()
        center = self.center[index].copy()
        
       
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
        
        
        def project(points, cam_trans, cam_int):
            points = points + cam_trans.unsqueeze(1)
            cam_int = torch.tensor(cam_int).float()

            projected_points = points / points[...,-1].unsqueeze(-1)
            projected_points = torch.einsum('bij, bkj->bki', cam_int, projected_points.float())

            return projected_points.detach().cpu().numpy()
        
        # 2) intrinsics from file (original image frame)
        K = np.array(self.cam_int[index]).astype(np.float32)

        # 3) SMPL forward
        go = torch.from_numpy(item['smpl_params']['global_orient']).float().view(1, 3)
        body = torch.from_numpy(item['smpl_params']['body_pose']).float().view(1, (NUM_PARAMS_SMPL - 3) * 3)
        bet = torch.from_numpy(item['smpl_params']['betas']).float().view(1, -1)
        #c_trans, trans_cam, smplx parameter
        c_trans = torch.from_numpy(item['translation'][:3]).float().view(1, 3)
        out = self.smplx(global_orient=go, body_pose=body, betas=bet, transl=c_trans)  
        joints3d = out.joints[0]  
        translation = torch.from_numpy(item['translation_visual']).float().squeeze()
        #kpts2d =  project(joints3d, translation, K)

        from smplx.lbs import vertices2joints as v2j

        # Keep MCP + TIP per finger in MANO order (thumb→pinky)
        MANO_KEEP_10 = [1, 4,  5, 8,  9,12,  13,16,  17,20]

        @torch.no_grad()
        def smplx_get_44_joints(
            out,
            smplx2smpl_path,                   # e.g. ".../smplx2smpl_joints.npy" (24 x 10475)
            smplx_model_dir,                   # dir containing J_regressor_mano_LEFT/RIGHT.npy
            t_cam=None,                        # optional [1,3] or [B,3] camera-space shift
            pose2rot=True
        ):
            """
            Returns joints_44 as [B,44,3] in the same space as verts (+ t_cam if provided).
            """
        
            verts = out.vertices
            B, V, _ = verts.shape
            device = verts.device
            dtype  = verts.dtype

            # --- body 24 from SMPL regressor on SMPL-X verts ---
            J_body = torch.tensor(np.load(smplx2smpl_path), dtype=torch.float32, device=device)[:24]  # [24, V]
            assert J_body.shape == (24, V), f"Expected {24}x{V}, got {J_body.shape}"
            body24 = v2j(J_body, verts)  # [B,24,3]

            # --- hands: MANO regressors (21 joints per hand) ---
            jl = os.path.join(smplx_model_dir, "J_regressor_mano_LEFT.npy")
            jr = os.path.join(smplx_model_dir, "J_regressor_mano_RIGHT.npy")
            if not (os.path.isfile(jl) and os.path.isfile(jr)):
                raise FileNotFoundError(f"Missing MANO regressors:\n  {jl}\n  {jr}")

            J_L = torch.tensor(np.load(jl), dtype=torch.float32, device=device)  # [21, V]
            J_R = torch.tensor(np.load(jr), dtype=torch.float32, device=device)  # [21, V]
            assert J_L.shape == (21, V) and J_R.shape == (21, V)

            l21 = v2j(J_L, verts)  # [B,21,3]
            r21 = v2j(J_R, verts)  # [B,21,3]
            l10 = l21[:, MANO_KEEP_10, :]     # [B,10,3]
            r10 = r21[:, MANO_KEEP_10, :]     # [B,10,3]

            joints44 = torch.cat([body24, l10, r10], dim=1)  # [B,44,3]

            if t_cam is not None:
                t_cam = torch.as_tensor(t_cam, dtype=dtype, device=device)  # [1,3] or [B,3]
                if t_cam.ndim == 2: t_cam = t_cam[:, None, :]               # -> [B,1,3]
                joints44 = joints44 + t_cam

            return joints44
        
        joints44_cam = smplx_get_44_joints(
            out,
            smplx2smpl_path='/lustre/home/mkocabas/projects/our-camerahmr/core/datasets/smpl_family/smplx2smpl_joints.npy',
            smplx_model_dir=SMPLX_MODEL_DIR,
            t_cam=torch.from_numpy(item['translation_visual'][:3]).float().view(1, 3).to('cpu') ,       # omit if you don't want the extra shift
            pose2rot=True      # True if go/body are axis-angle
        )  # [1,44,3]
        import ipdb; ipdb.set_trace()
        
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
        item['keypoints_2d'] = joints44_cam
        item['orig_keypoints_2d'] =joints44_cam.copy()
        item['box_center'] = new_center
        item['box_size'] = bbox_w * scale_aug
        item['img_size'] = 1.0 * img_size.copy()
        item['_scale'] = scale
        item['_trans'] = trans
        item['imgname'] = imgname
        item['dataset'] = self.dataset
        
        #debug imag
        if DEBUG:
            self._render_mesh_on_full_image(item, tag='train')
        return item

    def __len__(self):
        return int(len(self.imgname))
        
       