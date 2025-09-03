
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
DEBUG_FOLDER = '/home/mkocabas/projects/our-camerahmr/logs/camhmr_output/bedlam_prep_debug_images_generated'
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
        # 1) read full-res image
        img = cv2.imread(item['imgname'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            return None
        img = self._maybe_rotate(img)  
        img_rgb = img[:, :, ::-1].copy()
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
        import ipdb; ipdb.set_trace()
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
        # 5) render
        renderer = Renderer(focal_length=fx, img_w=w, img_h=h, faces=self.smplx_faces)
        vis_rgb = renderer.render_front_view(
            verts_cam.detach().cpu().numpy(),
            bg_img_rgb=img_rgb
        )

        # 6) save and also attach to item
        out_path = os.path.join(DEBUG_FOLDER, f"{tag}_{os.path.basename(item['imgname'])}")
        cv2.imwrite(out_path, vis_rgb[:, :, ::-1])
        item['mesh_vis_full'] = vis_rgb[:, :, ::-1]
        item['mesh_vis_full_path'] = out_path
        return out_path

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
        import ipdb;ipdb.set_trace()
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
        
       