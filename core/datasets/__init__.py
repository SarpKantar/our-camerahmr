from typing import Optional

import torch
import pytorch_lightning as pl
from yacs.config import CfgNode
from .dataset_train import DatasetTrain
from .dataset_val import DatasetVal
from .overlay import save_overlays 

class DataModule(pl.LightningDataModule):

    def __init__(self, cfg: CfgNode, dataset_cfg: CfgNode) -> None:

        super().__init__()
        self.cfg = cfg
        self.dataset_cfg = dataset_cfg
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.mocap_dataset = None

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = self.train_dataset_prepare()
        self.val_dataset = self.val_dataset_prepare()
        self._maybe_save_overlays_once()
        
    @rank_zero_only
    def _maybe_save_overlays_once(self):
        #test
        """Optionally dump a few overlays at startup to sanity-check the data."""
        if self.train_dataset is None:
            return
        try:
            num = 20
            mode = "patch"
            out_dir = "logs/debug_overlays/" + self.cfg.exp_name
            # Works with DatasetTrain or ConcatDataset transparently
            save_overlays(self.train_dataset, out_dir=out_dir, num=num, mode=mode, seed=0)
        except Exception as e:
            # don't crash training if debug overlay fails
            print(f"[OVERLAY WARN] Could not save overlays: {e}")

    def train_dataset_prepare(self):
        if self.cfg.DATASETS.DATASETS_AND_RATIOS:
            dataset_names = self.cfg.DATASETS.DATASETS_AND_RATIOS.split('_')
            dataset_list = [DatasetTrain(self.cfg, ds) for ds in dataset_names]
            train_ds = torch.utils.data.ConcatDataset(dataset_list)
            return train_ds
        else:
            return None

    def val_dataset_prepare(self):
        dataset_names = self.cfg.DATASETS.VAL_DATASETS.split('_')
        dataset_list = [DatasetVal(self.cfg, ds, is_train=False) for ds in dataset_names]
        return dataset_list

    def train_dataloader(self):
        train_dataloader = torch.utils.data.DataLoader(self.train_dataset, self.cfg.TRAIN.BATCH_SIZE, drop_last=True, shuffle=True, num_workers=self.cfg.GENERAL.NUM_WORKERS, prefetch_factor=self.cfg.GENERAL.PREFETCH_FACTOR)
        return {'img': train_dataloader}

    def val_dataloader(self):
        val_dataloaders = []
        for val_ds in self.val_dataset:
            val_dataloaders.append(torch.utils.data.DataLoader(val_ds, self.cfg.TRAIN.BATCH_SIZE, drop_last=True, num_workers=self.cfg.GENERAL.NUM_WORKERS))
        return val_dataloaders

    def test_dataloader(self):
        val_dataloaders = []
        for val_ds in self.val_dataset:
            val_dataloaders.append(torch.utils.data.DataLoader(val_ds, self.cfg.TRAIN.BATCH_SIZE, drop_last=True, num_workers=self.cfg.GENERAL.NUM_WORKERS))
        return val_dataloaders
