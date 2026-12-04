"""COCO-20i episodic dataset."""
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from data.augmentations import SupportAugmentations


class DatasetCOCO(Dataset, SupportAugmentations):
    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize, debug):
        self.split = 'val' if split in ('val', 'test') else 'trn'
        self.fold = fold
        self.nfolds = 4
        self.nclass = 80
        self.benchmark = 'coco'
        self.shot = shot
        self.base_path = Path(datapath) / 'COCO2014'
        self.transform = transform
        self.use_original_imgsize = use_original_imgsize
        self.class_ids = self.build_class_ids()
        self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.img_metadata = self.build_img_metadata()

    def __len__(self):
        return len(self.img_metadata) if self.split == 'trn' else 1000

    def build_class_ids(self):
        validation_classes = list(range(self.fold, self.nclass, self.nfolds))
        if self.split == 'trn':
            return [class_id for class_id in range(self.nclass) if class_id not in validation_classes]
        return validation_classes

    def build_img_metadata_classwise(self):
        path = Path('data/splits/coco') / self.split / f'fold{self.fold}.pkl'
        with path.open('rb') as f:
            return pickle.load(f)

    def build_img_metadata(self):
        return sorted({name for names in self.img_metadata_classwise.values() for name in names})

    def read_mask(self, name):
        path = self.base_path / 'annotations' / Path(name).with_suffix('.png')
        return np.array(Image.open(path))

    def read_img(self, name):
        return cv2.cvtColor(cv2.imread(str(self.base_path / name)), cv2.COLOR_BGR2RGB)

    def load_frame(self):
        class_id = np.random.choice(self.class_ids, 1, replace=False)[0]
        candidates = self.img_metadata_classwise[class_id]
        query_name = np.random.choice(candidates, 1, replace=False)[0]
        query_img = self.read_img(query_name)
        query_mask = self.read_mask(query_name)
        query_mask[query_mask != class_id + 1] = 0
        query_mask[query_mask == class_id + 1] = 1

        support_names = []
        while len(support_names) < self.shot:
            name = np.random.choice(candidates, 1, replace=False)[0]
            if name != query_name:
                support_names.append(name)

        support_imgs, support_masks = [], []
        for name in support_names:
            support_imgs.append(self.read_img(name))
            mask = self.read_mask(name)
            mask[mask != class_id + 1] = 0
            mask[mask == class_id + 1] = 1
            support_masks.append(mask)
        return query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_id, query_img.size

    def __getitem__(self, index):
        query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_id, original_size = self.load_frame()
        query = self.transform(image=query_img, mask=query_mask)
        query_img, query_mask = query['image'], query['mask'].float()
        if not self.use_original_imgsize:
            query_mask = F.interpolate(query_mask[None, None].float(), query_img.shape[-2:], mode='nearest').squeeze()

        supports = [self.transform(image=image, mask=mask) for image, mask in zip(support_imgs, support_masks)]
        support_imgs = torch.stack([sample['image'] for sample in supports])
        support_masks = torch.stack([
            F.interpolate(sample['mask'][None, None].float(), support_imgs.shape[-2:], mode='nearest').squeeze()
            for sample in supports
        ])

        return {
            'query_img': query_img,
            'query_mask': query_mask,
            'query_name': query_name,
            'query_path': str(self.base_path / query_name),
            'org_query_imsize': original_size,
            'support_imgs': support_imgs,
            'support_masks': support_masks,
            'support_names': support_names,
            'support_paths': [str(self.base_path / name) for name in support_names],
            'class_id': torch.tensor(class_id),
        }
