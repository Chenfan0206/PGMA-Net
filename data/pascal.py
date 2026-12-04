"""PASCAL-5i episodic dataset."""
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

from data.augmentations import SupportAugmentations


class DatasetPASCAL(Dataset, SupportAugmentations):
    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize, debug):
        self.split = 'val' if split in ('val', 'test') else 'trn'
        self.fold = fold
        self.nfolds = 4
        self.nclass = 20
        self.benchmark = 'pascal'
        self.shot = shot
        self.use_original_imgsize = use_original_imgsize
        self.img_path = Path(datapath) / 'VOC2012' / 'JPEGImages'
        self.ann_path = Path(datapath) / 'VOC2012' / 'SegmentationClassAug'
        self.transform = transform
        self.class_ids = self.build_class_ids()
        self.img_metadata = self.build_img_metadata()
        self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.if_predload = not debug
        self.load_base_clabel = False
        if self.if_predload:
            self.preload()

    def __len__(self):
        return len(self.img_metadata) if self.split == 'trn' else 1000

    def preload(self):
        print('Preloading images and masks...')
        start = time.time()
        self.preloadings = {}
        for name, _ in tqdm(self.img_metadata):
            self.preloadings[name] = (self.read_img(name), self.read_mask(name))
        print(f'Preloaded {len(self.preloadings)} images in {time.time() - start:.2f}s')

    def read_img(self, name):
        return cv2.cvtColor(cv2.imread(str(self.img_path / f'{name}.jpg')), cv2.COLOR_BGR2RGB)

    def read_mask(self, name):
        return np.array(Image.open(self.ann_path / f'{name}.png'))

    def load_frame(self, query_name, support_names):
        if self.if_predload:
            query_img, query_mask = self.preloadings[query_name]
            supports = [self.preloadings[name] for name in support_names]
        else:
            query_img, query_mask = self.read_img(query_name), self.read_mask(query_name)
            supports = [(self.read_img(name), self.read_mask(name)) for name in support_names]
        support_imgs, support_masks = zip(*supports)
        return query_img, query_mask, list(support_imgs), list(support_masks), query_img.size

    def sample_episode(self, index):
        query_name, class_id = self.img_metadata[index]
        support_names = []
        while len(support_names) < self.shot:
            support_name = np.random.choice(self.img_metadata_classwise[class_id], 1, replace=False)[0]
            if query_name != support_name:
                support_names.append(support_name)
        return query_name, support_names, class_id

    @staticmethod
    def extract_ignore_idx(mask, class_id):
        boundary = (mask / 255).floor()
        mask[mask != class_id + 1] = 0
        mask[mask == class_id + 1] = 1
        return mask, boundary

    def convert_to_mask_c_0_to_21_ignore_novel(self, mask):
        validation_classes = range(self.fold * 5, (self.fold + 1) * 5)
        ignored = validation_classes if self.split == 'trn' else [
            class_id for class_id in range(self.nclass) if class_id not in validation_classes
        ]
        for class_id in ignored:
            mask[mask == class_id + 1] = 0
        return mask

    def __getitem__(self, index):
        # Validation cycles through the fixed split to produce 1000 episodes.
        query_name, support_names, class_id = self.sample_episode(index % len(self.img_metadata))
        query_img, query_mask, support_imgs, support_masks, original_size = self.load_frame(query_name, support_names)

        query = self.transform(image=query_img, mask=query_mask)
        query_img, query_mask = query['image'], query['mask']
        if not self.use_original_imgsize:
            query_mask = F.interpolate(query_mask[None, None].float(), query_img.shape[-2:], mode='nearest').squeeze()
        if self.load_base_clabel:
            query_base_mask = self.convert_to_mask_c_0_to_21_ignore_novel(query_mask.clone())
        query_mask, query_ignore = self.extract_ignore_idx(query_mask.float(), class_id)

        supports = [self.transform(image=image, mask=mask) for image, mask in zip(support_imgs, support_masks)]
        support_imgs = torch.stack([sample['image'] for sample in supports])
        support_c_masks = torch.stack([sample['mask'] for sample in supports])
        binary_masks, ignore_masks, base_masks = [], [], []
        for mask in support_c_masks:
            mask = F.interpolate(mask[None, None].float(), support_imgs.shape[-2:], mode='nearest').squeeze()
            if self.load_base_clabel:
                base_masks.append(self.convert_to_mask_c_0_to_21_ignore_novel(mask.clone()))
            mask, ignored = self.extract_ignore_idx(mask, class_id)
            binary_masks.append(mask)
            ignore_masks.append(ignored)

        episode = {
            'query_img': query_img,
            'query_mask': query_mask,
            'query_name': query_name,
            'query_ignore_idx': query_ignore,
            'query_path': str(self.img_path / f'{query_name}.jpg'),
            'org_query_imsize': original_size,
            'support_imgs': support_imgs,
            'support_masks': torch.stack(binary_masks),
            'support_names': support_names,
            'support_paths': [str(self.img_path / f'{name}.jpg') for name in support_names],
            'support_ignore_idxs': torch.stack(ignore_masks),
            'class_id': torch.tensor(class_id),
        }
        if self.load_base_clabel:
            episode['query_mask_c_0_to_21_ignore_novel'] = query_base_mask
            episode['support_masks_c_0_to_21_ignore_novel'] = torch.stack(base_masks)
        return episode

    def build_class_ids(self):
        validation_classes = list(range(self.fold * 5, (self.fold + 1) * 5))
        if self.split == 'trn':
            return [class_id for class_id in range(self.nclass) if class_id not in validation_classes]
        return validation_classes

    def build_img_metadata(self):
        folds = [self.fold] if self.split == 'val' else [
            fold for fold in range(self.nfolds) if fold != self.fold
        ]
        metadata = []
        for fold in folds:
            path = Path('data/splits/pascal') / self.split / f'fold{fold}.txt'
            for line in path.read_text().splitlines():
                name, label = line.split('__')
                metadata.append([name, int(label) - 1])
        print(f'Total ({self.split}) images are : {len(metadata)}')
        return metadata

    def build_img_metadata_classwise(self):
        classwise = {class_id: [] for class_id in range(self.nclass)}
        for name, class_id in self.img_metadata:
            classwise[class_id].append(name)
        return classwise
