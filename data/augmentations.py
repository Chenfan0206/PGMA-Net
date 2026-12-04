"""Optional support perturbations for weak-mask experiments."""
import albumentations as A
import cv2
import numpy as np


class SupportAugmentations:
    @staticmethod
    def mask2box(mask):
        if not mask.sum():
            return mask
        mask = mask.astype(np.uint8)
        rows = np.nonzero(mask.sum(axis=1))[0]
        columns = np.nonzero(mask.sum(axis=0))[0]
        result = np.zeros_like(mask)
        result[rows[0]:rows[-1], columns[0]:columns[-1]] = 1
        return result

    @staticmethod
    def disturb_mask(mask):
        if not mask.sum():
            return mask
        mask = mask.astype(np.uint8)
        kernel_size = np.random.choice([7, 9, 11, 13])
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        iterations = np.random.choice([4, 5, 6, 7])
        operation = cv2.dilate if np.random.choice([0, 1]) == 0 else cv2.erode
        return operation(mask, kernel, iterations=iterations)

    @staticmethod
    def disturb_image(image):
        transform = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=(-0.5, 0.5), contrast_limit=(-0.5, 0.5), p=0.5),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=15, val_shift_limit=15, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=(1, 4), p=0.5),
            A.GaussNoise(var_limit=(40.0, 60.0), mean=0, p=0.5),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2), elementwise=True, per_channel=True, p=0.5),
        ])
        return transform(image=image)['image']
