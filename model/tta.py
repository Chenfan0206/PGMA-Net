"""Query-only rotation and horizontal flip augmentation for binary segmentation."""
import math

import torch
from torch import nn
from torch.nn import functional as F


ANGLES = (0, 5, -5, 10, -10, 30, -30)


def rotate(x, angle, padding='zeros'):
    if angle == 0:
        return x
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    theta = x.new_tensor([[c, -s, 0], [s, c, 0]]).expand(len(x), -1, -1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode=padding, align_corners=False)


class MultiViewInference(nn.Module):
    """Keep cached support features local to each batch and DataParallel replica."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, batch):
        query = batch['query_img']
        output_size = batch['query_mask'].shape[-2:]
        masks = batch['support_masks']
        supports = [
            self.model.backbone(image)[self.model.deep_start:]
            for image in batch['support_imgs'].unbind(1)
        ]
        if not supports or len(supports) != masks.size(1):
            raise ValueError('Each support image requires a matching mask')

        total = 0
        for flipped in (False, True):
            for angle in ANGLES:
                view = rotate(query, angle, padding='reflection')
                features = self.model.backbone(view.flip(-1) if flipped else view)
                foreground = 0
                for index, support in enumerate(supports):
                    logits = self.model.decode_features(
                        features, support, masks[:, index:index + 1], batch['class_id'], output_size
                    )
                    foreground = foreground + logits.softmax(1)[:, 1:2]
                foreground = foreground / len(supports)
                if flipped:
                    foreground = foreground.flip(-1)
                # Center before inverse warping. Zero padding then contributes
                # no vote, equivalent to thresholding the valid-view mean at 0.5.
                total = total + rotate(foreground - 0.5, -angle)
        return (total[:, 0] > 0).long()
