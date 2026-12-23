"""Hierarchical decoder with channel-drop training."""
import random

import einops
import torch
from torch import nn
from torch.nn import functional as F

from model.mask_assembly import MASK_CHANNELS


def conv_block(in_channels, out_channels, kernels):
    layers = []
    for index, (channels, kernel) in enumerate(zip(out_channels, kernels)):
        layers.extend([
            nn.Conv2d(in_channels, channels, kernel, padding=kernel // 2, groups=1 if index == 0 else 16),
            nn.GroupNorm(4, channels),
            nn.ReLU(inplace=True),
        ])
        in_channels = channels
    return nn.Sequential(*layers)


def fusion_block(in_channels, hidden_channels, out_channels, final=False):
    layers = [
        nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
    ]
    if not final:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def channel_drop_state(*, require_drop=False):
    """Sample the original FSS, query-only and pseudo-support channel groups."""
    all_maps = [1] * len(MASK_CHANNELS)
    query_only = [1, 0, 0, 0, 0, 0, 0, 0, 0]
    query_affinity = [1, 0, 1, 0, 0, 0, 0, 0, 0]
    support_context = [1, 1, 0, 0, 0, 0, 0, 0, 0]
    support_affinity = [1, 1, 1, 1, 1, 1, 0, 0, 0]
    pseudo_support = [1, 0, 1, 0, 0, 0, 1, 1, 1]
    random_mask = [0] * 9
    while not any(random_mask) or (require_drop and all(random_mask)):
        random_mask = [random.randint(0, 1) for _ in range(9)]
    random_weight = random.choice([1, 0, 0.5])
    states = [
        (all_maps, 0.5),
        (query_affinity, 0.5),
        (pseudo_support, 0.5),
        (query_only, 1),
        (query_affinity, 1),
        (query_affinity, 0),
        (support_affinity, 0.5),
        (support_context, 1),
        (support_affinity, 1),
        (support_affinity, 0),
        (random_mask, random_weight),
    ]
    weights = [0.5, 0.13, 0.13] + [0.03] * 8
    if require_drop:
        return random.choices(states[1:], weights=weights[1:])[0]
    return random.choices(states, weights=weights)[0]


def upsample(values, *, size=None, scale_factor=None):
    return F.interpolate(values, size=size, scale_factor=scale_factor, mode='bilinear', align_corners=True)


class HierarchicalDecoder(nn.Module):
    """Fuse multiscale assembled priors with low-level query features."""

    def __init__(self, stage_depths):
        super().__init__()
        self.stage_depths = stage_depths
        self.episode_drop_probability = None
        self.stage4_encoder = conv_block(len(MASK_CHANNELS) * stage_depths[3], [16, 64, 128], [3, 3, 3])
        self.stage3_encoder = conv_block(len(MASK_CHANNELS) * stage_depths[2], [16, 64, 128], [5, 3, 3])
        self.deep_fusion = conv_block(256, [128, 128, 128], [3, 3, 3])
        self.stage2_fusion = fusion_block(128 + 512, 128, 64)
        self.stage1_fusion = fusion_block(64 + 256, 64, 16)
        self.classifier = fusion_block(16, 16, 2, final=True)

    def forward(self, training_free, high_order, query_features, output_size):
        stage1, stage2, stage3, stage4 = self.stage_depths
        all_channels = ([1] * len(MASK_CHANNELS), 0.5)
        reference = training_free[0]
        if self.training and self.episode_drop_probability is not None:
            masks, weights = zip(*[
                channel_drop_state(require_drop=True)
                if random.random() < self.episode_drop_probability else all_channels
                for _ in range(reference.shape[0])
            ])
            mask = reference.new_tensor(masks)
            weight = reference.new_tensor(weights).view(-1, 1, 1, 1)
        else:
            mask, weight = channel_drop_state() if self.training else all_channels
            mask = reference.new_tensor(mask)
        mask = mask.view(-1, len(MASK_CHANNELS), 1, 1)

        deep = einops.rearrange(training_free[-stage4:], 'l b c h w -> b (l c) h w')
        refined = einops.rearrange(high_order, 'l b c h w -> b (l c) h w')
        # Fuse PFMAU and HOMAU results before dropping the same channels at each scale.
        deep = deep * weight + refined * (1 - weight)
        deep = self.stage4_encoder(deep * einops.repeat(mask, 'b c h w -> b (l c) h w', l=stage4))

        middle = einops.rearrange(training_free[-(stage3 + stage4):-stage4], 'l b c h w -> b (l c) h w')
        middle = self.stage3_encoder(middle * einops.repeat(mask, 'b c h w -> b (l c) h w', l=stage3))
        deep = upsample(deep, size=middle.shape[-2:])
        mixed = upsample(self.deep_fusion(torch.cat((deep, middle), dim=1)), scale_factor=2)

        stage2_features = upsample(query_features[stage1 + stage2 - 1], size=mixed.shape[-2:])
        mixed = self.stage2_fusion(torch.cat((mixed, stage2_features), dim=1))
        mixed = upsample(mixed, scale_factor=2)
        mixed = self.stage1_fusion(torch.cat((mixed, query_features[stage1 - 1]), dim=1))
        return upsample(self.classifier(mixed), size=output_size)
