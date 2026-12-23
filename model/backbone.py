"""PGMA-Net: CLIP backbone, prior adapter, mask assembly and hierarchical decoder."""
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from model.affinity import AffinityExtractor
from model.checkpoint import load_frozen_weights
from model.clip_resnet import BACKBONE_SPECS, CLIPResNet
from model.decoder import HierarchicalDecoder
from model.losses import segmentation_loss
from model.mask_assembly import MaskAssembly
from model.prior import PriorAdapter


DATASET_CLASSES = {'voc': 20, 'coco': 80, 'fss': 1000}
PRETRAINED_DIR = Path(__file__).resolve().parents[1] / 'pretrained' / 'clip'


class SegmentationOutput(NamedTuple):
    logits: torch.Tensor
    mask: torch.Tensor
    loss: torch.Tensor


def initialize_trainable(module):
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GroupNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class PGMANet(nn.Module):
    def __init__(self, dataset='voc', backbone='RN101', pretrained=True):
        super().__init__()
        stage_depths, text_channels = BACKBONE_SPECS[backbone]
        self.deep_start = sum(stage_depths[:2])
        self.final_stage_depth = stage_depths[-1]
        self.backbone = CLIPResNet(stage_depths)
        self.prior_adapter = PriorAdapter(DATASET_CLASSES[dataset], text_channels)
        self.affinity_extractor = AffinityExtractor()
        self.mask_assembly = MaskAssembly()
        self.decoder = HierarchicalDecoder(stage_depths)
        self.mask_assembly.apply(initialize_trainable)
        self.decoder.apply(initialize_trainable)
        if pretrained:
            load_frozen_weights(self, PRETRAINED_DIR / f'{dataset}-{backbone}.pt')
        self.freeze_and_set_to_train_mode()

    def freeze_and_set_to_train_mode(self):
        self.train()
        self.backbone.eval().requires_grad_(False)
        self.prior_adapter.eval().requires_grad_(False)

    def forward(self, batch):
        query_image = batch['query_img']
        support_image = batch['support_imgs'][:, 0]
        support_mask = batch['support_masks']
        if support_mask.size(1) != 1:
            raise ValueError('PGMANet processes one support image at a time')
        output_size = batch['query_mask'].shape[-2:]

        with torch.no_grad():
            query_features = self.backbone(query_image)
            support_features = self.backbone(support_image)[self.deep_start:]
        logits = self.decode_features(
            query_features, support_features, support_mask, batch['class_id'], output_size
        )
        return SegmentationOutput(
            logits,
            logits.argmax(dim=1),
            segmentation_loss(logits, batch['query_mask']),
        )

    def decode_features(self, query_features, deep_support, support_mask, class_ids, output_size):
        """Decode one support using precomputed encoder features."""
        deep_query = query_features[self.deep_start:]
        with torch.no_grad():
            priors = self.prior_adapter(deep_query, deep_support, support_mask, class_ids, output_size)
            affinities = self.affinity_extractor(deep_query, deep_support, support_mask, priors.query_text)
        training_free, high_order = self.mask_assembly(priors, affinities, self.final_stage_depth)
        return self.decoder(training_free, high_order, query_features, output_size)


# Keep the original import name for existing callers.
Backbone = PGMANet
