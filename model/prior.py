"""Convert CLIP and support features into class-agnostic prior maps."""
from dataclasses import dataclass

import einops
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class VisualPriors:
    """Query maps guided by the support mask and by the support text prior."""

    support_guided: torch.Tensor
    pseudo_support_guided: torch.Tensor


@dataclass
class EpisodePriors:
    """Text and visual priors for the query and its support image."""

    query_text: torch.Tensor
    support_text: torch.Tensor
    support_mask: torch.Tensor
    layers: list[VisualPriors]


def normalize_map(values):
    minimum = einops.reduce(values, 'b c h w -> b c () ()', 'min')
    maximum = einops.reduce(values, 'b c h w -> b c () ()', 'max')
    return (values - minimum) / (maximum - minimum + 1e-8)


def weighted_pool(features, mask):
    height, width = features.shape[-2:]
    area = F.avg_pool2d(mask, (height, width)) * height * width + 0.0005
    pooled = F.avg_pool2d(features * mask, (height, width)) * height * width
    return pooled / area


def visual_context(query, support, mask):
    """Compare each query pixel with the masked support feature average."""
    support = torch.relu(support)
    mask = F.interpolate(mask, size=support.shape[-2:], mode='bilinear', align_corners=True)
    prototype = weighted_pool(support, mask).squeeze(-1).squeeze(-1)
    prototype = prototype / prototype.norm(dim=1, keepdim=True)
    query = torch.relu(query)
    query = query / query.norm(dim=1, keepdim=True)
    context = torch.einsum('bchw,bc->bhw', query, prototype)
    minimum = einops.reduce(context, 'b h w -> b () ()', 'min')
    maximum = einops.reduce(context, 'b h w -> b () ()', 'max')
    context = (context - minimum) / (maximum - minimum + 1e-8)
    return torch.where(torch.isnan(context.float()), torch.zeros_like(context), context).unsqueeze(1)


class PriorAdapter(nn.Module):
    """Produce CLIP text maps and support-guided visual maps."""

    def __init__(self, num_classes, text_channels):
        super().__init__()
        self.register_buffer('text_embeddings', torch.empty(num_classes, text_channels))
        self.value_projection = nn.Conv2d(2048, 2048, 1)
        self.text_projection = nn.Conv2d(2048, text_channels, 1)

    def text_prior(self, features, class_ids, output_size):
        """Project CLIP visual features onto text classes and select the episode class."""
        features = self.text_projection(self.value_projection(features))
        features = features / features.norm(dim=1, keepdim=True)
        scores = F.conv2d(features, self.text_embeddings[:, :, None, None])
        scores = F.interpolate(scores, size=output_size, mode='bilinear', align_corners=False)
        probabilities = scores.softmax(dim=1)
        selected = probabilities[torch.arange(probabilities.shape[0], device=probabilities.device), class_ids]
        return normalize_map(selected.unsqueeze(1))

    def forward(self, query_features, support_features, support_mask, class_ids, query_size):
        query_text = self.text_prior(query_features[-1], class_ids, query_size)
        support_text = self.text_prior(support_features[-1], class_ids, support_mask.shape[-2:])
        layers = []
        for query, support in zip(query_features, support_features):
            layers.append(VisualPriors(
                support_guided=visual_context(query, support, support_mask),
                pseudo_support_guided=visual_context(query, support, support_text),
            ))
        return EpisodePriors(query_text, support_text, support_mask, layers)
