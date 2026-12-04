"""Prior adapter: class-agnostic textual and visual probability maps."""
from dataclasses import dataclass

import einops
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LayerPrior:
    context: torch.Tensor
    pseudo_context: torch.Tensor
    support_self: torch.Tensor
    support_query: torch.Tensor
    query_self: torch.Tensor
    pseudo_query: torch.Tensor


@dataclass
class EpisodePriors:
    query_text: torch.Tensor
    support_text: torch.Tensor
    support_mask: torch.Tensor
    layers: list[LayerPrior]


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


def correlation(first, second):
    first = first / (first.norm(dim=-1, keepdim=True) + 1e-8)
    second = second / (second.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.bmm(first, second.permute(0, 2, 1))


def spatial_features(features, mask=None):
    if mask is not None:
        mask = F.interpolate(mask, size=features.shape[-2:], mode='bilinear', align_corners=True)
        features = features * mask
    return einops.rearrange(torch.relu(features), 'b c h w -> b (h w) c')


class PriorAdapter(nn.Module):
    def __init__(self, num_classes, text_channels):
        super().__init__()
        self.register_buffer('text_embeddings', torch.empty(num_classes, text_channels))
        self.value_projection = nn.Conv2d(2048, 2048, 1)
        self.text_projection = nn.Conv2d(2048, text_channels, 1)

    def text_prior(self, features, class_ids, output_size):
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
            context = visual_context(query, support, support_mask)
            pseudo_context = visual_context(query, support, support_text)
            support_pixels = spatial_features(support, support_mask)
            query_pixels = spatial_features(query)
            pseudo_pixels = spatial_features(query, query_text)
            layers.append(LayerPrior(
                context=context,
                pseudo_context=pseudo_context,
                support_self=correlation(support_pixels, support_pixels),
                support_query=correlation(support_pixels, query_pixels),
                query_self=correlation(query_pixels, query_pixels),
                pseudo_query=correlation(pseudo_pixels, pseudo_pixels),
            ))
        return EpisodePriors(query_text, support_text, support_mask, layers)
