"""Extract the pixel-wise affinities used by the general assemble units."""
from dataclasses import dataclass

import einops
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LayerAffinities:
    # A_ss [B, S, S], A_sq [B, S, Q], A_qq [B, Q, Q].
    support_self: torch.Tensor
    support_query: torch.Tensor
    query_self: torch.Tensor
    # Query-to-query affinity masked by the query's CLIP prior.
    query_text_masked_self: torch.Tensor


def spatial_features(features, mask=None):
    if mask is not None:
        mask = F.interpolate(mask, size=features.shape[-2:], mode='bilinear', align_corners=True)
        features = features * mask
    return einops.rearrange(torch.relu(features), 'b c h w -> b (h w) c')


def correlation(first, second):
    first = first / (first.norm(dim=-1, keepdim=True) + 1e-8)
    second = second / (second.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.bmm(first, second.transpose(1, 2))


class AffinityExtractor(nn.Module):
    """Compute parameter-free support/query self- and cross-affinities."""

    def forward(self, query_features, support_features, support_mask, query_text):
        layers = []
        for query, support in zip(query_features, support_features):
            support_pixels = spatial_features(support, support_mask)
            query_pixels = spatial_features(query)
            pseudo_pixels = spatial_features(query, query_text)
            layers.append(LayerAffinities(
                support_self=correlation(support_pixels, support_pixels),
                support_query=correlation(support_pixels, query_pixels),
                query_self=correlation(query_pixels, query_pixels),
                query_text_masked_self=correlation(pseudo_pixels, pseudo_pixels),
            ))
        return layers
