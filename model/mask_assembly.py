"""Prior-guided mask assembly with parameter-free and high-order affinities."""
import einops
import torch
from torch import nn
from torch.nn import functional as F


# This order is part of the decoder's learned input and checkpoint format.
MASK_CHANNELS = (
    'query_text',
    'support_visual',
    'query_self_from_text',
    'query_self_from_support_visual',
    'support_query_from_mask',
    'support_query_from_text',
    'pseudo_support_visual',
    'query_self_from_pseudo_support_visual',
    'pseudo_query_from_text',
)


class CrossAttention(nn.Module):
    """Refine one affinity using another as the attention context."""

    def __init__(self, grid_size=144, heads=8, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.scale = grid_size**-0.5
        inner_dim = heads * grid_size
        self.to_q = nn.Linear(grid_size, inner_dim, bias=False)
        self.to_kv = nn.Linear(grid_size, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, grid_size), nn.Dropout(dropout))

    def forward(self, x, context):
        qkv = (self.to_q(x), *self.to_kv(context).chunk(2, dim=-1))
        query, key, value = [
            einops.rearrange(tensor, 'b n (h d) -> b h n d', h=self.heads)
            for tensor in qkv
        ]
        scores = torch.einsum('b h i d, b h j d -> b h i j', query, key) * self.scale
        attention = scores.softmax(dim=-1)
        output = torch.einsum('b h i j, b h j d -> b h i d', attention, value)
        return self.to_out(einops.rearrange(output, 'b h n d -> b n (h d)'))


def normalize_vector(values, spatial_size):
    minimum = einops.reduce(values, 'b hw -> b ()', 'min')
    maximum = einops.reduce(values, 'b hw -> b ()', 'max')
    normalized = (values - minimum) / (maximum - minimum + 1e-8)
    return normalized.reshape(values.shape[0], 1, *spatial_size)


def resize_prior(prior, spatial_size):
    return F.interpolate(prior, size=spatial_size, mode='bilinear', align_corners=True)


def general_assemble(affinity, prior, *, from_support):
    """Apply a normalized affinity to a prior and normalize the resulting map.

    Support-to-query affinity is indexed [support, query]; query self-affinity
    is indexed [query, query]. The normalized affinity is shared by GAUs that
    use the same matrix.
    """
    equation = 'bxy,bx -> by' if from_support else 'bxy,by -> bx'
    values = torch.einsum(equation, affinity, prior.flatten(1))
    return normalize_vector(values, prior.shape[-2:])


def assemble_masks(priors, layer, affinity, support_query, query_self):
    """Assemble nine channels in MASK_CHANNELS order for one backbone layer."""
    size = layer.support_guided.shape[-2:]
    query_text = resize_prior(priors.query_text, size)
    support_text = resize_prior(priors.support_text, size)
    support_mask = resize_prior(priors.support_mask, size)
    query_affinity = query_self.softmax(dim=-1)
    cross_affinity = support_query.softmax(dim=1)
    pseudo_affinity = affinity.query_text_masked_self.softmax(dim=1)
    maps = [
        query_text,
        layer.support_guided,
        general_assemble(query_affinity, query_text, from_support=False),
        general_assemble(query_affinity, layer.support_guided, from_support=False),
        general_assemble(cross_affinity, support_mask, from_support=True),
        general_assemble(cross_affinity, support_text, from_support=True),
        layer.pseudo_support_guided,
        general_assemble(query_affinity, layer.pseudo_support_guided, from_support=False),
        general_assemble(pseudo_affinity, query_text, from_support=True),
    ]
    return einops.rearrange(maps, 'n b c h w -> b (n c) h w')


class MaskAssembly(nn.Module):
    """Produce PFMAU and HOMAU maps from the episode's priors and affinities."""

    def __init__(self):
        super().__init__()
        self.support_query_attention = CrossAttention()
        self.query_query_attention = CrossAttention()

    def forward(self, priors, affinities, final_stage_depth):
        if len(priors.layers) != len(affinities):
            raise ValueError('Each visual prior must have a corresponding affinity')
        with torch.no_grad():
            training_free = [
                assemble_masks(priors, prior, affinity, affinity.support_query, affinity.query_self)
                for prior, affinity in zip(priors.layers, affinities)
            ]
        high_order = []
        for prior, affinity in zip(priors.layers[-final_stage_depth:], affinities[-final_stage_depth:]):
            support_query, query_self = affinity.support_query, affinity.query_self
            if affinity.support_self.shape[-1] == self.support_query_attention.to_q.in_features:
                support_query = self.support_query_attention(
                    affinity.support_self, support_query.transpose(-2, -1)
                ).transpose(-2, -1).sigmoid()
                query_self = self.query_query_attention(support_query, query_self).sigmoid()
            high_order.append(assemble_masks(priors, prior, affinity, support_query, query_self))
        return training_free, high_order
