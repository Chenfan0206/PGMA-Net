"""Prior-guided mask assembly with training-free and high-order affinities."""
import einops
import torch
from torch import nn
from torch.nn import functional as F


class CrossAttention(nn.Module):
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


def query_propagation(affinity, prior):
    values = torch.einsum('bxy,by -> bx', affinity, prior.flatten(1))
    return normalize_vector(values, prior.shape[-2:])


def support_transfer(affinity, prior):
    values = torch.einsum('bxy,bx -> by', affinity, prior.flatten(1))
    return normalize_vector(values, prior.shape[-2:])


def assemble_masks(priors, layer, support_query, query_self):
    """The order of these nine maps is the order used by the trained decoder."""
    size = layer.context.shape[-2:]
    query_text = resize_prior(priors.query_text, size)
    support_text = resize_prior(priors.support_text, size)
    support_mask = resize_prior(priors.support_mask, size)
    query_affinity = query_self.softmax(dim=-1)
    cross_affinity = support_query.softmax(dim=1)
    pseudo_affinity = layer.pseudo_query.softmax(dim=1)
    maps = [
        query_text,
        layer.context,
        query_propagation(query_affinity, query_text),
        query_propagation(query_affinity, layer.context),
        support_transfer(cross_affinity, support_mask),
        support_transfer(cross_affinity, support_text),
        layer.pseudo_context,
        query_propagation(query_affinity, layer.pseudo_context),
        support_transfer(pseudo_affinity, query_text),
    ]
    return einops.rearrange(maps, 'n b c h w -> b (n c) h w')


class MaskAssembly(nn.Module):
    def __init__(self):
        super().__init__()
        self.support_query_attention = CrossAttention()
        self.query_query_attention = CrossAttention()

    def forward(self, priors, final_stage_depth):
        with torch.no_grad():
            training_free = [
                assemble_masks(priors, layer, layer.support_query, layer.query_self)
                for layer in priors.layers
            ]
        high_order = []
        for layer in priors.layers[-final_stage_depth:]:
            support_query, query_self = layer.support_query, layer.query_self
            if layer.support_self.shape[-1] == 144:
                support_query = self.support_query_attention(
                    layer.support_self, support_query.transpose(-2, -1)
                ).transpose(-2, -1).sigmoid()
                query_self = self.query_query_attention(support_query, query_self).sigmoid()
            high_order.append(assemble_masks(priors, layer, support_query, query_self))
        return training_free, high_order
