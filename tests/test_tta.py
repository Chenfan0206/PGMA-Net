"""CPU checks for query alignment, support caching and shot fusion."""
import unittest

import torch
from torch import nn

from model.tta import MultiViewInference
from test import parse_args


class Probe(nn.Module):
    deep_start = 0

    def __init__(self):
        super().__init__()
        self.calls = 0

    def backbone(self, x):
        self.calls += 1
        return [x]

    def decode_features(self, query, support, mask, class_ids, size):
        score = query[0][:, :1] + support[0][:, :1] * mask
        return torch.cat([torch.zeros_like(score), score], 1)


def episode(shots):
    return {
        'query_img': torch.zeros(2, 3, 48, 48),
        'query_mask': torch.zeros(2, 48, 48),
        'support_imgs': torch.zeros(2, shots, 3, 48, 48),
        'support_masks': torch.ones(2, shots, 48, 48),
        'class_id': torch.tensor([0, 1]),
    }


class TTATest(unittest.TestCase):
    def test_cli(self):
        self.assertTrue(parse_args([]).tta)
        self.assertFalse(parse_args(['--no-tta']).tta)

    def test_alignment_and_valid_borders(self):
        batch = episode(1)
        query = batch['query_img']
        query[0].fill_(-5)
        query[0, :, 6:18, 29:41] = 5
        query[1].fill_(0.01)
        net = Probe()
        result = MultiViewInference(net).eval()(batch)
        self.assertEqual(net.calls, 15)
        self.assertTrue(result[0, 8:16, 31:39].all())
        self.assertFalse(result[0, 8:16, 9:17].any())
        self.assertTrue(result[1].all())

    def test_five_shot_probability_average(self):
        batch = episode(5)
        # Four weak positives lose to one confident negative. A single
        # large positive cannot outweigh four moderately negative votes.
        batch['support_imgs'][0, :4] = 0.1
        batch['support_imgs'][0, 4] = -8
        batch['support_imgs'][1, :4] = -1
        batch['support_imgs'][1, 4] = 10
        net = Probe()
        predictor = MultiViewInference(net).eval()
        self.assertFalse(predictor(batch).any())
        self.assertEqual(net.calls, 19)
        batch['support_masks'][:, 4] = 0
        result = predictor(batch)
        self.assertTrue(result[0].all())
        self.assertFalse(result[1].any())
