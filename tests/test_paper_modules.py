"""Regression tests for affinity directions and decoder channel ordering."""
import unittest

import torch

from model.affinity import AffinityExtractor, LayerAffinities
from model.mask_assembly import MASK_CHANNELS, MaskAssembly, assemble_masks, general_assemble
from model.prior import EpisodePriors, VisualPriors


class AffinityExtractorTest(unittest.TestCase):
    def test_support_mask_and_query_text_affect_their_own_affinities(self):
        extractor = AffinityExtractor()
        query = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
        support = query.clone()
        support_mask = torch.tensor([[[[1.0, 0.0]]]])
        query_text = torch.tensor([[[[0.0, 1.0]]]])

        layer, = extractor([query], [support], support_mask, query_text)
        torch.testing.assert_close(layer.support_self, torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]))
        torch.testing.assert_close(layer.support_query, torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]))
        torch.testing.assert_close(layer.query_self, torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]))
        torch.testing.assert_close(
            layer.query_text_masked_self, torch.tensor([[[0.0, 0.0], [0.0, 1.0]]])
        )
        self.assertEqual(list(extractor.parameters()), [])


class GeneralAssemblyTest(unittest.TestCase):
    def test_support_and_query_prior_use_opposite_affinity_axes(self):
        affinity = torch.tensor([[[0.1, 0.3, 0.6], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]])
        prior = torch.tensor([[[[1.0, 0.0, 0.0]]]])
        query_map = general_assemble(affinity, prior, from_support=False)
        support_map = general_assemble(affinity, prior, from_support=True)
        torch.testing.assert_close(query_map, torch.tensor([[[[0.0, 1.0, 0.2]]]]))
        torch.testing.assert_close(support_map, torch.tensor([[[[0.0, 0.4, 1.0]]]]))

    def test_nine_channels_keep_checkpoint_order(self):
        query_text = torch.tensor([[[[0.0, 0.3], [0.7, 1.0]]]])
        support_text = torch.tensor([[[[0.2, 0.5], [1.0, 0.0]]]])
        support_mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        visual = VisualPriors(
            support_guided=torch.tensor([[[[1.0, 0.4], [0.0, 0.8]]]]),
            pseudo_support_guided=torch.tensor([[[[0.3, 0.9], [1.0, 0.0]]]]),
        )
        priors = EpisodePriors(query_text, support_text, support_mask, [visual])
        cross = torch.tensor([[[1., 3., 0., 2.], [0., 1., 2., 3.],
                               [3., 0., 1., 2.], [2., 1., 3., 0.]]])
        query_self = torch.tensor([[[0., 2., 1., 3.], [2., 3., 0., 1.],
                                    [1., 0., 3., 2.], [3., 1., 2., 0.]]])
        pseudo_self = cross.transpose(1, 2).contiguous()
        affinity = LayerAffinities(torch.eye(4).unsqueeze(0), cross, query_self, pseudo_self)

        def normalized(values):
            return ((values - values.min()) / (values.max() - values.min() + 1e-8)).reshape(2, 2)

        query_matrix = query_self[0].softmax(dim=-1)
        support_matrix = cross[0].softmax(dim=0)
        pseudo_matrix = pseudo_self[0].softmax(dim=0)
        expected = torch.stack([
            query_text[0, 0],
            visual.support_guided[0, 0],
            normalized(query_matrix @ query_text.flatten()),
            normalized(query_matrix @ visual.support_guided.flatten()),
            normalized(support_matrix.T @ support_mask.flatten()),
            normalized(support_matrix.T @ support_text.flatten()),
            visual.pseudo_support_guided[0, 0],
            normalized(query_matrix @ visual.pseudo_support_guided.flatten()),
            normalized(pseudo_matrix.T @ query_text.flatten()),
        ])
        actual = assemble_masks(priors, visual, affinity, cross, query_self)
        self.assertEqual(actual.shape, (1, len(MASK_CHANNELS), 2, 2))
        torch.testing.assert_close(actual[0], expected)

    def test_missing_affinity_is_rejected(self):
        visual = VisualPriors(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))
        priors = EpisodePriors(
            visual.support_guided, visual.support_guided, visual.support_guided, [visual]
        )
        with self.assertRaisesRegex(ValueError, 'corresponding affinity'):
            MaskAssembly()(priors, [], 1)

    def test_high_order_assembly_trains_both_attention_layers(self):
        torch.manual_seed(7)
        visual = VisualPriors(torch.rand(1, 1, 12, 12), torch.rand(1, 1, 12, 12))
        priors = EpisodePriors(
            torch.rand(1, 1, 12, 12), torch.rand(1, 1, 12, 12),
            torch.rand(1, 1, 12, 12), [visual],
        )
        affinity = LayerAffinities(*(torch.rand(1, 144, 144) for _ in range(4)))
        assembly = MaskAssembly()
        training_free, high_order = assembly(priors, [affinity], 1)

        self.assertFalse(training_free[0].requires_grad)
        self.assertEqual(high_order[0].shape, (1, len(MASK_CHANNELS), 12, 12))
        high_order[0][:, 2:6].square().mean().backward()
        for attention in (assembly.support_query_attention, assembly.query_query_attention):
            self.assertIsNotNone(attention.to_q.weight.grad)
            self.assertTrue(torch.isfinite(attention.to_q.weight.grad).all())
            self.assertGreater(attention.to_q.weight.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
