"""Regression tests for per-episode channel dropping and fusion."""
import unittest
from unittest.mock import patch

import torch

from model.decoder import HierarchicalDecoder, channel_drop_state


class EpisodeMaskTest(unittest.TestCase):
    def test_strict_random_mask_rejects_full_and_empty_masks(self):
        def select_random_state(states, weights):
            self.assertEqual(weights, [0.13, 0.13] + [0.03] * 8)
            self.assertTrue(all(0 < sum(mask) < 9 for mask, _ in states))
            return [states[-1]]

        partial_mask = [1] + [0] * 8
        with patch('model.decoder.random.randint', side_effect=[1] * 9 + [0] * 9 + partial_mask):
            with patch('model.decoder.random.choices', side_effect=select_random_state):
                mask, _ = channel_drop_state(require_drop=True)
        self.assertEqual(mask, partial_mask)

    def test_episode_masks_and_fusion_are_independent_and_shared_across_scales(self):
        decoder = HierarchicalDecoder((1, 1, 1, 2))
        priors = [torch.ones(3, 9, 1, 1) for _ in range(3)]
        refined = [torch.full_like(prior, 3) for prior in priors[-2:]]
        features = [torch.zeros(3, 256, 4, 4), torch.zeros(3, 512, 2, 2)]
        masked_states = [([1] + [0] * 8, 1), ([0, 1] + [0] * 7, 0)]

        captured = {}
        for name in ('stage3_encoder', 'stage4_encoder'):
            encoder = getattr(decoder, name)
            encoder.register_forward_pre_hook(
                lambda _, inputs, key=name: captured.update({key: inputs[0]})
            )

        with torch.no_grad():
            decoder.episode_drop_probability = 0.5
            with patch('model.decoder.random.random', side_effect=[0.1, 0.9, 0.2]):
                with patch('model.decoder.channel_drop_state', side_effect=masked_states) as sample:
                    decoder(priors, refined, features, (4, 4))
                    self.assertEqual(sample.call_count, 2)

            expected = torch.tensor([masked_states[0][0], [1] * 9, masked_states[1][0]])
            middle = expected.view(3, 9, 1, 1).float()
            torch.testing.assert_close(captured['stage3_encoder'], middle)
            deep = middle.repeat(1, 2, 1, 1) * torch.tensor([1, 2, 3]).view(3, 1, 1, 1)
            torch.testing.assert_close(captured['stage4_encoder'], deep)

            decoder.episode_drop_probability = 0
            with patch('model.decoder.channel_drop_state') as sample:
                decoder(priors, refined, features, (4, 4))
                sample.assert_not_called()
            torch.testing.assert_close(captured['stage4_encoder'], torch.full_like(deep, 2))

            decoder.episode_drop_probability = None
            with patch('model.decoder.channel_drop_state', return_value=masked_states[0]) as sample:
                decoder(priors, refined, features, (4, 4))
                sample.assert_called_once_with()
            torch.testing.assert_close(captured['stage4_encoder'], deep[:1].expand_as(deep))

            decoder.eval()
            decoder.episode_drop_probability = 1
            with patch('model.decoder.random.random') as draw:
                decoder(priors, refined, features, (4, 4))
                draw.assert_not_called()
            torch.testing.assert_close(captured['stage4_encoder'], torch.full_like(deep, 2))
