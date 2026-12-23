import unittest

import torch

from model.backbone import PGMANet
from train import configure_training, scheduled_lr


class ScheduleTest(unittest.TestCase):
    def test_regularization_transitions(self):
        model = PGMANet('voc', 'RN50', pretrained=False)
        for epoch, mask, attention in [(0, .2, .1), (9, .2, .1), (10, .1, .05),
                                       (40, .1, .05), (55, .05, .025),
                                       (70, 0, 0), (99, 0, 0)]:
            model.eval()
            configure_training(model, 'scheduled', epoch)
            self.assertAlmostEqual(model.decoder.episode_drop_probability, mask)
            self.assertEqual(model.decoder.training, bool(mask))
            drops = [m for m in model.mask_assembly.modules() if isinstance(m, torch.nn.Dropout)]
            self.assertEqual(len(drops), 2)
            for drop in drops:
                self.assertAlmostEqual(drop.p, attention)
                self.assertEqual(drop.training, bool(attention))
            self.assertFalse(model.backbone.training)
            self.assertFalse(model.prior_adapter.training)
        configure_training(model, 'standard', 0)
        self.assertIsNone(model.decoder.episode_drop_probability)
        self.assertEqual(drops[0].p, .1)

    def test_lr_endpoints_and_direction(self):
        lr = [scheduled_lr(i, 713, 100, 1e-4) for i in range(71300)]
        self.assertAlmostEqual(lr[0], 1e-5)
        self.assertAlmostEqual(lr[1426], 1e-4)
        self.assertAlmostEqual(lr[-1], 5e-6)
        self.assertEqual(lr[:1427], sorted(lr[:1427]))
        self.assertEqual(lr[1426:], sorted(lr[1426:], reverse=True))
