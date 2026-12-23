import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model.backbone import PGMANet
from model.checkpoint import load_checkpoint
from train import configure_training, parse_args, parse_bool, restore_resume, save_resume, seed_all


class TrainingTest(unittest.TestCase):
    def test_default_pascal_recipe(self):
        args = parse_args([])
        self.assertEqual((args.benchmark, args.backbone, args.fold), ('pascal', 'RN101', 0))
        self.assertEqual((args.policy, args.lr, args.bsz, args.niter, args.nworker, args.seed),
                         ('legacy', 3e-4, 16, 100, 8, 42))
        self.assertFalse(args.load or args.resume or args.strong_aug or args.debug)

    def test_modes_after_validation(self):
        net = PGMANet('voc', 'RN50', pretrained=False)
        for policy, expected in [('legacy', [True, False]), ('standard', [True, True]),
                                 ('disabled', [False, False])]:
            for epoch, active in enumerate(expected):
                net.eval()
                configure_training(net, policy, epoch)
                self.assertEqual(net.decoder.training, active)
                for attention in net.mask_assembly.children():
                    self.assertEqual(attention.to_out[1].training, active)
                for module in (net.backbone, net.prior_adapter):
                    self.assertFalse(module.training)
                    self.assertFalse(any(p.requires_grad for p in module.parameters()))
                for module in (net.decoder, net.mask_assembly):
                    self.assertTrue(all(p.requires_grad for p in module.parameters()))

    def test_seeds_and_flags(self):
        def draw():
            seed_all(42)
            return random.random(), np.random.rand(), torch.rand(1).item()
        self.assertEqual(draw(), draw())
        self.assertFalse(parse_bool('False'))
        self.assertTrue(parse_bool('True'))

    def test_resume_and_inference(self):
        args = SimpleNamespace(benchmark='pascal', backbone='RN101', fold=0, bsz=16,
                               lr=1e-4, nworker=8, strong_aug=False, seed=42,
                               policy='legacy', datapath='Datasets_HSN')
        net = torch.nn.Module()
        net.module = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
        inputs = torch.ones(2, 3)

        def step():
            opt.zero_grad()
            net.module(inputs).square().mean().backward()
            opt.step()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            step()
            save_resume(path, net, opt, 0, 12.5, args)
            inference = torch.nn.Linear(3, 2)
            load_checkpoint(inference, path)
            self.assertTrue(torch.equal(inference(inputs), net.module(inputs)))
            step()
            expected = net.module(inputs).detach()
            self.assertEqual(restore_resume(path, net, opt, args), (1, 12.5))
            step()
            self.assertTrue(torch.equal(expected, net.module(inputs)))
            args.fold = 1
            with self.assertRaises(ValueError):
                restore_resume(path, net, opt, args)
