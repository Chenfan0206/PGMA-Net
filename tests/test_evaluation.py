"""Evaluation must handle integer model predictions on CPU."""

import unittest

import torch

from common.evaluation import Evaluator


class EvaluatorTest(unittest.TestCase):
    def test_integer_predictions_and_ignored_pixels(self):
        Evaluator.initialize()
        prediction = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.long)
        batch = {
            'query_mask': torch.tensor([[[1., 0.], [0., 0.]]]),
            'query_ignore_idx': torch.tensor([[[0., 1.], [0., 0.]]]),
        }

        intersection, union = Evaluator.classify_prediction(prediction, batch)

        torch.testing.assert_close(intersection, torch.tensor([[1.], [1.]]))
        torch.testing.assert_close(union, torch.tensor([[2.], [2.]]))


if __name__ == '__main__':
    unittest.main()
