import unittest
from unittest.mock import patch

import torch

from graphgym.config import cfg
from graphgym.models.act import act_dict
from graphgym.models.gnn import GNN
from graphgym.models.gnn_pyg import GNN as PyGGNN


class TestActivationState(unittest.TestCase):
    def test_prelu_is_shared_only_within_a_model(self):
        with patch.dict(cfg.gnn, act='prelu', layer_type='sageconv',
                        layers_pre_mp=1, layers_mp=2, layers_post_mp=1):
            for constructor in (GNN, PyGGNN):
                with self.subTest(constructor=constructor):
                    first = constructor(4, 3)
                    second = constructor(4, 3)
                    activations = [m for m in first.modules()
                                   if isinstance(m, torch.nn.PReLU)]
                    self.assertEqual(len(activations), 1)
                    slope = activations[0].weight
                    other = next(m.weight for m in second.modules()
                                 if isinstance(m, torch.nn.PReLU))
                    self.assertIsNot(slope, act_dict['prelu'].weight)
                    self.assertIsNot(slope, other)
                    before = other.detach().clone()
                    with torch.no_grad():
                        slope.add_(1.)
                    self.assertTrue(torch.equal(other, before))
                    self.assertTrue(torch.equal(act_dict['prelu'].weight, before))
