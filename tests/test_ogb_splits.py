import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from graphgym.loader_pyg import load_ogb


class TestOgbSplits(unittest.TestCase):
    def setUp(self):
        # A saved split dictionary may list the test indices first.
        self.splits = {'test': torch.tensor([2]), 'train': torch.tensor([0, 3]),
                       'valid': torch.tensor([1])}
        self.dataset = SimpleNamespace(
            data=Data(y=torch.arange(4), edge_index=torch.tensor([[0], [1]])),
            slices={}, get_idx_split=lambda: self.splits)

    def test_node_masks(self):
        with patch('ogb.nodeproppred.PygNodePropPredDataset',
                   return_value=self.dataset):
            data = load_ogb('ogbn-example', '.').data
        self.assertEqual(data.train_mask.tolist(), [True, False, False, True])
        self.assertEqual(data.val_mask.tolist(), [False, True, False, False])
        self.assertEqual(data.test_mask.tolist(), [False, False, True, False])

    def test_graph_indices(self):
        with patch('ogb.graphproppred.PygGraphPropPredDataset',
                   return_value=self.dataset):
            data = load_ogb('ogbg-example', '.').data
        self.assertEqual(data.train_graph_index.tolist(), [0, 3])
        self.assertEqual(data.val_graph_index.tolist(), [1])
        self.assertEqual(data.test_graph_index.tolist(), [2])
