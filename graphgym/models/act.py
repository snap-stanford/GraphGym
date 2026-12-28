from copy import deepcopy

import torch.nn as nn

import graphgym.register as register
from graphgym.config import cfg

act_dict = {
    'relu': nn.ReLU(inplace=cfg.mem.inplace),
    'selu': nn.SELU(inplace=cfg.mem.inplace),
    'prelu': nn.PReLU(),
    'elu': nn.ELU(inplace=cfg.mem.inplace),
    'lrelu_01': nn.LeakyReLU(negative_slope=0.1, inplace=cfg.mem.inplace),
    'lrelu_025': nn.LeakyReLU(negative_slope=0.25, inplace=cfg.mem.inplace),
    'lrelu_05': nn.LeakyReLU(negative_slope=0.5, inplace=cfg.mem.inplace),
}

act_dict = {**register.act_dict, **act_dict}


def isolate_activations(model):
    """Keep registered activation parameters local to one model."""
    registered = {id(act) for act in act_dict.values()}
    # One memo preserves existing weight sharing between layers in this model.
    memo = {}
    for parent in model.modules():
        for name, child in parent.named_children():
            if id(child) in registered:
                setattr(parent, name, deepcopy(child, memo))
