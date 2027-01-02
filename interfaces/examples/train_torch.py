"""Trains a flow with three channels with PyTorch, and saves it. usage: python train_torch.py FILE"""

import sys

import torch

from madnis.integrator import Integrand, Integrator


def function(x, channel):
    return torch.exp(-10 * (x - 0.4).square().sum(dim=1)) * (1 + x[:, 0])


torch.manual_seed(0)
integrator = Integrator(Integrand(function, 4, channel_count=3))
integrator.train(300)
integrator.export(sys.argv[1])
