"""Integrates a function with a flow from a file, without PyTorch. usage: python example.py FILE"""

import sys

import numpy as np

from madnis.sampler import Sampler, integral


def function(x):
    return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])


sampler = Sampler(sys.argv[1])
x, channel, weight = sampler.generate(1_000_000, seed=1)
result, error = integral(weight * function(x), channel)
print(f"integral {result:.8f} +- {error:.8f}")
