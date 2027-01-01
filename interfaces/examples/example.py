"""Integrates a function with a trained flow, without PyTorch. usage: python example.py FILE"""

import sys

import numpy as np

from madnis.sampler import Sampler


def function(x):
    return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])


n = 1_000_000
random = np.random.default_rng(1)
sampler = Sampler(sys.argv[1])

# evenly spaced numbers fix the number of samples per channel, which gives the smallest error
channel = sampler.select_channels((np.arange(n) + random.random()) / n)
x, prob = sampler.sample(random.random((n, sampler.dims)), channel)
alpha = sampler.channel_weights(x)[np.arange(n), channel]
weight = alpha * function(x) / prob

# the integral is the sum of the integrals of all channels
integral = variance = 0.0
for i in range(sampler.channels):
    w = weight[channel == i]
    if len(w) > 1:
        integral += w.mean()
        variance += w.var() / len(w)
print(f"integral {integral:.8f} +- {variance**0.5:.8f}")
