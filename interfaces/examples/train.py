"""
Trains a flow with three channels without PyTorch, and saves it for the other example.
usage: python train.py FILE
"""

import sys

import numpy as np

from madnis.trainer import Trainer


def function(x):
    return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])


trainer = Trainer(dims=4, channels=3, learning_rate=1e-3, threads=2)
for step in range(300):
    x, channel = trainer.sample(1024)
    if step < 5:  # fast start with a VEGAS grid
        trainer.adapt_grid(function(x))
        continue
    loss = trainer.train(function(x))
    if step % 50 == 0:
        print(f"step {step}, loss {loss:.6f}")
integral, error = trainer.integral()
print(f"integral {integral:.8f} +- {error:.8f}")
trainer.save(sys.argv[1])
