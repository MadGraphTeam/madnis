import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from madnis.integrator import (
    ChannelGrouping,
    Integrand,
    Integrator,
    kl_divergence,
    stratified_variance,
)
from madnis.integrator.integrator import SampleBatch
from madnis.integrator.vegas_grid import VegasGrid
from madnis.nn import Flow
from madnis.sampler import Sampler, cpu_library
from madnis.trainer import Trainer

from .test_sampler import INTERFACES, check_example

pytestmark = pytest.mark.skipif(
    cpu_library() is None, reason="madnis was installed without C++ kernels"
)


def integrand(x, channel=None):
    f = torch.exp(-10 * (x - 0.4).square().sum(dim=1)) * (1.2 * x[:, 0] - 0.2)
    return torch.where(x[:, 0] > 0.1, f, 0.0)


def function(x):
    return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])


def read(path):
    """Returns all numbers of an exported flow"""
    data = path.read_bytes()
    integers, numbers = (np.frombuffer(data, dtype) for dtype in ("<i8", "<f8"))
    return np.where((integers >= 0) & (integers < 1 << 32), integers, numbers)


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize(
    "dims, channels, n, y_dims, has_prior, kwargs",
    [
        (4, None, 1000, None, False, {}),
        (1, None, 77, None, False, dict(loss=stratified_variance)),
        (3, 4, 1025, None, False, dict(flow_kwargs=dict(spline="quadratic"))),
        (3, 5, 2000, 2, True, dict(cwnet_kwargs=dict(activation=nn.LeakyReLU))),
        (5, 2, 1100, None, True, dict(loss=kl_divergence)),
        (2, 3, 50, None, True, dict(train_channel_weights=False)),
    ],
)
def test_same_as_integrator(
    tmp_path, dims, channels, n, y_dims, has_prior, kwargs, threads
):
    """Trains the same flow in C++ and in python, with the points from C++"""
    torch.manual_seed(0)
    integrator = Integrator(
        Integrand(
            integrand,
            dims,
            channel_count=channels,
            remapped_dim=y_dims,
            has_channel_weight_prior=has_prior,
        ),
        dtype=torch.float64,
        **kwargs,
    )
    if channels == 5:
        integrator.active_channels_mask[3] = False
    path, path_trainer = tmp_path / "flow", tmp_path / "flow_trainer"
    integrator.export(path)
    options = dict(precision="double", threads=threads, buffer=10000)
    if "loss" in kwargs:
        options["loss"] = "kl" if kwargs["loss"] is kl_divergence else "variance"
    trainer = Trainer(path=path, **options)
    trainer.save(path_trainer)
    assert path.read_bytes() == path_trainer.read_bytes()
    assert (trainer.dims, trainer.channels) == (dims, channels or 1)

    batches = []
    for step in range(5):
        x, channel = (torch.from_numpy(array) for array in trainer.sample(n))
        if channels is None:
            assert torch.all(channel == 0)
            channel = None
        else:
            counts = integrator._get_channels(n, torch.ones(channels), 1.0)
            assert torch.equal(torch.bincount(channel, minlength=channels), counts)
        with torch.no_grad():
            q = integrator.flow.prob(x, channel=channel)
        f = integrand(x)
        y = None if y_dims is None else 2 * x[:, :y_dims]
        if y is not None:
            y[f == 0] = torch.nan  # not used at these points
        prior = torch.rand(n, channels, dtype=x.dtype) if has_prior else None
        loss = trainer.train(*(None if t is None else t.numpy() for t in (f, y, prior)))
        batches.append(SampleBatch(x, y, q, f, channel, prior))
        expected, *history = integrator._optimization_step(batches[-1])
        integrator.integration_history.store(*(t[None] for t in history))
        np.testing.assert_allclose(loss, expected, rtol=1e-9)
        if step % 2 == 1:
            # one step with all points of the last steps
            loss = trainer.replay(10**6)
            expected, *_ = integrator._optimization_step(SampleBatch.cat(batches))
            np.testing.assert_allclose(loss, expected, rtol=1e-9)
        np.testing.assert_allclose(trainer.integral(), integrator.integral(), rtol=1e-9)
    integrator.export(path)
    trainer.save(path_trainer)
    np.testing.assert_allclose(read(path_trainer), read(path), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize(
    "dims, options",
    [
        (1, {}),
        (2, dict(units=17, bins=5, spline="affine", weight_dims=0)),
        (5, dict(layers=2, spline="quadratic", weight_layers=2, weight_units=7)),
        (8, dict(weight_dims=4)),
    ],
)
def test_new_flow(tmp_path, dims, channels, options):
    """Compares the architecture and the initial weights of a new flow to the ones in python"""
    flow = {k: v for k, v in options.items() if "weight" not in k}
    cwnet = {
        k[7:]: v for k, v in options.items() if k in ("weight_layers", "weight_units")
    }
    weight_dims = options.get("weight_dims", dims)
    integrator = Integrator(
        Integrand(
            integrand,
            dims,
            channel_count=channels if channels > 1 else None,
            remapped_dim=None if weight_dims in (0, dims) else weight_dims,
        ),
        flow_kwargs=flow,
        cwnet_kwargs=cwnet,
        train_channel_weights=weight_dims > 0,
    )
    integrator.export(tmp_path / "python")
    trainer = Trainer(dims, channels, **options)
    assert trainer.weight_dims == (weight_dims if channels > 1 else 0)
    trainer.save(tmp_path / "trainer")
    expected, numbers = read(tmp_path / "python"), read(tmp_path / "trainer")
    assert len(numbers) == len(expected)
    # only the initial random numbers are different, which have the same distribution in every layer
    different = numbers != expected
    assert np.all((np.abs(numbers) < 1) & (np.abs(expected) < 1) | ~different)
    for array in (numbers, expected):
        scale = np.sqrt(np.mean(array[different] ** 2))
        assert scale == pytest.approx(
            np.sqrt(np.mean(expected[different] ** 2)), rel=0.15
        )
    # the last layers are zero, so the density is uniform
    r = np.random.rand(20, dims)
    x, prob = trainer.sampler().sample(r, 0)
    np.testing.assert_allclose(x, r, atol=1e-12)
    np.testing.assert_allclose(prob, 1.0)


@pytest.mark.parametrize("spline", ["rqs", "quadratic", "affine"])
@pytest.mark.parametrize("dims, channels", [(1, 1), (3, 1), (5, 3)])
def test_vegas(dims, channels, spline):
    """Compares the VEGAS grid, the initialized flow and the first loss with python"""

    def peaks(x):
        narrow = torch.exp(-200 * (x - 0.3).square().sum(dim=1))
        return narrow + (x[:, 0] - 0.1) * torch.exp(-3 * (x - 0.7).square().sum(dim=1))

    trainer = Trainer(
        dims,
        channels,
        spline=spline,
        precision="double",
        buffer=10000,
        vegas_damping=0.8,
        weight_dims=0,
    )
    multichannel = channels > 1
    integrator = Integrator(
        Integrand(peaks, dims, channel_count=channels if multichannel else None),
        dtype=torch.float64,
        flow_kwargs=dict(spline=spline),
        train_channel_weights=False,
    )
    grid = VegasGrid(channels, dims, 64)

    def sample():
        """points from C++, and their random numbers and density for the grid"""
        x, channel = (torch.from_numpy(array) for array in trainer.sample(2000))
        edges = grid.grid[channel]
        index = torch.searchsorted(edges, x[:, :, None], right=True) - 1
        left = edges.gather(2, index)[:, :, 0]
        width = edges.gather(2, index + 1)[:, :, 0] - left
        r = (index[:, :, 0] + (x - left) / width) / 64
        return x, channel, r, 1 / (64 * width).prod(dim=1)

    for _ in range(4):
        x, channel, r, q = sample()
        f = peaks(x)
        trainer.adapt_grid(f.numpy())
        for i in range(channels):
            mask = channel == i
            grid.add_training_data(i, r[mask], (f / q)[mask].square())
            grid.adapt(i, 0.8)
        batch = SampleBatch(x, None, q, f, channel if multichannel else None, None)
        _, *history = integrator._compute_integral(batch)
        integrator.integration_history.store(*(t[None] for t in history))
        np.testing.assert_allclose(trainer.integral(), integrator.integral(), rtol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # narrow bins
        integrator.flow.init_with_grid(grid.grid if multichannel else grid.grid[0])

    x = torch.rand(300, dims, dtype=torch.float64)
    channel = torch.randint(channels, (300,))
    _, prob = trainer.sampler().prob(x.numpy(), channel.numpy())
    with torch.no_grad():
        expected = integrator.flow.prob(x, channel=channel if multichannel else None)
    np.testing.assert_allclose(prob, expected, rtol=1e-8)
    assert prob.max() > 1.4

    # the first points for the training are still from the grid
    x, channel, _, q = sample()
    f = peaks(x)
    loss = trainer.train(f.numpy())
    batch = SampleBatch(x, None, q, f, channel if multichannel else None, None)
    expected, *_ = integrator._optimization_step(batch)
    np.testing.assert_allclose(loss, expected, rtol=1e-9)


def test_replay_before_training():
    """The flow changes after the points were sampled"""
    trainers = [Trainer(3, precision="double", buffer=500) for _ in range(2)]
    for trainer in trainers:
        x, _ = trainer.sample(500)
        trainer.train(function(x))
    x, _ = trainers[0].sample(500)
    _, prob = trainers[0].sampler().prob(x, 0)
    trainers[0].replay(500)
    _, prob_test = trainers[0].sampler().prob(x, 0)
    f = function(x) / np.mean(function(x) / prob)
    expected = np.mean(f / prob * np.log(f / prob_test))
    assert trainers[0].train(function(x)) == pytest.approx(expected, rel=1e-9)


def integrate(sampler, function, n=100000):
    """Returns the integral and its error"""
    channel = sampler.select_channels((np.arange(n) + 0.5) / n)
    x, prob = sampler.sample(
        np.random.default_rng(0).random((n, sampler.dims)), channel
    )
    weight = sampler.channel_weights(x)[np.arange(n), channel] * function(x) / prob
    weights = [weight[channel == i] for i in range(sampler.channels)]
    variance = sum(w.var() / len(w) for w in weights)
    return sum(w.mean() for w in weights), variance**0.5


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("channels", [1, 3])
def test_training(tmp_path, channels, precision):
    options = dict(precision=precision, learning_rate=3e-3, buffer=500)
    trainers = [
        Trainer(4, channels, **options, seed=seed, threads=threads)
        for seed, threads in ((1, 1), (1, 2), (2, 2))
    ]
    _, start = integrate(trainers[0].sampler(), function)
    integrals = []
    for trainer in trainers:
        losses = []
        for _ in range(100):
            x, _ = trainer.sample(1030)
            assert x.min() > 0 and x.max() < 1
            losses.append(trainer.train(function(x)))
            trainer.replay(1030)
        assert losses[-1] < 0.1 * losses[0]
        integral, error = trainer.integral()
        assert abs(integral - 0.11848898) < 5 * error
        integrals.append(integral)
        integral, error = integrate(trainer.sampler(threads=2), function)
        assert abs(integral - 0.11848898) < 5 * error
        assert error < 0.2 * start
    # the same result for every number of threads, but not for every seed
    assert integrals[1] == pytest.approx(integrals[0], rel=1e-3)
    assert integrals[2] != pytest.approx(integrals[0], rel=1e-6)

    # the training can be continued
    trainer.save(tmp_path / "flow")
    continued = Trainer(path=tmp_path / "flow", learning_rate=1e-4)
    x, _ = continued.sample(1000)
    assert continued.train(function(x)) < 0.1 * losses[0]


def test_no_denormal_numbers():
    """
    The training does not become slower if gradients vanish. Their running mean would become a denormal
    number otherwise, which is very slow
    """
    trainer = Trainer(2, 20, units=64)
    times = []
    for _ in range(1200):
        x, _ = trainer.sample(40)
        start = time.perf_counter()
        trainer.train(np.exp(-10 * np.square(x - 0.4).sum(axis=1)))
        times.append(time.perf_counter() - start)
    assert np.median(times[-200:]) < 1.5 * np.median(times[:200])


@pytest.mark.parametrize("channels, loss", [(1, "kl"), (3, "kl"), (3, "variance")])
def test_units(tmp_path, channels, loss):
    """The result does not depend on the units of the function, also in single precision"""
    files = []
    for scale in (1.0, 2.0**-100, 2.0**100):
        trainer = Trainer(2, channels, loss=loss)
        for step in range(8):
            x, _ = trainer.sample(200)
            (trainer.adapt_grid if step < 3 else trainer.train)(scale * function(x))
        trainer.save(tmp_path / "flow")
        # the channel probabilities are not normalized
        probs = trainer.sampler().channel_probs
        files.append(np.append(read(tmp_path / "flow")[200:], probs))
    np.testing.assert_allclose(files[1], files[0], rtol=1e-6)
    np.testing.assert_allclose(files[2], files[0], rtol=1e-6)


def test_zero_and_constant_functions(tmp_path):
    trainer = Trainer(2, 3)
    trainer.save(tmp_path / "before")
    trainer.sample(100)
    assert np.isnan(trainer.train(np.zeros(100)))
    trainer.save(tmp_path / "after")
    # there is no training step without information
    before, after = read(tmp_path / "before"), read(tmp_path / "after")
    assert np.sum(before != after) == 3  # variances of the channels
    np.testing.assert_allclose(trainer.sampler().channel_probs, 1 / 3)
    assert trainer.integral() == (0.0, pytest.approx(0.0, abs=1e-100))
    trainer.sample(100)
    trainer.adapt_grid(np.zeros(100))
    _, prob = trainer.sampler().prob(np.random.rand(10, 2), 0)
    np.testing.assert_allclose(prob, 1.0)

    # one channel without contribution
    trainer = Trainer(2, 3, loss="kl")
    _, channel = trainer.sample(100)
    assert np.isfinite(trainer.train(channel > 0))
    with pytest.raises(RuntimeError, match="no option width"):
        Trainer(2, width=3)


def test_few_points():
    """Less points than channels, and channels that are not stored"""
    trainer = Trainer(2, 5, buffer=3)
    _, channel = trainer.sample(2)
    assert channel.tolist() == [3, 4]
    assert np.isfinite(trainer.train([1.0, 2.0]))
    for n in (1, 2, 1000):
        assert np.isfinite(trainer.replay(n))
    for _ in range(4):
        x, _ = trainer.sample(23)
        trainer.train(function(x))
        assert np.isfinite(trainer.replay(13))


def test_learning_rate(tmp_path):
    trainer = Trainer(2, learning_rate=0)
    trainer.save(tmp_path / "before")
    for learning_rate in (0.0, 1e-2):
        trainer.set_learning_rate(learning_rate)
        x, _ = trainer.sample(100)
        trainer.train(function(x))
        trainer.save(tmp_path / "after")
        same = np.array_equal(read(tmp_path / "before"), read(tmp_path / "after"))
        assert same == (learning_rate == 0)


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(units=0), "option units cannot be 0"),
        (dict(units=1.5), "option units cannot be 1.5"),
        (dict(units="3a"), "option units cannot be 3a"),
        (dict(spline="cubic"), "option spline cannot be cubic"),
        (dict(buffer="1 2"), "Expected name=value in the options, but got 2"),
        (dict(channels=0), "must be positive"),
        (dict(bins=20, vegas_bins=10), "option vegas_bins cannot be 10"),
    ],
)
def test_invalid_options(options, message):
    with pytest.raises(RuntimeError, match=message):
        Trainer(2, **options)


def test_errors(tmp_path):
    path = tmp_path / "flow"
    trainer = Trainer(2, 3, weight_dims=1, buffer=10)
    with pytest.raises(RuntimeError, match="only known after a training step"):
        trainer.integral()
    with pytest.raises(RuntimeError, match="no points from a former training step"):
        trainer.replay(10)
    with pytest.raises(RuntimeError, match="sampled before every training step"):
        trainer.train(np.ones(5))
    for n in (0, -1):
        with pytest.raises((RuntimeError, ValueError), match="positive|negative"):
            trainer.sample(n)
        with pytest.raises(RuntimeError, match="must be positive"):
            trainer.replay(n)
    with pytest.raises(RuntimeError, match="Could not write"):
        trainer.save(tmp_path / "missing" / "flow")

    f, y, prior = np.ones(5), np.ones((5, 1)), np.ones((5, 3))
    trainer.sample(5)
    with pytest.raises(RuntimeError, match="Expected 5 values .* but got 4"):
        trainer.train(f[1:], y[1:])
    with pytest.raises(RuntimeError, match="input of the channel weights is missing"):
        trainer.train(f)
    with pytest.raises(ValueError, match=r"Expected shape \(5, 1\) for y"):
        trainer.train(f, prior)
    for value in (np.nan, np.inf):
        with pytest.raises(RuntimeError, match=r"function is not finite at x = \[0\."):
            trainer.train([1, 1, value, 1, 1], y)
    for value in (-1.0, np.nan):
        with pytest.raises(RuntimeError, match="weights are negative or not finite"):
            trainer.train(f, y, prior * [1, 1, value])
    with pytest.raises(RuntimeError, match="prior channel weights are zero, but not"):
        trainer.train(f, y, 0 * prior)
    # the same points can still be used
    trainer.train(f, y, prior)
    trainer.sample(5)
    with pytest.raises(RuntimeError, match="only be adapted before the training"):
        trainer.adapt_grid(f, y, prior)
    with pytest.raises(RuntimeError, match="needed in all training steps or in none"):
        trainer.train(f, y)
    with pytest.raises(RuntimeError, match="only stored with the option buffer"):
        Trainer(2).replay(10)

    trainer.save(path)
    with pytest.raises(RuntimeError, match="units, or it cannot be changed"):
        Trainer(path=path, units=3)
    loaded = Trainer(path=path)
    loaded.sample(5)
    with pytest.raises(RuntimeError, match="only be adapted before the training"):
        loaded.adapt_grid(f, y, prior)
    Flow(3, dims_c=1).export(path)
    with pytest.raises(RuntimeError, match="condition cannot be trained"):
        Trainer(path=path)
    grouping = ChannelGrouping([None, 0, None])
    integrator = Integrator(
        Integrand(integrand, 2, channel_count=3, channel_grouping=grouping),
        channel_grouping_mode="uniform",
    )
    integrator.active_channels_mask[:] = False
    integrator.export(path)
    with pytest.raises(RuntimeError, match="channel groups cannot be trained"):
        Trainer(path=path)
    integrator = Integrator(Integrand(integrand, 2, channel_count=3))
    integrator.active_channels_mask[:] = False
    integrator.export(path)
    with pytest.raises(RuntimeError, match="no channels that are used"):
        Trainer(path=path)
    assert Sampler(path).channels == 3


def test_import_without_torch():
    code = "import sys, madnis.trainer; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def check_training(path, *command):
    """Runs an example for the training, and then checks the flow"""
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    _, integral, _, error = output.splitlines()[-1].split()
    assert float(error) < 1e-4
    assert abs(float(integral) - 0.11848898) < 5 * float(error)
    integral, error = integrate(Sampler(path), function)
    assert error < 2e-5
    assert abs(integral - 0.11848898) < 5 * error


def test_python_example(tmp_path):
    path = str(tmp_path / "flow")
    check_training(
        path, sys.executable, str(INTERFACES / "examples" / "train.py"), path
    )
    check_example(sys.executable, str(INTERFACES / "examples" / "example.py"), path)


@pytest.mark.skipif(shutil.which("cmake") is None, reason="needs cmake")
def test_cpp_and_fortran_examples(tmp_path):
    path = str(tmp_path / "flow")
    subprocess.run(["cmake", "-S", str(INTERFACES), "-B", str(tmp_path)], check=True)
    subprocess.run(["cmake", "--build", str(tmp_path)], check=True)
    check_training(path, str(tmp_path / "train_cpp"), path)
    if (tmp_path / "train_fortran").exists():
        check_training(path, str(tmp_path / "train_fortran"), path)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs Rust")
def test_rust_example(tmp_path):
    path = str(tmp_path / "flow")
    command = ["cargo", "run", "--release", "--example", "train", "--target-dir"]
    command += [
        str(tmp_path),
        "--manifest-path",
        str(INTERFACES / "rust" / "Cargo.toml"),
    ]
    check_training(path, *command, path)
