import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import madnis.sampler
from madnis.integrator import ChannelGrouping, Integrand, Integrator
from madnis.nn import MLP, Flow, MixedFlow
from madnis.sampler import Sampler, cpu_library, integral

pytestmark = pytest.mark.skipif(
    cpu_library() is None, reason="madnis was installed without C++ kernels"
)

INTERFACES = Path(__file__).parent.parent / "interfaces"
DTYPES = [(torch.float32, 2e-3), (torch.float64, 1e-9)]
FLOWS = [
    dict(dims_in=4),
    dict(dims_in=1, channels=3),
    dict(dims_in=3, dims_c=2, channels=20, units=17, activation=nn.LeakyReLU),
    dict(dims_in=5, channels=2, spline="quadratic", layers=2),
    dict(dims_in=2, channels=3, spline="affine", units=150),
]


def randomize(*modules):
    with torch.no_grad():
        for module in modules:
            for param in module.parameters():
                param.add_(0.1 * torch.randn_like(param))


@pytest.mark.parametrize("dtype, rtol", DTYPES)
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("kwargs", FLOWS)
def test_flow(tmp_path, kwargs, threads, dtype, rtol):
    torch.manual_seed(0)
    flow = Flow(**kwargs, native=False).to(torch.float64)
    randomize(flow)
    flow.export(tmp_path / "flow")
    sampler = Sampler(tmp_path / "flow", threads=threads)
    flow.to(dtype)
    channels, dims, dims_c = flow.channels or 1, flow.dims_in, flow.dims_c
    assert sampler.channels == channels and sampler.weight_dims == 0
    assert (sampler.dims, sampler.condition_dims) == (dims, dims_c)
    # few points, several vectors, and several chunks
    for n in (0, 1, 2, 3, 5, 8, 15, 40, 600):
        r = torch.rand(n, dims, dtype=dtype)
        c = torch.randn(n, dims_c, dtype=dtype) if dims_c > 0 else None
        channel = torch.randint(0, channels, (n,)) if channels > 1 else None
        arrays = [None if t is None else t.numpy() for t in (channel, c)]
        with torch.no_grad():
            expected, log_jac = flow.transform(r, c, channel=channel, inverse=True)
        x, prob = sampler.sample(r.numpy(), *arrays)
        assert x.dtype == prob.dtype == r.numpy().dtype
        np.testing.assert_allclose(x, expected, atol=rtol)
        np.testing.assert_allclose(prob, torch.exp(-log_jac), rtol=rtol)
        r_inverse, prob_inverse = sampler.prob(x, *arrays)
        np.testing.assert_allclose(r_inverse, r, atol=rtol)
        np.testing.assert_allclose(prob_inverse, prob, rtol=rtol)


def integrand(x, channel):
    return torch.exp(-10 * (x - 0.4).square().sum(dim=1))


@pytest.mark.parametrize("dtype, rtol", DTYPES)
@pytest.mark.parametrize("grouping", [False, True])
def test_integrator(tmp_path, grouping, dtype, rtol):
    torch.manual_seed(0)
    integrator = Integrator(
        Integrand(
            integrand,
            3,
            channel_count=4,
            channel_grouping=(
                ChannelGrouping([None, 0, None, None]) if grouping else None
            ),
        ),
        channel_grouping_mode="uniform" if grouping else "none",
        cwnet_kwargs=dict(units=19, activation=nn.LeakyReLU),
        dtype=dtype,
    )
    integrator.train(3)
    randomize(integrator.flow, integrator.cwnet)
    integrator.active_channels_mask[1] = False
    integrator.export(tmp_path / "flow")
    sampler = Sampler(tmp_path / "flow", threads=2)
    assert (sampler.channels, sampler.weight_dims) == (4, 3)

    probs = sampler.channel_probs
    np.testing.assert_allclose(probs.sum(), 1.0)
    dropped = integrator._active_channels_mask_ungrouped().numpy() == 0
    assert np.all((probs == 0) == dropped)
    if grouping:
        assert probs[0] == probs[1]
    r = (np.arange(1000) + 0.5) / 1000
    counts = np.bincount(sampler.select_channels(r), minlength=4)
    np.testing.assert_allclose(counts / 1000, probs, atol=0.0021)
    assert probs[sampler.select_channels([0.0, 1.0])].min() > 0

    channel = torch.randint(0, 4, (600,))
    samples = integrator._get_samples(600)
    alphas = integrator._get_alphas(samples).detach()
    x = samples.x.numpy()
    np.testing.assert_allclose(sampler.channel_weights(x), alphas, atol=rtol)
    prior = torch.rand(600, 4, dtype=dtype)
    samples.alphas_prior = prior
    alphas = integrator._get_alphas(samples).detach()
    alpha = sampler.channel_weights(x, prior.numpy())
    np.testing.assert_allclose(alpha, alphas, atol=rtol)
    assert sampler.channel_weights(x, 0 * prior.numpy()).max() == 0
    _, prob = sampler.prob(x, channel.numpy())
    with torch.no_grad():
        expected = integrator.flow.prob(samples.x, channel=channel)
    np.testing.assert_allclose(prob, expected, rtol=rtol)


def test_without_channel_weight_network(tmp_path):
    single = Integrator(lambda x: x[:, 0], dims=2)
    single.export(tmp_path / "flow")
    assert Sampler(tmp_path / "flow").channels == 1
    multi = Integrator(
        Integrand(integrand, 2, channel_count=3), train_channel_weights=False
    )
    multi.export(tmp_path / "flow")
    sampler = Sampler(tmp_path / "flow")
    assert sampler.weight_dims == 0
    np.testing.assert_allclose(sampler.channel_weights(np.ones((5, 2))), 1 / 3)
    prior = np.random.rand(5, 3)
    np.testing.assert_allclose(sampler.channel_weights(prior, prior), prior)


def test_unsupported_export(tmp_path):
    path = tmp_path / "flow"
    with pytest.raises(ValueError, match="latent space"):
        Flow(2, uniform_latent=False).export(path)
    with pytest.raises(ValueError, match="mapping"):
        Flow(2, mapping=lambda x, inverse: (x, 0.0)).export(path)
    with pytest.raises(ValueError, match="ReLU"):
        Flow(2, activation=nn.Tanh).export(path)
    for cwnet in (MLP(2, 3, activation=nn.Tanh), nn.Linear(2, 3)):
        with pytest.raises(ValueError, match="channel weight network"):
            Integrator(Integrand(integrand, 2, channel_count=3), cwnet=cwnet).export(
                path
            )
    discrete = Integrator(
        Integrand(integrand, 3, channel_count=2, discrete_dims=[4]),
        train_channel_weights=False,
    )
    assert type(discrete.flow) is MixedFlow
    with pytest.raises(ValueError, match="MixedFlow is not supported"):
        discrete.export(path)


def test_errors(tmp_path, monkeypatch):
    path = tmp_path / "flow"
    with pytest.raises(RuntimeError, match="Could not open"):
        Sampler(path)
    Flow(3, dims_c=1, channels=2).export(path)
    sampler = Sampler(path)
    r, c = np.random.rand(4, 3), np.zeros((4, 1))
    with pytest.raises(RuntimeError, match="channels of the samples are missing"):
        sampler.sample(r, c=c)
    with pytest.raises(RuntimeError, match="condition is missing"):
        sampler.sample(r, 0)
    for channel in (-1, 2):
        with pytest.raises(RuntimeError, match=f"There is no channel {channel}"):
            sampler.sample(r, channel, c)
    with pytest.raises(RuntimeError, match="between 0 and 1"):
        sampler.select_channels([0.5, 1.5])
    with pytest.raises(ValueError, match=r"Expected shape \(4, 3\) for the samples"):
        sampler.sample(r[:, :2], 0, c)

    # damaged files
    data = path.read_bytes()
    path.write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="was not written by this version"):
        Sampler(path)
    for damaged in (
        data[:-8],
        data + data[:8],
        data[:40],
        data[:8] + b"\xff" + data[9:],
    ):
        path.write_bytes(damaged)
        with pytest.raises(RuntimeError, match="The file is damaged"):
            Sampler(path)
    monkeypatch.setattr(madnis.sampler, "cpu_library", lambda: None)
    with pytest.raises(RuntimeError, match="without the C\\+\\+ kernels"):
        Sampler(path)


@pytest.mark.parametrize("channels", [1, 5])
def test_generate(tmp_path, channels):
    torch.manual_seed(1)
    integrand = Integrand(
        lambda x, c=None: x[:, 0], 3, channel_count=None if channels == 1 else channels
    )
    integrator = Integrator(integrand)
    randomize(integrator)
    if channels > 1:
        integrator.active_channels_mask[3] = False
        # one of the channels has a very small probability
        variances = torch.tensor([[1.0, 4.0, 1e-12, 1.0, 9.0]]).double()
        integrator.integration_history.store(variances, variances, 0 * variances + 9)
    integrator.export(tmp_path / "flow")
    sampler = Sampler(tmp_path / "flow")
    n = 10000
    x, channel, weight = sampler.generate(n, seed=5)
    counts = np.bincount(channel, minlength=channels)
    if channels > 1:
        assert np.all(np.diff(channel) >= 0)
        assert counts[2] == 2 and counts[3] == 0
        assert counts[[0, 1, 4]] == pytest.approx(n * np.array([1, 2, 3]) / 6, abs=3)

    # compare to the other functions in double precision
    _, prob = sampler.prob(x, channel)
    alpha = sampler.channel_weights(x)[np.arange(n), channel]
    np.testing.assert_allclose(weight, alpha / prob * n / counts[channel], rtol=2e-3)

    # the integral and its error, with enough points in all channels
    if channels > 1:
        variances[0, 2] = 1.0
        integrator.integration_history.store(variances, variances, 0 * variances + 9e9)
        integrator.export(tmp_path / "flow")
    x, channel, weight = Sampler(tmp_path / "flow").generate(n, seed=5)
    integrals = [integral(weight * x[:, 0], channel)]
    for threads, seed in ((3, 5), (1, 6), (1, None), (1, None)):
        sampler = Sampler(tmp_path / "flow", threads=threads)
        x, channel, weight = sampler.generate(n, seed)
        assert x.min() > 0 and x.max() < 1
        integrals.append(integral(weight * x[:, 0], channel))
    for result, error in integrals:
        assert abs(result - 0.5) < 5 * error
    assert integrals[0] == pytest.approx(integrals[1], rel=1e-5)
    assert len({result for result, _ in integrals[1:]}) == 4
    assert integral(weight * x[:, 0])[0] == pytest.approx(integrals[-1][0])


def test_integral():
    # two channels with different numbers of points
    value, channel = np.array([1.0, 3.0, 10.0, 10.0, 16.0]), np.array([0, 0, 1, 1, 1])
    variance = 2 * np.var(value[:2], ddof=1) + 3 * np.var(value[2:], ddof=1)
    result, error = integral(value, channel)
    assert result == pytest.approx(value.mean())
    assert error == pytest.approx(np.sqrt(variance) / 5)
    # the error is not known for a single point
    result, error = integral(value[1:], channel[1:])
    assert result == pytest.approx(value[1:].mean()) and np.isnan(error)
    with pytest.raises(RuntimeError, match="must be positive"):
        integral([])
    with pytest.raises(RuntimeError, match="There is no channel -1"):
        integral(value, channel - 1)
    with pytest.raises(ValueError, match="for channel"):
        integral(value, channel[1:])


def test_generate_errors(tmp_path):
    path = tmp_path / "flow"
    Flow(3, dims_c=1).export(path)
    with pytest.raises(RuntimeError, match="has a condition"):
        Sampler(path).generate(10)
    integrator = Integrator(
        Integrand(lambda x, c: (x[:, 0], x[:, :1]), 2, channel_count=3, remapped_dim=1)
    )
    integrator.export(path)
    with pytest.raises(RuntimeError, match="input of the channel weights is not x"):
        Sampler(path).generate(10)
    integrator = Integrator(Integrand(lambda x, c: x[:, 0], 2, channel_count=3))
    integrator.export(path)
    with pytest.raises(RuntimeError, match="per channel is needed, so 3"):
        Sampler(path).generate(2)
    assert list(Sampler(path).generate(3)[1]) == [0, 1, 2]
    integrator.active_channels_mask[:] = False
    integrator.export(path)
    with pytest.raises(RuntimeError, match="no channels that are used"):
        Sampler(path).generate(10)


def test_import_without_torch():
    code = "import sys, madnis.sampler; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def check_example(*command):
    """Runs an example and compares the result to the exact integral"""
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    _, integral, _, error = output.split()
    assert float(error) < 1e-5
    assert abs(float(integral) - 0.11848898) < 5 * float(error)


@pytest.fixture(scope="module")
def trained_flow(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("sampler") / "flow.madnis")
    train = INTERFACES / "examples" / "train_torch.py"
    subprocess.run([sys.executable, str(train), path], check=True, capture_output=True)
    return path


def test_python_example(trained_flow):
    check_example(
        sys.executable, str(INTERFACES / "examples" / "example.py"), trained_flow
    )


@pytest.mark.skipif(shutil.which("cmake") is None, reason="needs cmake")
def test_cpp_and_fortran_examples(trained_flow, tmp_path):
    subprocess.run(["cmake", "-S", str(INTERFACES), "-B", str(tmp_path)], check=True)
    subprocess.run(["cmake", "--build", str(tmp_path)], check=True)
    check_example(str(tmp_path / "example_cpp"), trained_flow)
    if (tmp_path / "example_fortran").exists():
        check_example(str(tmp_path / "example_fortran"), trained_flow)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs Rust")
def test_rust_example(trained_flow, tmp_path):
    command = ["cargo", "run", "--release", "--example", "example", "--target-dir"]
    manifest = str(INTERFACES / "rust" / "Cargo.toml")
    command += [str(tmp_path), "--manifest-path", manifest, trained_flow]
    check_example(*command)
