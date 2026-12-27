"""
Coupling flows with an exact symmetry under permutations of identical particles and under rotations
and reflections around the beam.
"""

import math
from typing import Literal

import torch
import torch.nn as nn

from .flow import Distribution, spline_parameters_from_grid
from .mlp import MLP
from .pairs import PairMap
from .splines import rational_quadratic_spline


def _halve(x: torch.Tensor, particles: int) -> tuple[torch.Tensor, ...]:
    """Splits flat variables into those of the particles, shape (n, particles, 3), and the rest"""
    return x[:, : 3 * particles].reshape(-1, particles, 3), x[:, 3 * particles :]


def _limits(dtype: torch.dtype) -> tuple[float, float]:
    eps = torch.finfo(dtype).eps
    return eps, 1 - eps


def cube_to_normal(x: torch.Tensor, particles: int) -> torch.Tensor:
    """
    Map from the unit hypercube with variables (radius, angle, scalar) for every particle to
    normally distributed variables (z_1, z_2, w), on which rotations and permutations act linearly
    """
    low, high = _limits(x.dtype)
    g, s = _halve(x, particles)
    radius = torch.sqrt(-2 * torch.log(g[..., 0].clip(low, high)))
    phi = 2 * math.pi * g[..., 1]
    w = torch.special.ndtri(g[..., 2].clip(low, high))
    g = torch.stack((radius * torch.cos(phi), radius * torch.sin(phi), w), dim=-1)
    return torch.cat((g.flatten(1), torch.special.ndtri(s.clip(low, high))), dim=1)


def normal_to_cube(x: torch.Tensor, particles: int) -> torch.Tensor:
    """Inverse of ``cube_to_normal``"""
    g, s = _halve(x, particles)
    radius = torch.exp(-g[..., :2].square().sum(dim=-1) / 2)
    phi = torch.remainder(torch.atan2(g[..., 1], g[..., 0]) / (2 * math.pi), 1.0)
    g = torch.stack((radius, phi, torch.special.ndtr(g[..., 2])), dim=-1)
    return torch.cat((g.flatten(1), torch.special.ndtr(s)), dim=1)


def _bounded(x: torch.Tensor, cutoff: float) -> torch.Tensor:
    """x / sqrt(1 + x^2 / cutoff^2) for scalars and vectors with the component as last dimension"""
    return x / torch.sqrt(1 + x.square().sum(-1, keepdim=True) / cutoff**2)


class NetworkConditioner(nn.Module):
    """
    Networks for the parameters of a block. They only see scalar products, which do not change
    under rotations and reflections, and the same networks are used for all particles and pairs.
    """

    def __init__(
        self,
        singles: int,
        scalars: int,
        single_scalars: int,
        layers: int,
        units: int,
        cutoff: float = 2.5,
    ):
        super().__init__()
        self.scalars, self.single_scalars, self.cutoff = scalars, single_scalars, cutoff
        self.pair = MLP(5 + singles, units + 1, layers, units, nn.SiLU)
        self.own = MLP(units + 2 + singles, scalars + units + 1, layers, units, nn.SiLU)
        self.single = MLP(
            units + singles, singles * single_scalars, layers, units, nn.SiLU
        )
        # the last layers of MLPs start with zero, but the messages between particles should not
        with torch.no_grad():
            self.pair.layers[-1].weight[:units].normal_(std=1 / units**0.5)

    def forward(self, g: torch.Tensor, s: torch.Tensor):
        """
        Args:
            g: normally distributed variables of the particles that are used as condition, shape
                (n, particles, 3)
            s: other variables that are used as condition, shape (n, singles)
        Returns:
            tuple with

            - scalars for every particle, shape (n, particles, scalars)
            - scalars for the other variables, shape (n, singles, single_scalars)
            - a vector for every particle, which rotates with the event, shape (n, particles, 2)
        """
        n, count, _ = g.shape
        z, w = _bounded(g[..., :2], self.cutoff), _bounded(g[..., 2:], self.cutoff)
        s = _bounded(s[..., None], self.cutoff)[..., 0]
        a = torch.cat((z.square().sum(-1, keepdim=True) / 2 - 1, w), -1)
        ai, aj = [a.unsqueeze(k).expand(n, count, count, 2) for k in (2, 1)]
        product = torch.einsum("nia,nja->nij", z, z)[..., None]
        pairs = torch.cat(
            (ai, aj, product, s[:, None, None].expand(n, count, count, -1)), -1
        )
        off = 1 - torch.eye(count, dtype=g.dtype, device=g.device)[None, :, :, None]
        message = self.pair(pairs) * off / max(count - 1, 1)
        received = message[..., :-1].sum(dim=2)
        out = self.own(torch.cat((a, received, s[:, None].expand(n, count, -1)), -1))
        scalars, context = out[..., : self.scalars], out[..., self.scalars : -1]
        vector = torch.einsum("nij,nja->nia", message[..., -1], z) + z * out[..., -1:]
        single = self.single(torch.cat((context.mean(dim=1), s), -1))
        return scalars, single.reshape(n, -1, self.single_scalars), vector


class OperatorConditioner(nn.Module):
    """
    Parameters of a block as linear combinations of all operators that respect the symmetry, up to
    a given degree (at most three) in the variables z and w with a normal distribution. The
    operators contain the fields z / sqrt(1 + z^2 / cutoff^2), so they are bounded.
    """

    def __init__(
        self,
        singles: int,
        scalars: int,
        single_scalars: int,
        degree: int = 3,
        spline_degree: int = 1,
        cutoff: float = 2.5,
    ):
        super().__init__()
        if singles != 1:
            raise NotImplementedError("operators are only implemented for one scalar")
        self.degree, self.cutoff = degree, cutoff
        with torch.no_grad():
            _, m, order, single, single_order = self.basis(
                torch.randn(4000, 3, 3), torch.randn(4000, 1)
            )
        vector_order = torch.tensor([1, 1, 2, 3, 3, 3, 3])
        self.register_buffer(
            "allowed", (order + vector_order[:, None] <= degree).to(m.dtype)
        )
        self.register_buffer("size", m.square().mean(dim=(0, 1)).sqrt())
        self.register_buffer("single_size", single.square().mean(dim=0).sqrt())
        # splines have many parameters, so they only see operators up to a lower degree
        limits = [
            torch.where(torch.arange(count) < first, degree, spline_degree)[:, None]
            for count, first in ((scalars, 3), (single_scalars, 2))
        ]
        self.register_buffer("mask", (order <= limits[0]).to(m.dtype))
        self.register_buffer("single_mask", (single_order <= limits[1]).to(m.dtype))
        self.c = nn.Parameter(torch.zeros(scalars, m.shape[-1]))
        self.vector_c = nn.Parameter(torch.zeros(7, m.shape[-1]))
        self.single_c = nn.Parameter(torch.zeros(single_scalars, single.shape[-1]))

    def products(self, first, second, third):
        """Products of scalars up to the maximal degree and their degrees"""
        outer = lambda a, b: (a[..., :, None] * b[..., None, :]).flatten(-2)
        square = outer(first, first)
        parts = (
            (0, torch.ones_like(first[..., :1])),
            (1, first),
            (2, second),
            (2, square),
            (3, third),
            (3, outer(first, second)),
            (3, outer(square, first)),
        )
        parts = [(k, part) for k, part in parts if k <= self.degree]
        order = [k for k, part in parts for _ in range(part.shape[-1])]
        return torch.cat([part for _, part in parts], -1), torch.tensor(order)

    def basis(self, g: torch.Tensor, big: torch.Tensor):
        """Vectors and products of scalars for every particle, products of scalars for the rest"""
        z, w, n = g[..., :2], g[..., 2:], g.shape[1]
        z, w, big = [_bounded(a, self.cutoff) for a in (z, w, big)]
        x, y, r2 = z[..., :1], z[..., 1:], z.square().sum(-1, keepdim=True)
        local = torch.cat(
            (
                z,
                w,
                w * z,
                r2,
                w * w,
                w * w * z,
                r2 * z,
                w**3,
                w * r2,
                x * x,
                x * y,
                y * y,
            ),
            -1,
        )
        total = local.sum(dim=1, keepdim=True)
        others, everything = (total - local) / max(n - 1, 1), total[:, 0] / n

        def scalars(a):
            zm, wz = a[..., :2], a[..., 3:5]
            zz, zwz = [(zm * b).sum(-1, keepdim=True) for b in (zm, wz)]
            return (
                a[..., 2:3],
                torch.cat((a[..., 6:7], zz, a[..., 5:6]), -1),
                torch.cat((a[..., 11:13], zwz), -1),
            )

        zm, wz = others[..., :2], others[..., 3:5]
        first, second, third = scalars(others)
        first = torch.cat((w, big[:, None].expand_as(w), first), -1)
        second = torch.cat((r2, (z * zm).sum(-1, keepdim=True), second), -1)
        m, order = self.products(
            first, second, torch.cat((third, (z * wz).sum(-1, keepdim=True)), -1)
        )
        xx, xy, yy = others[..., 13:14], others[..., 14:15], others[..., 15:16]
        tensor = [
            torch.cat(
                (xx * a[..., :1] + xy * a[..., 1:], xy * a[..., :1] + yy * a[..., 1:]),
                -1,
            )
            for a in (z, zm)
        ]
        vectors = torch.stack(
            (z, zm, wz, others[..., 7:9], others[..., 9:11], *tensor), -1
        )
        first, second, third = scalars(everything)
        single, single_order = self.products(torch.cat((first, big), -1), second, third)
        return vectors, m, order, single, single_order

    def forward(self, g: torch.Tensor, s: torch.Tensor):
        """See ``NetworkConditioner.forward``"""
        vectors, m, _, single, _ = self.basis(g, s)
        coefficients = m @ (self.vector_c * self.allowed / self.size).T
        return (
            m @ (self.c * self.mask / self.size).T,
            (single @ (self.single_c * self.single_mask / self.single_size).T)[:, None],
            torch.einsum("niav,niv->nia", vectors, coefficients),
        )


class EquivariantFlow(nn.Module, Distribution):
    """
    Coupling flow on the unit hypercube that respects the symmetry of a cross section exactly. The
    symmetry consists of the permutations of identical particles and of the rotations and
    reflections around the beam.

    Every identical particle has three variables, a radius, an azimuthal angle and a scalar (for
    example the rapidity). Other variables do not change under the symmetry. A split of these
    variables would break the permutations, so every variable gets an auxiliary partner with a
    uniform distribution (2002.07101, 2308.10364). The blocks transform the variables as a
    function of the partners, and then the partners as a function of the variables.

    The first step is a spline for every type of variable that does not depend on anything else and
    that VEGAS can initialize. A fixed rotation mixes every variable with its partner between the
    blocks. It keeps the normal distribution, and without it the training would start at a saddle
    point, because a single block cannot use the correlation of two variables.

    The integrand does not depend on the partners, but they are part of the integration space. The
    first half of the input contains the variables ``(radius, angle, scalar)`` of all particles
    and the other variables, and the second half contains the partners in the same order.
    """

    def __init__(
        self,
        particles: int,
        singles: int = 1,
        blocks: int = 12,
        transform: Literal["affine", "spline"] = "affine",
        conditioner: Literal["operators", "network"] = "operators",
        layers: int = 3,
        units: int = 64,
        degree: int = 3,
        spline_degree: int = 1,
        bins: int = 10,
        max_scale: float = 1.5,
        mixing: float = 0.0,
        pair_map: PairMap | None = None,
        min_bin_width: float = 1e-3,
        min_bin_height: float = 1e-3,
        min_bin_derivative: float = 1e-3,
    ):
        """
        Args:
            particles: number of identical particles. The parameters of the flow do not depend on
                it, so a trained flow can be loaded for another number of particles.
            singles: number of variables that do not change under the symmetry
            blocks: number of coupling blocks
            transform: "affine" for shifts and scales of normally distributed variables, which are
                fast. "spline" for the same blocks followed by RQ splines for the lengths of the
                vectors and for the scalars.
            conditioner: "operators" for linear combinations of all operators up to a given
                degree, "network" for networks that see scalar products of particles and pairs.
                Networks need ``mixing`` (for example 0.4) to learn correlations.
            layers: number of network layers
            units: number of hidden nodes of the networks
            degree: maximal degree of the operators for shifts and scales
            spline_degree: maximal degree of the operators for the parameters of the splines
            bins: number of RQ spline bins
            max_scale: upper limit for the scales of affine blocks
            mixing: angle of a fixed rotation that mixes every variable with its partner
            pair_map: map that spreads the collinear enhancement for all pairs of particles. It
                is the last step from the latent space to the data and trained with the flow. The
                coupling blocks cannot learn this enhancement, because a particle only sees the
                partners of the other particles.
            min_bin_width: minimal width of the spline bins
            min_bin_height: minimal height of the spline bins
            min_bin_derivative: minimal derivative at the spline bin edges
        """
        super().__init__()
        self.particles, self.singles = particles, singles
        self.dims_in = 2 * (3 * particles + singles)
        self.transform_type, self.max_scale, self.bins = transform, max_scale, bins
        if transform not in ("affine", "spline"):
            raise ValueError(f"Unknown transform {transform}")
        if pair_map is not None and pair_map.particles != particles:
            raise ValueError("The pair map has a different number of particles")
        self.mixing, self.pair_map = mixing, pair_map
        self.limits = min_bin_width, min_bin_height, min_bin_derivative
        # affine steps: a scale for the vector, a shift and a scale for the scalar
        # spline steps: splines for the length of the vector and for the scalar
        splines = 0 if transform == "affine" else 3 * bins + 1
        outputs = 3 + 2 * splines, 2 + splines
        if conditioner == "network":
            make = lambda: NetworkConditioner(singles, *outputs, layers, units)
        elif conditioner == "operators":
            make = lambda: OperatorConditioner(singles, *outputs, degree, spline_degree)
        else:
            raise ValueError(f"Unknown conditioner {conditioner}")
        self.subnets = nn.ModuleList([make() for _ in range(blocks)])
        # splines for the radius, angle and scalar of the particles and the other variables. The
        # angle has a uniform distribution, so its spline is not used.
        self.marginal = nn.Parameter(torch.zeros(3 + singles, 3 * bins + 1))

    def _mix(self, halves: list[torch.Tensor], sign: float) -> list[torch.Tensor]:
        """Rotation of variables and partners, which keeps the normal distribution"""
        if self.mixing == 0.0:
            return halves
        c, s = math.cos(self.mixing), sign * math.sin(self.mixing)
        return [c * halves[0] + s * halves[1], c * halves[1] - s * halves[0]]

    def _spline(self, x: torch.Tensor, parameters: torch.Tensor, inverse: bool):
        w, h, d = parameters.split((self.bins, self.bins, self.bins + 1), dim=-1)
        width, height, derivative = self.limits
        return rational_quadratic_spline(
            x,
            w,
            h,
            d,
            inverse,
            min_bin_width=width,
            min_bin_height=height,
            min_derivative=derivative,
        )

    def _particle_marginals(self) -> torch.Tensor:
        fixed = self.marginal.new_tensor([[1.0], [0.0], [1.0]])
        return (self.marginal[:3] * fixed).repeat(self.particles, 1)

    def _marginal_step(self, x: torch.Tensor, inverse: bool):
        """Splines for the radius and the scalar of the particles and for the other variables"""
        parameters = torch.cat((self._particle_marginals(), self.marginal[3:]))
        return self._spline(x, parameters.expand(len(x), -1, -1), inverse)

    def _pair_step(self, x: torch.Tensor, inverse: bool):
        """Map for the distances of all pairs of particles"""
        g, s = _halve(cube_to_normal(x, self.particles), self.particles)
        g, jac = self.pair_map(g, inverse)
        x = torch.cat((g.flatten(1), s), dim=1)
        return normal_to_cube(x, self.particles), jac

    def _spline_step(self, x: torch.Tensor, conditions: tuple, inverse: bool):
        """Splines for the length of the vectors and for the scalars, all on the unit interval"""
        parameters, single = conditions
        g, s = _halve(x, self.particles)
        low, high = _limits(x.dtype)
        r2 = g[..., :2].square().sum(-1, keepdim=True).clip(min=low)
        y = torch.cat((torch.exp(-r2 / 2), torch.special.ndtr(g[..., 2:])), dim=-1)
        y, jac = self._spline(
            y.clip(low, high), parameters.unflatten(-1, (2, -1)), inverse
        )
        s = torch.special.ndtr(s).clip(low, high)
        s, single_jac = self._spline(s, single, inverse)
        y, s = y.clip(low, high), s.clip(low, high)
        z = g[..., :2] * torch.sqrt(-2 * torch.log(y[..., :1]) / r2)
        g = torch.cat((z, torch.special.ndtri(y[..., 1:])), dim=-1)
        x = torch.cat((g.flatten(1), torch.special.ndtri(s)), dim=1)
        return x, jac.sum((1, 2)) + single_jac.sum(1)

    def _affine_step(self, x: torch.Tensor, conditions: tuple, inverse: bool):
        """Shifts and scales in the variables with a normal distribution"""
        scalars, single, shift = conditions
        shift = torch.cat((shift, scalars[..., 1:2]), -1).flatten(1)
        shift = torch.cat((shift, single[..., 0]), dim=1)
        # both components of a vector have the same scale
        scale = torch.cat((scalars[..., :1], scalars[..., ::2]), -1).flatten(1)
        scale = torch.cat((scale, single[..., 1]), dim=1)
        scale = self.max_scale * torch.tanh(scale / self.max_scale)
        jac = scale.sum(1)
        if inverse:
            y, jac = (x - shift) * torch.exp(-scale), -jac
        else:
            y = x * torch.exp(scale) + shift
        # Jacobian of the variables on the unit hypercube
        return y, jac + (x.square() - y.square()).sum(1) / 2

    def _block(self, k: int, x: torch.Tensor, other: torch.Tensor, inverse: bool):
        """Transforms one half of the variables as a function of the other half"""
        g, s = _halve(other, self.particles)
        scalars, single, vector = self.subnets[k](g, s)
        steps = [(self._affine_step, (scalars[..., :3], single[..., :2], vector))]
        if self.transform_type == "spline":
            steps.append((self._spline_step, (scalars[..., 3:], single[..., 2:])))
        total = 0.0
        for step, conditions in reversed(steps) if inverse else steps:
            x, jac = step(x, conditions, inverse)
            total = total + jac
        return x, total

    def transform(self, x, c=None, channel=None, inverse: bool = False):
        """
        Transforms the input data into the latent space or back, see ``Flow.transform``.
        Conditions and channels are not supported.
        """
        if c is not None or channel is not None:
            raise NotImplementedError("EquivariantFlow has no conditions or channels")
        halves, jac = list(x.chunk(2, dim=1)), 0.0
        if not inverse:
            if self.pair_map is not None:
                halves[0], jac = self._pair_step(halves[0], False)
            halves[0], first_jac = self._marginal_step(halves[0], False)
            jac = jac + first_jac.sum(1)
        halves = [cube_to_normal(h, self.particles) for h in halves]
        order = range(len(self.subnets))
        for k in reversed(order) if inverse else order:
            if k % 2 == 0 and not inverse:
                halves = self._mix(halves, 1.0)
            i = (
                1 - k % 2
            )  # the partners of data points know nothing yet, so they go first
            halves[i], block_jac = self._block(k, halves[i], halves[1 - i], inverse)
            jac = jac + block_jac
            if k % 2 == 0 and inverse:
                halves = self._mix(halves, -1.0)
        halves = [normal_to_cube(h, self.particles) for h in halves]
        if inverse:
            halves[0], last_jac = self._marginal_step(halves[0], True)
            jac = jac + last_jac.sum(1)
            if self.pair_map is not None:
                halves[0], last_jac = self._pair_step(halves[0], True)
                jac = jac + last_jac
        return torch.cat(halves, dim=1), jac

    def log_prob(self, x, c=None, channel=None) -> torch.Tensor:
        """Computes the log-probabilities of the input data, see ``Distribution.log_prob``"""
        return self.transform(x, c, channel)[1]

    def prob(self, x, c=None, channel=None) -> torch.Tensor:
        """Computes the probabilities of the input data, see ``Distribution.prob``"""
        log_prob = self.log_prob(x, c, channel)
        # a probability that is rounded to zero would give infinite gradients
        limit = 0.9 * math.log(torch.finfo(x.dtype).max)
        return log_prob.clip(min=-limit, max=limit).exp()

    def sample(
        self,
        n: int,
        c=None,
        channel=None,
        return_log_prob: bool = False,
        return_prob: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """Draws samples, see ``Distribution.sample``"""
        z = torch.rand((n, self.dims_in), device=device, dtype=dtype)
        x, jac = self.transform(z, c, channel, True)
        extra = ((-jac,) if return_log_prob else ()) + (
            (torch.exp(-jac),) if return_prob else ()
        )
        return (x, *extra) if extra else x

    def refresh(self, x: torch.Tensor) -> torch.Tensor:
        """
        Replaces the partners by new random numbers. The weighted distribution of the partners is
        uniform and independent of the other variables, so buffered samples stay correct.
        """
        half = self.dims_in // 2
        return torch.cat((x[:, :half], torch.rand_like(x[:, half:])), dim=1)

    def init_with_grid(self, grid: torch.Tensor):
        """
        Initializes the flow using a VEGAS grid. The grids of identical particles are averaged,
        and the angles and the partners start without a transformation.

        Args:
            grid: edges of the VEGAS grid bins with shape (dims_in, vegas_bins+1)
        """
        d = 3 * self.particles
        particles = grid[:d].reshape(self.particles, 3, -1).mean(dim=0)
        particles[1] = torch.linspace(0, 1, grid.shape[-1]).to(grid)
        parameters = spline_parameters_from_grid(
            torch.cat((particles, grid[d : d + self.singles])), self.bins, *self.limits
        )
        parameters[1] = 0.0
        with torch.no_grad():
            self.marginal.copy_(parameters)
