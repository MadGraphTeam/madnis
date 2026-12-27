"""
Map that spreads the collinear enhancement of a cross section, with an exact permutation symmetry
"""

import math

import torch
import torch.nn as nn

from .flow import spline_parameters_from_grid
from .splines import rational_quadratic_spline


class PairMap(nn.Module):
    """
    Coordinates that spread the collinear enhancement of a cross section, for all pairs of
    identical particles at once. The map can be the last step of an ``EquivariantFlow``, which
    trains it, or a part of the integrand for any other flow.

    It moves the particles in the plane of rapidity y and azimuthal angle phi as a function of
    their distances r. In the direction from the data to the latent space,

        x_i -> x_i + sum_j (x_i - x_j) / r_ij * u(r_ij),     x_i = (y_i, phi_i),

    so close particles are pushed apart. The map respects permutations, rotations, reflections and
    shifts of the rapidity.

    The displacement is the gradient of a pair potential U with U' = u. The Jacobian is therefore a
    symmetric matrix, and the map can be inverted if all its eigenvalues are positive. The smallest
    eigenvalue of n particles is at least 1 + n min(u'), so the map uses

        u(r) = bound / n * (reach * S(r / reach) - r)

    with a monotonic RQ spline S, which gives u' > -bound / n. The displacement vanishes for
    distances larger than ``reach``, and pi is the largest value without a jump in the angle.

    The start is the scale symmetry of the collinear limit. The density of pairs goes like
    dr^2 / r^2 between ``cut`` and ``onset`` and is flat for larger distances, and the map makes it
    flat everywhere.
    """

    def __init__(
        self,
        particles: int,
        rapidity_scale: float = 1.0,
        cut: float = 0.4,
        onset: float = 1.0,
        reach: float = math.pi,
        bins: int = 12,
        bound: float = 0.9,
        max_particles: int | None = None,
        min_bin_width: float = 1e-3,
        min_bin_height: float = 1e-3,
        min_bin_derivative: float = 1e-3,
    ):
        """
        Args:
            particles: number of identical particles
            rapidity_scale: rapidity in units of the scalar variable of a particle
            cut: minimal distance of two particles. Points below it are squeezed.
            onset: distance where the collinear enhancement starts
            reach: distance above which the particles do not move
            bins: number of RQ spline bins
            bound: limit for the negative eigenvalues, has to be smaller than one
            max_particles: largest number of particles for which the same parameters can be used,
                by default ``particles``
            min_bin_width: minimal width of the spline bins
            min_bin_height: minimal height of the spline bins
            min_bin_derivative: minimal derivative at the spline bin edges
        """
        super().__init__()
        largest = max_particles or particles
        if not 0 < bound < 1 or largest < particles:
            raise ValueError("The map cannot be inverted with these limits")
        self.particles, self.rapidity_scale = particles, rapidity_scale
        self.reach, self.bins, self.strength = reach, bins, bound / largest
        self.limits = min_bin_width, min_bin_height, min_bin_derivative
        self.register_buffer(
            "pairs", torch.triu_indices(particles, particles, 1), persistent=False
        )
        start = self.collinear_spline(cut, onset)
        # the parameters are linear in products of the lengths of the two transverse vectors
        self.coefficients = nn.Parameter(
            torch.cat((start[None], torch.zeros(2, 3 * bins + 1)))
        )

    def collinear_spline(self, cut: float, onset: float) -> torch.Tensor:
        """Spline for a pair with the density of the collinear limit"""
        r = torch.linspace(0, self.reach, 20001, dtype=torch.float64)
        density = torch.where(r < onset, (onset / r.clip(min=cut)) ** 2, 1.0) * (
            r >= cut
        )
        area = torch.cumulative_trapezoid(2 * r * density, r)
        area = torch.cat((area.new_zeros(1), area)) * (self.reach**2 / area[-1])
        # two particles move by the same amount, and the bound limits how much they can approach
        slope = torch.diff((area.sqrt() - r) / 2) / torch.diff(r) / self.strength + 1
        s = torch.cumsum(slope.clip(min=0.0), 0)
        s = torch.cat((s.new_zeros(1), s)) / s[-1]
        k = torch.linspace(0, 1, 129, dtype=torch.float64)
        index = torch.searchsorted(s, k).clip(1, len(s) - 1)
        s0, s1 = s[index - 1], s[index]
        grid = (index - 1 + ((k - s0) / (s1 - s0).clip(min=1e-12)).clip(0, 1)) / (
            len(s) - 1
        )
        grid[0], grid[-1] = 0.0, 1.0
        grid = grid[None].to(torch.get_default_dtype())
        return spline_parameters_from_grid(grid, self.bins, *self.limits)[0]

    def displacement(self, r: torch.Tensor, parameters: torch.Tensor):
        """u(r) and its derivative"""
        inside = r < self.reach
        x = torch.where(inside, r, 0.5 * self.reach) / self.reach
        w, h, d = parameters.split((self.bins, self.bins, self.bins + 1), dim=-1)
        width, height, derivative = self.limits
        s, log_slope = rational_quadratic_spline(
            x,
            w,
            h,
            d,
            False,
            min_bin_width=width,
            min_bin_height=height,
            min_derivative=derivative,
        )
        u = self.strength * self.reach * (s - x)
        return torch.where(inside, u, 0.0), torch.where(
            inside, self.strength * (log_slope.exp() - 1), 0.0
        )

    def spline_parameters(self, length2: torch.Tensor) -> torch.Tensor:
        """Parameters for all pairs as a function of the squared lengths of the transverse vectors"""
        a = length2 / 2 - 1
        a = a / torch.sqrt(1 + a.square())
        first, second = a[:, self.pairs[0]], a[:, self.pairs[1]]
        return (
            self.coefficients[0]
            + (first + second)[..., None] * self.coefficients[1]
            + (first * second)[..., None] * self.coefficients[2]
        )

    def shift(self, y: torch.Tensor, phi: torch.Tensor, parameters: torch.Tensor):
        """Displacements of all particles and the matrix of their derivatives"""
        n, (i, j) = self.particles, self.pairs
        dy, dphi = y[:, i] - y[:, j], phi[:, i] - phi[:, j]
        dphi = torch.remainder(dphi + math.pi, 2 * math.pi) - math.pi
        r = torch.sqrt(dy.square() + dphi.square() + torch.finfo(y.dtype).eps ** 2)
        u, du = self.displacement(r, parameters)
        e = torch.stack((dy, dphi), dim=-1) / r[..., None]
        move = y.new_zeros(len(y), n, 2)
        move = move.index_add(1, i, u[..., None] * e).index_add(1, j, -u[..., None] * e)
        # second derivatives of the potential of a pair
        across = (u / r)[..., None, None]
        h = across * torch.eye(2, dtype=y.dtype, device=y.device)
        h = h + (du[..., None, None] - across) * e[..., :, None] * e[..., None, :]
        matrix = y.new_zeros(len(y), n * n, 2, 2)
        matrix = matrix.index_add(1, i * n + i, h).index_add(1, j * n + j, h)
        matrix = matrix.index_add(1, i * n + j, -h).index_add(1, j * n + i, -h)
        matrix = (
            matrix.reshape(-1, n, n, 2, 2).transpose(2, 3).reshape(-1, 2 * n, 2 * n)
        )
        return move, matrix + torch.eye(2 * n, dtype=y.dtype, device=y.device)

    @torch.no_grad()
    def solve(self, y: torch.Tensor, phi: torch.Tensor, parameters: torch.Tensor):
        """Inverts the map with Newton's method, which minimizes a convex function"""
        target = torch.stack((y, phi), dim=-1)
        solution, todo = target.clone(), torch.arange(len(y), device=y.device)

        def equation(x, points):
            move, matrix = self.shift(x[..., 0], x[..., 1], parameters[points])
            rest = x + move - target[points]
            return x, rest, matrix, rest.square().sum((1, 2))

        tolerance = (1e3 * torch.finfo(y.dtype).eps) ** 2
        now = equation(target, todo)
        for _ in range(100):
            unsolved = now[3] > tolerance
            solution[todo[~unsolved]] = now[0][~unsolved]
            todo, now = todo[unsolved], [a[unsolved] for a in now]
            if len(todo) == 0:
                return solution
            x, rest, matrix, size = now
            step = torch.linalg.solve(matrix, rest.flatten(1)).reshape(rest.shape)
            # shorten the step of every point until its equation is solved better than before
            now = [a.clone() for a in now]
            left, scale = torch.arange(len(todo), device=y.device), x.new_ones(
                len(todo)
            )
            while len(left) > 0:
                trial = equation(
                    x[left] - scale[:, None, None] * step[left], todo[left]
                )
                good = (trial[3] <= (1 - 0.2 * scale) * size[left]) | (scale < 1e-6)
                for old, new in zip(now, trial):
                    old[left[good]] = new[good]
                left, scale = left[~good], scale[~good] / 2
        raise RuntimeError(f"The pair map was not inverted for {len(todo)} points")

    def forward(self, g: torch.Tensor, inverse: bool = False):
        """
        Args:
            g: normally distributed variables (z_1, z_2, w) of the particles, shape
                (n, particles, 3)
            inverse: if True, the map is evaluated from the latent space to the data
        Returns:
            the new variables and the logarithm of the Jacobian determinant, relative to the normal
            distribution
        """
        if inverse and g.dtype != torch.float64:
            # small distances need more digits than single precision has
            weights = {name: p.double() for name, p in self.named_parameters()}
            out, jac = torch.func.functional_call(self, weights, (g.double(), True))
            return out.to(g.dtype), jac.to(g.dtype)
        y, phi = self.rapidity_scale * g[..., 2], torch.atan2(g[..., 1], g[..., 0])
        length2 = g[..., :2].square().sum(dim=-1)
        parameters = self.spline_parameters(length2)
        if inverse:
            x = self.solve(y, phi, parameters)
            matrix = self.shift(x[..., 0], x[..., 1], parameters)[1]
        else:
            move, matrix = self.shift(y, phi, parameters)
            x = torch.stack((y, phi), dim=-1) + move
        jac = 2 * torch.linalg.cholesky(matrix).diagonal(dim1=1, dim2=2).log().sum(1)
        w, length = x[..., 0] / self.rapidity_scale, length2.sqrt()
        out = torch.stack(
            (length * x[..., 1].cos(), length * x[..., 1].sin(), w), dim=-1
        )
        change = (g[..., 2].square() - w.square()).sum(1) / 2
        return out, (-jac if inverse else jac) + change
