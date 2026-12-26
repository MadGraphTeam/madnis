"""
Functions to find integrable singularities and to build integrands with one channel for each of them
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..nn.singular_maps import SingularityMap, smallest_distance
from .integrand import Integrand


@dataclass
class Singularity:
    """
    Singularity found by ``find_singularities``

    Args:
        dim: dimension in which the integrand diverges
        position: median position, exactly 0 or 1 for a singularity at an edge
        exponent: median exponent ``a`` of the divergence ``|x-c|**-a``
        fixed: whether the position is the same for all values of the other variables
        points: points on the scanned lines, shape (lines, d). The entry for the dimension
            ``dim`` is the position of the singularity.
        exponents: exponents for all lines, shape (lines, )
    """

    dim: int
    position: float
    exponent: float
    fixed: bool
    points: torch.Tensor
    exponents: torch.Tensor


def _on_line(
    integrand: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dim: int,
    values: torch.Tensor,
) -> torch.Tensor:
    """Absolute integrand for different values of x_dim, shape (lines, values)"""
    lines, count = values.shape
    points = x[:, None, :].repeat(1, count, 1)
    points[:, :, dim] = values
    f = integrand(points.reshape(lines * count, -1)).abs().reshape(lines, count)
    return torch.nan_to_num(f, nan=0.0, posinf=torch.finfo(f.dtype).max)


def find_singularities(
    integrand: Callable[[torch.Tensor], torch.Tensor],
    dims: int,
    lines: int = 32,
    grid: int = 64,
    steps: int = 25,
    threshold: float = 0.05,
    tolerance: float = 1e-10,
    search_dims: list[int] | None = None,
) -> list[Singularity]:
    """
    Searches for integrable singularities. For every dimension, the integrand is evaluated on lines
    through random points with a non-zero integrand. The exponents at both edges follow from the
    integrand at two small distances. Inside of the interval, the largest value on a grid is refined
    until the position of the singularity is known with machine precision. The function has to be
    called with double precision, and it finds at most one singularity per line and dimension
    inside of the interval.

    Args:
        integrand: function of the points with shape (n, dims) that returns the integrand with
            shape (n, )
        dims: number of dimensions
        lines: number of lines per dimension
        grid: number of points on every line for the first step of the search
        steps: number of refinement steps. Each one improves the precision of the position by a
            factor of four, and 25 steps are sufficient for machine precision.
        threshold: smallest exponent that is reported as a singularity
        tolerance: largest spread of the positions between the lines for a fixed singularity
        search_dims: dimensions that are searched. If None, all dimensions are used.
    Returns:
        list of ``Singularity`` objects
    """
    # The exponents follow from the integrand at two distances, which have to be larger than the
    # precision of the position
    near = max(1e-9, 100 / (grid * 4.0**steps))
    far = 100 * near
    log_ratio = math.log(far / near)
    result = []
    for dim in range(dims) if search_dims is None else search_dims:
        x = torch.rand((64 * lines, dims), dtype=torch.float64)
        x = x[integrand(x) != 0][:lines]
        n_lines = len(x)
        if n_lines == 0:
            raise ValueError("The integrand is zero for all sampled points")

        candidates = []
        for edge in (0.0, 1.0):
            distances = torch.tensor([near, far], dtype=torch.float64).expand(
                n_lines, 2
            )
            f = _on_line(integrand, x, dim, (edge - distances).abs())
            candidates.append((torch.full((n_lines,), edge, dtype=torch.float64), f))

        # refine the largest value on a grid by a factor of four in every step
        offset = torch.rand((n_lines, 1), dtype=torch.float64)
        values = (torch.arange(grid, dtype=torch.float64) + offset) / grid
        width = 1 / grid
        for _ in range(steps):
            best = _on_line(integrand, x, dim, values).argmax(dim=1, keepdim=True)
            center = values.gather(1, best)
            shifts = torch.linspace(-1, 1, 9, dtype=torch.float64) * width
            values = (center + shifts).clamp(near, 1 - near)
            width /= 4
        c = center[:, 0]
        distances = torch.tensor([near, far], dtype=torch.float64)
        f = _on_line(integrand, x, dim, (center + distances).clamp(0, 1))
        candidates.append((c, f))

        for position, f in candidates:
            inside = (position > 2 * far) & (position < 1 - 2 * far)
            is_edge = bool(torch.all((position == 0) | (position == 1)))
            exponents = torch.log(f[:, 0] / f[:, 1]) / log_ratio
            valid = exponents.isfinite() & (inside | is_edge)
            if valid.sum() < n_lines / 4:
                continue
            exponent = exponents[valid].median().item()
            if exponent < threshold:
                continue
            points = x[valid].clone()
            points[:, dim] = position[valid]
            spread = (position[valid] - position[valid].median()).abs().median()
            result.append(
                Singularity(
                    dim=dim,
                    position=position[valid].median().item(),
                    exponent=exponent,
                    fixed=spread.item() < tolerance,
                    points=points,
                    exponents=exponents[valid],
                )
            )
    return result


def implicit_center(
    surface: Callable[[torch.Tensor], torch.Tensor], dim: int, steps: int = 60
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Builds the position function of a ``SingularityMap`` for a surface D(x)=0 without explicit
    solution, using a bisection. Lines in the direction of the given dimension must cross the
    surface at most once. If there is no crossing, the edge with the smaller value of |D| is used.

    Args:
        surface: function D that is zero at the singularity, with x, shape (n, d), as argument
        dim: dimension that is mapped
        steps: number of bisection steps
    Returns:
        function of x that returns the position of the singularity in the given dimension
    """

    @torch.no_grad()
    def center(x: torch.Tensor) -> torch.Tensor:
        def evaluate(value: torch.Tensor) -> torch.Tensor:
            point = x.clone()
            point[:, dim] = value
            return surface(point)

        low, high = torch.zeros_like(x[:, 0]), torch.ones_like(x[:, 0])
        d_low, d_high = evaluate(low), evaluate(high)
        crossing = d_low * d_high <= 0
        edge = torch.where(d_low.abs() < d_high.abs(), low, high)
        for _ in range(steps):
            middle = (low + high) / 2
            left = evaluate(middle) * d_low > 0
            low, high = torch.where(left, middle, low), torch.where(left, high, middle)
        return torch.where(crossing, (low + high) / 2, edge)

    return center


def refine_center(
    integrand: Callable[[torch.Tensor], torch.Tensor],
    center: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    exponent: float,
    distances: tuple[float, ...] = (1e-1, 2e-2, 2e-3, 2e-5),
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Improves an approximate position function of a ``SingularityMap``, for example from a
    regression of the positions found by ``find_singularities``. For an integrand that diverges like
    ``|x-c|**-a``, the function ``|f|**(-1/a)`` is proportional to the distance to the singularity.
    Its values for one point on each side give the position between them, and this is repeated for
    decreasing distances. The integrand is evaluated twice per distance for every point.

    Args:
        integrand: function to be integrated, with x, shape (n, d), as argument
        center: function of x that returns the approximate position. It must not depend on the
            given dimension.
        dim: dimension that is mapped
        exponent: exponent ``a`` of the divergence
        distances: distances between the points and the current position. The first one has to be
            larger than the largest error of the approximate position. The error after each step is
            proportional to the square of the distance, and it has to be smaller than the next
            distance. If the regular part of the integrand varies fast, use more steps.
    Returns:
        function of x that returns the position of the singularity in the given dimension
    """

    @torch.no_grad()
    def refined(x: torch.Tensor) -> torch.Tensor:
        def evaluate(value: torch.Tensor) -> torch.Tensor:
            point = x.clone()
            point[:, dim] = value
            return integrand(point).abs() ** (-1 / exponent)

        position = center(x)
        for distance in distances:
            low = (position - distance).clamp(min=0)
            high = (position + distance).clamp(max=1)
            f_low, f_high = evaluate(low), evaluate(high)
            new = (low * f_high + high * f_low) / (f_low + f_high)
            position = torch.where(new.isfinite(), new, position)
        return position

    return refined


def surfaces_integrand(
    integrand: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    mappings: list[SingularityMap],
    dims: int,
) -> Integrand:
    """
    Builds a multi-channel integrand with one channel for each of several singular surfaces. The
    prior channel weights are the normalized densities of the mappings. Hence, the weight of each
    channel vanishes at the singularities of all other channels. The trained channel weights
    multiply them with finite factors, so this remains true during the training.

    Args:
        integrand: function that returns the integrand with shape (n, ). Its arguments are x,
            shape (n, dims), and the distances to all surfaces, shape (n, channels).
        mappings: mappings with one mapped dimension each
        dims: number of dimensions
    Returns:
        multi-channel ``Integrand``
    """

    def function(z: torch.Tensor, channels: torch.Tensor):
        x, own_distance, log_det = z.clone(), z[:, 0].clone(), z[:, 0].clone()
        for i, mapping in enumerate(mappings):
            mask = channels == i
            x[mask], u, log_det[mask] = mapping.generate(z[mask])
            own_distance[mask] = u[:, 0]
        distances, log_probs = [], []
        for i, mapping in enumerate(mappings):
            (dim,) = mapping.centers
            u = x[:, dim] - mapping.center(dim, x)
            u = torch.where(channels == i, own_distance, u)
            r = u.abs().clamp(min=smallest_distance(u.dtype))
            u = torch.copysign(r, u)
            distances.append(u)
            log_probs.append(mapping.log_prob(x, u[:, None]))
        alphas = torch.stack(log_probs, dim=1).softmax(dim=1)
        return integrand(x, torch.stack(distances, dim=1)) * log_det.exp(), x, alphas

    return Integrand(
        function,
        input_dim=dims,
        channel_count=len(mappings),
        remapped_dim=dims,
        has_channel_weight_prior=True,
    )


def point_integrand(
    integrand: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    position: list[float],
    exponent: float,
) -> Integrand:
    """
    Builds a multi-channel integrand for a singularity ``|x-c|**-a`` at an isolated point. The unit
    hypercube is divided into pyramids that connect the point to each of the 2d faces, with one
    channel per pyramid. The first variable is the distance to the point relative to the distance
    to the face. Its Jacobian cancels the singularity for ``a <= d - 1``, and a power mapping is
    used for stronger singularities.

    Args:
        integrand: function that returns the integrand with shape (n, ). Its arguments are x
            and the vector x-c, both with shape (n, d).
        position: position of the singularity
        exponent: exponent of the singularity, smaller than the number of dimensions d
    Returns:
        multi-channel ``Integrand``
    """
    dims = len(position)
    p = max(0.0, exponent - (dims - 1))

    def function(z: torch.Tensor, channels: torch.Tensor):
        c = torch.as_tensor(position, dtype=z.dtype, device=z.device)
        axis, upper = channels // 2, (channels % 2).to(z.dtype)
        t = (z[:, 0] ** (1 / (1 - p))).clamp(min=smallest_distance(z.dtype))
        # point on the face of the hypercube, where the coordinate "axis" is zero or one
        index = torch.arange(dims, device=z.device).expand(len(z), dims)
        others = index[index != axis[:, None]].reshape(len(z), dims - 1)
        face = z.scatter(1, others, z[:, 1:]).scatter(1, axis[:, None], upper[:, None])
        distances = t[:, None] * (face - c)
        det = (upper - c[axis]).abs() * t ** (dims - 1 + p) / (1 - p)
        x = (c + distances).clamp(0, 1)
        alphas = F.one_hot(channels, 2 * dims).to(z.dtype)
        return integrand(x, distances) * det, x, alphas

    return Integrand(
        function,
        input_dim=dims,
        channel_count=2 * dims,
        remapped_dim=dims,
        has_channel_weight_prior=True,
    )
