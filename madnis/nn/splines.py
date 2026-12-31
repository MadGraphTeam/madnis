import math

import torch
import torch.nn.functional as F


def unconstrained_rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    inverse: bool = False,
    left: float = 0.0,
    right: float = 1.0,
    bottom: float = 0.0,
    top: float = 1.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Unconstrained rational quadratic spline transformations as introduced in 1906.04032.
    Points outside the bounds are mapped onto themselves.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        unnormalized_derivatives: unnormalized derivatives at spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        left: lower bound of inputs
        right: upper bound of inputs
        bottom: lower bound of outputs
        top: upper bound of outputs
        min_bin_width: minimal bin width
        min_bin_height: minimal bin height
        min_derivative: minimal derivative at bin edges
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    low, high = (bottom, top) if inverse else (left, right)
    # The spline is evaluated for all points, with the outside points clamped to the interval,
    # and torch.where selects the result. In contrast to boolean indexing, the shapes do not
    # depend on the data, so that the function can be compiled.
    inside = torch.all((inputs >= low) & (inputs <= high), dim=-1, keepdim=True)
    outputs, logabsdet = rational_quadratic_spline(
        inputs=inputs.clamp(low, high),
        unnormalized_widths=unnormalized_widths,
        unnormalized_heights=unnormalized_heights,
        unnormalized_derivatives=unnormalized_derivatives,
        inverse=inverse,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
    )
    return torch.where(inside, outputs, inputs), torch.where(inside, logabsdet, 0.0)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """
    Softmax over the last dimension. On CPUs, the implementation in torch is slow if this dimension
    is small, like for the bins of a spline.

    Args:
        x: input tensor, shape (..., n)
    Returns:
        normalized tensor, shape (..., n)
    """
    if x.device.type != "cpu":
        return F.softmax(x, dim=-1)
    # the result does not depend on the maximum, it only prevents an overflow
    x = torch.exp(x - x.detach().amax(dim=-1, keepdim=True))
    return x / x.sum(dim=-1, keepdim=True)


def bin_edges(
    unnormalized_sizes: torch.Tensor, low: float, high: float, min_size: float
) -> torch.Tensor:
    """
    Computes the bin edges of a spline.

    Args:
        unnormalized_sizes: unnormalized bin sizes, shape (..., n_bins)
        low: position of the first bin edge
        high: position of the last bin edge
        min_size: minimal bin size
    Returns:
        bin edges, shape (..., n_bins + 1)
    """
    num_bins = unnormalized_sizes.shape[-1]
    sizes = min_size + (1 - min_size * num_bins) * softmax(unnormalized_sizes)
    edges = (high - low) * torch.cumsum(sizes, dim=-1)[..., :-1] + low
    edges = F.pad(edges, pad=(1, 0), mode="constant", value=low)
    return F.pad(edges, pad=(0, 1), mode="constant", value=high)


def rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    inverse: bool = False,
    left: float = 0.0,
    right: float = 1.0,
    bottom: float = 0.0,
    top: float = 1.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Constrained rational quadratic spline transformations as introduced in 1906.04032.
    The input points have to be within the spline boundaries.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        unnormalized_derivatives: unnormalized derivatives at spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        left: lower bound of inputs
        right: upper bound of inputs
        bottom: lower bound of outputs
        top: upper bound of outputs
        min_bin_width: minimal bin width
        min_bin_height: minimal bin height
        min_derivative: minimal derivative at bin edges
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    cumwidths = bin_edges(unnormalized_widths, left, right, min_bin_width)
    cumheights = bin_edges(unnormalized_heights, bottom, top, min_bin_height)

    # only compare to the inner bin edges, so that the index is always between 0 and num_bins - 1
    inner_edges = (cumheights if inverse else cumwidths)[..., 1:-1]
    bin_idx = torch.sum(inputs[..., None] >= inner_edges, dim=-1, keepdim=True)

    # everything else is only computed for the selected bin
    def select(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lower = values.gather(-1, bin_idx).squeeze(-1)
        upper = values.gather(-1, bin_idx + 1).squeeze(-1)
        return lower, upper

    input_cumwidths, next_cumwidths = select(cumwidths)
    input_cumheights, next_cumheights = select(cumheights)
    input_bin_widths = next_cumwidths - input_cumwidths
    input_heights = next_cumheights - input_cumheights
    input_delta = input_heights / input_bin_widths

    derivative_norm = min_derivative + math.log(2)
    input_derivatives, input_derivatives_plus_one = [
        (min_derivative + F.softplus(d)) / derivative_norm
        for d in select(unnormalized_derivatives)
    ]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)

        # The discriminant can only be negative because of rounding errors. There are two equivalent
        # expressions for the solution. The choice avoids differences between similar numbers
        discriminant = (b.pow(2) - 4 * a * c).clamp(min=torch.finfo(b.dtype).tiny)
        sqrt = torch.sqrt(discriminant)
        positive = b >= 0
        root = torch.where(positive, 2 * c, sqrt - b) / torch.where(
            positive, -b - sqrt, 2 * a
        )
        root = root.clamp(0.0, 1.0)
        outputs = root * input_bin_widths + input_cumwidths

        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, -logabsdet
    else:
        theta = ((inputs - input_cumwidths) / input_bin_widths).clamp(0.0, 1.0)
        theta_one_minus_theta = theta * (1 - theta)

        numerator = input_heights * (
            input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
        )
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        outputs = input_cumheights + numerator / denominator

        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * theta.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - theta).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, logabsdet


def quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_densities: torch.Tensor,
    inverse: bool = False,
    low: float = 0.0,
    high: float = 1.0,
    min_bin_width: float = 1e-3,
    min_density: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quadratic spline transformations as introduced in 1808.03856. The density is continuous and
    linear in every bin. The input points have to be within the spline boundaries.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_densities: logarithm of the unnormalized density at the spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        low: lower bound of inputs and outputs
        high: upper bound of inputs and outputs
        min_bin_width: minimal bin width, relative to the size of the interval
        min_density: minimal density, relative to a uniform distribution
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    num_bins = unnormalized_widths.shape[-1]
    inputs = (inputs - low) / (high - low)
    widths = softmax(unnormalized_widths)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    densities = torch.exp(
        unnormalized_densities
        - unnormalized_densities.detach().amax(dim=-1, keepdim=True)
    )
    area = (densities[..., :-1] + densities[..., 1:]) / 2 * widths
    densities = min_density + (1 - min_density) * densities / area.sum(
        dim=-1, keepdim=True
    )
    heights = (densities[..., :-1] + densities[..., 1:]) / 2 * widths

    x_edges = F.pad(torch.cumsum(widths, dim=-1)[..., :-1], pad=(1, 0))
    y_edges = F.pad(torch.cumsum(heights, dim=-1)[..., :-1], pad=(1, 0))
    edges = y_edges if inverse else x_edges
    bin_idx = torch.sum(inputs[..., None] >= edges[..., 1:], dim=-1, keepdim=True)
    x_left, y_left, width, d_left, d_right = (
        values.gather(-1, index).squeeze(-1)
        for values, index in (
            (x_edges, bin_idx),
            (y_edges, bin_idx),
            (widths, bin_idx),
            (densities, bin_idx),
            (densities, bin_idx + 1),
        )
    )

    # the density is d_left + slope * alpha for the relative position alpha inside the bin
    slope = d_right - d_left
    if inverse:
        area = (inputs - y_left) / width
        discriminant = d_left.square() + 2 * slope * area
        alpha = 2 * area / (d_left + torch.sqrt(discriminant.clamp(min=0.0)))
        alpha = alpha.clamp(0.0, 1.0)
        outputs = x_left + width * alpha
    else:
        alpha = ((inputs - x_left) / width).clamp(0.0, 1.0)
        outputs = y_left + width * alpha * (d_left + slope * alpha / 2)
    logabsdet = torch.log(d_left + slope * alpha)
    outputs = (low + (high - low) * outputs).clamp(low, high)
    return outputs, -logabsdet if inverse else logabsdet


def affine_spline(
    inputs: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    inverse: bool = False,
    low: float = 0.0,
    high: float = 1.0,
    min_bin_height: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Piecewise affine transformations as introduced in 1808.03856. The density is constant in every
    bin. All bins have the same width, because the gradients for the positions of the bin edges are
    not correct for a discontinuous density. The input points have to be within the spline
    boundaries.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        inverse: if True, perform inverse transformation
        low: lower bound of inputs and outputs
        high: upper bound of inputs and outputs
        min_bin_height: minimal bin height, relative to the size of the interval
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    num_bins = unnormalized_heights.shape[-1]
    inputs = (inputs - low) / (high - low)
    heights = softmax(unnormalized_heights)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    y_edges = F.pad(torch.cumsum(heights, dim=-1)[..., :-1], pad=(1, 0))
    if inverse:
        bin_idx = torch.sum(inputs[..., None] >= y_edges[..., 1:], dim=-1, keepdim=True)
    else:
        bin_idx = (inputs[..., None] * num_bins).long().clamp(max=num_bins - 1)
    y_left = y_edges.gather(-1, bin_idx).squeeze(-1)
    height = heights.gather(-1, bin_idx).squeeze(-1)
    bin_idx = bin_idx.squeeze(-1)
    if inverse:
        outputs = (bin_idx + ((inputs - y_left) / height).clamp(0.0, 1.0)) / num_bins
    else:
        outputs = y_left + height * (inputs * num_bins - bin_idx).clamp(0.0, 1.0)
    logabsdet = torch.log(height * num_bins)
    outputs = (low + (high - low) * outputs).clamp(low, high)
    return outputs, -logabsdet if inverse else logabsdet
