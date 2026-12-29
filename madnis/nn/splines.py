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
    num_bins = unnormalized_widths.shape[-1]

    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = (right - left) * torch.cumsum(widths, dim=-1)[..., :-1] + left
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=left)
    cumwidths = F.pad(cumwidths, pad=(0, 1), mode="constant", value=right)
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = (min_derivative + F.softplus(unnormalized_derivatives)) / (
        min_derivative + math.log(2)
    )

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = (top - bottom) * torch.cumsum(heights, dim=-1)[..., :-1] + bottom
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=bottom)
    cumheights = F.pad(cumheights, pad=(0, 1), mode="constant", value=top)
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    # only compare to the inner bin edges, so that the index is always between 0 and num_bins - 1
    inner_edges = (cumheights if inverse else cumwidths)[..., 1:-1]
    bin_idx = torch.sum(inputs[..., None] >= inner_edges, dim=-1, keepdim=True)

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)

        discriminant = b.pow(2) - 4 * a * c
        # assert (discriminant >= 0).all()

        root = (2 * c) / (-b - torch.sqrt(discriminant))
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
        theta = (inputs - input_cumwidths) / input_bin_widths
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
