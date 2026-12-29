from collections.abc import Callable
from functools import cache

import torch

# The number of compiled versions per flow is fixed by its architecture (block shapes, sampling and
# density direction, with and without gradients) and does not grow during the training. The default
# limit of 8 is too small for this. Above the limit, torch falls back to eager execution.
RECOMPILE_LIMIT = 256


@cache
def _compiled(func: Callable) -> Callable:
    """Returns the compiled function. The cache makes all blocks and flows share the same code."""
    try:
        return torch.compile(func, recompile_limit=RECOMPILE_LIMIT)
    except TypeError:
        # older torch versions only have a global limit
        config = torch._dynamo.config
        config.cache_size_limit = max(config.cache_size_limit, RECOMPILE_LIMIT)
        return torch.compile(func)


def compile_dynamic(func: Callable, *tensors: torch.Tensor) -> Callable:
    """
    Returns a compiled version of a function where the shapes of the given arguments are allowed to
    change between calls without triggering a recompilation. For floating point tensors, this is
    only the first dimension. For integer tensors, i.e. indices, these are all dimensions.

    Args:
        func: function without data-dependent shapes and control flow
        tensors: arguments of the function with a variable shape
    Returns:
        compiled function, or the function itself if one of the variable dimensions is smaller than
        2, because torch would compile a separate version for these sizes
    """
    dims = [1 if tensor.is_floating_point() else tensor.dim() for tensor in tensors]
    if any(min(tensor.shape[:dim]) < 2 for tensor, dim in zip(tensors, dims)):
        return func
    for tensor, dim in zip(tensors, dims):
        torch._dynamo.mark_dynamic(tensor, list(range(dim)))
    return _compiled(func)
