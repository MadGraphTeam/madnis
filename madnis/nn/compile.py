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
    Returns a compiled version of a function where the first dimension of the given arguments is
    allowed to change between calls without triggering a recompilation.

    Args:
        func: function without data-dependent shapes and control flow
        tensors: arguments of the function with a variable first dimension
    Returns:
        compiled function, or the function itself if one of the first dimensions is smaller than 2,
        because torch would compile a separate version for these sizes
    """
    if any(tensor.shape[0] < 2 for tensor in tensors):
        return func
    for tensor in tensors:
        torch._dynamo.mark_dynamic(tensor, 0)
    return _compiled(func)
