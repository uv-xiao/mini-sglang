from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    """Decorator for NVTX profiling annotations.

    For torch.compile compatibility with fullgraph=True, this decorator is
    designed to be transparent during compilation - it simply passes through
    to the wrapped function without adding NVTX markers.

    During eager execution, NVTX markers are added for profiling.
    """
    import torch
    import torch.cuda.nvtx as nvtx

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            # Skip NVTX during torch.compile tracing to maintain fullgraph
            # torch.compiler.is_compiling() is traceable and evaluates to False
            # at trace time, so Dynamo will see both branches but the nvtx
            # branch won't execute during compiled runs
            if torch.compiler.is_compiling():
                return fn(self, *args, **kwargs)

            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator
