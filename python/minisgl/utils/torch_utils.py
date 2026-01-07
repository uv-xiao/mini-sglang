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
    """Annotate function with NVTX range for profiling.

    For torch.compile compatibility, this is a no-op decorator - NVTX ranges
    would cause guards on the name strings that trigger recompilation.
    To enable NVTX profiling, set MINISGL_NVTX_ENABLED=1.
    """
    import os
    nvtx_enabled = os.environ.get("MINISGL_NVTX_ENABLED", "0") == "1"

    if not nvtx_enabled:
        # No-op decorator for torch.compile compatibility
        def decorator(fn):
            return fn
        return decorator

    # NVTX enabled - use the wrapper
    import torch.cuda.nvtx as nvtx

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator
