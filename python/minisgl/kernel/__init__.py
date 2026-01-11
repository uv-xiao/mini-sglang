from .index import indexing
from .pynccl import PyNCCLCommunicator, init_pynccl
from .radix import fast_compare_key
from .store import store_cache
from .tensor import test_tensor


def register_custom_ops() -> bool:
    """Register kernel custom ops for torch.compile compatibility."""
    try:
        from . import ops  # noqa: F401

        return ops.kernel_ops_available()
    except Exception:
        return False


# Auto-register custom ops at import time for torch.compile compatibility
# This ensures torch.ops.minisgl.* are available when layers use them
register_custom_ops()


__all__ = [
    "indexing",
    "fast_compare_key",
    "store_cache",
    "test_tensor",
    "init_pynccl",
    "PyNCCLCommunicator",
    "register_custom_ops",
]
