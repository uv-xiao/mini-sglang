from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Fused SiLU activation and element-wise multiplication.

    Uses custom op for torch.compile compatibility - the FlashInfer kernel
    does lazy JIT compilation which causes graph breaks.
    """
    import torch

    return torch.ops.minisgl.silu_and_mul(x)


__all__ = ["silu_and_mul"]
