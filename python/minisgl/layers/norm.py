from typing import Tuple

import torch

from .base import BaseOP


class RMSNorm(BaseOP):
    """RMSNorm layer using custom ops for torch.compile compatibility."""

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.minisgl.rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        torch.ops.minisgl.rmsnorm_inplace(x, self.weight, self.eps)


class RMSNormFused(BaseOP):
    """Fused RMSNorm layer using custom ops for torch.compile compatibility."""

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return torch.ops.minisgl.rmsnorm(x, self.weight, self.eps), x
        torch.ops.minisgl.fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual
