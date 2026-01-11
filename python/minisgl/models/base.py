from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.layers import BaseOP

if TYPE_CHECKING:
    import torch


class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass for the model.

        Args:
            input_ids: Input token IDs [batch_size] or [total_tokens]

        Returns:
            Logits tensor [batch_size, vocab_size] or [total_tokens, vocab_size]
        """
        ...
