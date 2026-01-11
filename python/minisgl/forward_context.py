"""Forward context for torch.compile full graph capture.

This module implements vLLM's ForwardContext pattern which enables full graph
capture without breaks by:
1. Setting context BEFORE the compiled graph
2. Accessing context INSIDE custom ops (opaque to Dynamo)

The key insight is that custom ops are opaque to torch.compile - Dynamo doesn't
trace inside them. So we can access runtime metadata (attn_metadata, kvcache)
from a global context inside custom ops without creating guards.

Usage:
    # Outside compiled graph (in Engine.forward_batch)
    attn_backend.prepare_metadata(batch)  # plan() happens here

    with set_forward_context(
        attn_metadata=batch.attn_metadata,
        kvcache=self.kvcache,
        out_loc=batch.out_loc,
    ):
        logits = compiled_forward(input_ids)  # run() only

    # Inside custom op (in torch.ops.minisgl.attention)
    ctx = get_forward_context()
    kv_cache = ctx.get_kv_cache(layer_id)
    return ctx.attn_metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    from minisgl.attention.base import BaseAttnMetadata
    from minisgl.kvcache.base import BaseKVCache


@dataclass
class ForwardContext:
    """Context for model forward pass, set before compiled graph.

    This holds all runtime metadata that would otherwise break torch.compile:
    - attn_metadata: FlashInfer wrapper with pre-computed plan()
    - kvcache: KV cache tensors
    - out_loc: Output locations for KV cache storage
    - is_prefill: Whether this is a prefill batch
    - batch_size: Number of sequences in batch

    Custom ops access this via get_forward_context() which is opaque to Dynamo.
    """

    attn_metadata: BaseAttnMetadata
    kvcache: BaseKVCache
    out_loc: torch.Tensor
    is_prefill: bool
    batch_size: int

    def get_wrapper(self):
        """Get pre-planned FlashInfer wrapper."""
        return self.attn_metadata.wrapper

    def get_kv_cache(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get KV cache tensors for layer."""
        return (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))

    def get_last_indices(self) -> torch.Tensor:
        """Get indices for last tokens in prefill sequences."""
        return self.attn_metadata.get_last_indices(self.batch_size)


# Thread-local forward context
_forward_context: ForwardContext | None = None


@contextmanager
def set_forward_context(
    attn_metadata: BaseAttnMetadata,
    kvcache: BaseKVCache,
    out_loc: torch.Tensor,
    is_prefill: bool,
    batch_size: int,
):
    """Set forward context before compiled graph execution.

    This context manager wraps the compiled forward call and makes
    runtime metadata available to custom ops via get_forward_context().

    Args:
        attn_metadata: Attention metadata with pre-planned FlashInfer wrapper
        kvcache: KV cache for storing key/value tensors
        out_loc: Output locations for KV cache storage
        is_prefill: Whether this is a prefill batch
        batch_size: Number of sequences in batch
    """
    global _forward_context
    old_context = _forward_context
    _forward_context = ForwardContext(
        attn_metadata=attn_metadata,
        kvcache=kvcache,
        out_loc=out_loc,
        is_prefill=is_prefill,
        batch_size=batch_size,
    )
    try:
        yield _forward_context
    finally:
        _forward_context = old_context


def get_forward_context() -> ForwardContext:
    """Get current forward context from within custom op.

    This function is called inside custom ops (e.g., torch.ops.minisgl.attention)
    to access runtime metadata. Because custom ops are opaque to Dynamo,
    this access doesn't create guards that would trigger recompilation.

    Raises:
        AssertionError: If called outside set_forward_context()
    """
    assert _forward_context is not None, (
        "Forward context not set. "
        "Ensure set_forward_context() is used around compiled forward call."
    )
    return _forward_context


def has_forward_context() -> bool:
    """Check if forward context is currently set."""
    return _forward_context is not None
