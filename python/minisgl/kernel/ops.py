"""
Custom op registration for TVM-FFI kernels.

This module registers TVM-FFI kernels as PyTorch custom ops to enable
torch.compile compatibility. TVM-FFI calls are opaque to Dynamo and would
cause graph breaks without proper registration.

For torch.compile to work with TVM-FFI kernels, we need:
1. @torch.library.custom_op decorator to register the operation
2. @<op>.register_fake decorator to provide FakeTensor implementation for tracing
"""

from __future__ import annotations

from typing import Tuple

import torch


# =============================================================================
# Indexing Kernel (Embedding Lookup)
# =============================================================================


@torch.library.custom_op("minisgl::indexing", mutates_args=())
def indexing_op(
    weights: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """
    Batched embedding lookup via TVM-FFI kernel.

    Args:
        weights: Embedding weights [vocab_size, hidden_size]
        indices: Token indices [batch_size]

    Returns:
        Embeddings [batch_size, hidden_size]
    """
    from minisgl.kernel import indexing

    return indexing(weights, indices)


@indexing_op.register_fake
def indexing_op_fake(
    weights: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """FakeTensor implementation for tracing - returns output shape without computation."""
    return torch.empty(
        indices.shape[0],
        weights.shape[1],
        dtype=weights.dtype,
        device=weights.device,
    )


# =============================================================================
# Indexing with Vocab Range (for Tensor Parallel)
# =============================================================================


@torch.library.custom_op("minisgl::indexing_with_range", mutates_args=())
def indexing_with_range_op(
    weights: torch.Tensor,
    indices: torch.Tensor,
    vocab_start: int,
    vocab_length: int,
) -> torch.Tensor:
    """
    Batched embedding lookup with vocabulary range for tensor parallelism.

    Args:
        weights: Embedding weights [local_vocab_size, hidden_size]
        indices: Token indices [batch_size]
        vocab_start: Start of vocabulary range for this rank
        vocab_length: Length of vocabulary range for this rank

    Returns:
        Embeddings [batch_size, hidden_size]
    """
    from minisgl.kernel import indexing

    return indexing(weights, indices, vocab_range=(vocab_start, vocab_length))


@indexing_with_range_op.register_fake
def indexing_with_range_op_fake(
    weights: torch.Tensor,
    indices: torch.Tensor,
    vocab_start: int,
    vocab_length: int,
) -> torch.Tensor:
    """FakeTensor implementation for tracing."""
    return torch.empty(
        indices.shape[0],
        weights.shape[1],
        dtype=weights.dtype,
        device=weights.device,
    )


# =============================================================================
# Store Cache Kernel
# =============================================================================


@torch.library.custom_op("minisgl::store_cache", mutates_args=["k_cache", "v_cache"])
def store_cache_op(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """
    Store KV pairs into cache via TVM-FFI kernel.

    Args:
        k_cache: Key cache tensor (mutated in-place)
        v_cache: Value cache tensor (mutated in-place)
        indices: Cache indices to store at
        k: Key values to store
        v: Value values to store
    """
    from minisgl.kernel import store_cache

    store_cache(k_cache, v_cache, indices, k, v)


@store_cache_op.register_fake
def store_cache_op_fake(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """FakeTensor implementation - no output for store operation."""
    pass


# =============================================================================
# Radix Cache Comparison Kernel
# =============================================================================


@torch.library.custom_op("minisgl::fast_compare_key", mutates_args=())
def fast_compare_key_op(
    key1: torch.Tensor,
    key2: torch.Tensor,
    length: int,
) -> int:
    """
    Fast key comparison for radix cache via TVM-FFI kernel.

    Args:
        key1: First key tensor
        key2: Second key tensor
        length: Length to compare

    Returns:
        Comparison result (number of matching elements)
    """
    from minisgl.kernel import fast_compare_key

    return fast_compare_key(key1, key2, length)


@fast_compare_key_op.register_fake
def fast_compare_key_op_fake(
    key1: torch.Tensor,
    key2: torch.Tensor,
    length: int,
) -> int:
    """FakeTensor implementation - return dummy value."""
    return 0


# =============================================================================
# FlashInfer Norm Kernels
# =============================================================================


@torch.library.custom_op("minisgl::rmsnorm", mutates_args=())
def rmsnorm_op(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    RMS normalization via FlashInfer kernel.

    Args:
        input: Input tensor [..., hidden_size]
        weight: Normalization weights [hidden_size]
        eps: Epsilon for numerical stability

    Returns:
        Normalized tensor with same shape as input
    """
    from flashinfer import rmsnorm

    return rmsnorm(input, weight, eps)


@rmsnorm_op.register_fake
def rmsnorm_op_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """FakeTensor implementation - output has same shape as input."""
    return torch.empty_like(input)


@torch.library.custom_op("minisgl::rmsnorm_inplace", mutates_args=["input"])
def rmsnorm_inplace_op(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """
    In-place RMS normalization via FlashInfer kernel.

    Args:
        input: Input tensor [..., hidden_size] (mutated in-place)
        weight: Normalization weights [hidden_size]
        eps: Epsilon for numerical stability
    """
    from flashinfer import rmsnorm

    rmsnorm(input, weight, eps, out=input)


@rmsnorm_inplace_op.register_fake
def rmsnorm_inplace_op_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """FakeTensor implementation - no output for in-place operation."""
    pass


@torch.library.custom_op("minisgl::fused_add_rmsnorm", mutates_args=["input", "residual"])
def fused_add_rmsnorm_op(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """
    Fused add + RMS normalization via FlashInfer kernel.

    This operation performs:
    1. residual = residual + input
    2. input = rmsnorm(residual)

    Args:
        input: Input tensor (mutated to hold normalized output)
        residual: Residual tensor (mutated to hold sum)
        weight: Normalization weights
        eps: Epsilon for numerical stability
    """
    from flashinfer import fused_add_rmsnorm

    fused_add_rmsnorm(input, residual, weight, eps)


@fused_add_rmsnorm_op.register_fake
def fused_add_rmsnorm_op_fake(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """FakeTensor implementation - no output for in-place operation."""
    pass


# =============================================================================
# Apply Rotary Embedding Custom Op (Full Graph Capture)
# =============================================================================


@torch.library.custom_op("minisgl::apply_rotary", mutates_args=["query", "key"])
def apply_rotary_op(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
) -> None:
    """
    Apply rotary position embedding via FlashInfer kernel.

    This custom op wraps the rotary embedding application and gets positions
    from ForwardContext. This enables full graph capture without breaks.

    Args:
        query: Query tensor [total_tokens, num_qo_heads, head_dim] (mutated in-place)
        key: Key tensor [total_tokens, num_kv_heads, head_dim] (mutated in-place)
        cos_sin_cache: Precomputed cos/sin cache from RotaryEmbedding
        head_size: Head dimension size
    """
    from flashinfer import apply_rope_with_cos_sin_cache_inplace

    from minisgl.forward_context import get_forward_context

    ctx = get_forward_context()
    positions = ctx.attn_metadata.positions
    apply_rope_with_cos_sin_cache_inplace(
        positions=positions,
        query=query,
        key=key,
        head_size=head_size,
        cos_sin_cache=cos_sin_cache,
    )


@apply_rotary_op.register_fake
def apply_rotary_op_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
) -> None:
    """FakeTensor implementation - in-place mutation, no output."""
    pass


# =============================================================================
# Attention Custom Op (Full Graph Capture)
# =============================================================================


@torch.library.custom_op("minisgl::attention", mutates_args=())
def attention_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    """
    Unified attention operation for torch.compile full graph capture.

    This custom op wraps the entire attention computation including:
    1. KV cache storage
    2. FlashInfer attention kernel execution

    The key insight is that custom ops are OPAQUE to torch.compile - Dynamo
    doesn't trace inside them. This allows us to access runtime metadata
    (attn_metadata, kvcache) from ForwardContext without creating guards.

    Args:
        q: Query tensor [total_tokens, num_qo_heads, head_dim]
        k: Key tensor [total_tokens, num_kv_heads, head_dim]
        v: Value tensor [total_tokens, num_kv_heads, head_dim]
        layer_id: Layer index for KV cache

    Returns:
        Output tensor [total_tokens, num_qo_heads, head_dim]
    """
    from minisgl.forward_context import get_forward_context

    ctx = get_forward_context()

    # Reshape k, v from 3D to 2D for store_kv (TVM kernel expects 2D)
    # Input: [batch_size, num_kv_heads, head_dim]
    # Output: [batch_size, num_kv_heads * head_dim]
    k_2d = k.view(k.shape[0], -1)
    v_2d = v.view(v.shape[0], -1)

    # Store KV to cache (uses TVM kernel internally)
    ctx.kvcache.store_kv(k_2d, v_2d, ctx.out_loc, layer_id)

    # Run FlashInfer attention (plan() already done in prepare_metadata)
    kv_cache = ctx.get_kv_cache(layer_id)
    return ctx.get_wrapper().run(q=q, paged_kv_cache=kv_cache)


@attention_op.register_fake
def attention_op_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    """FakeTensor implementation for tracing - returns output shape without computation.

    During torch.compile tracing, this function is called instead of the real op.
    It just returns an empty tensor with the correct shape so FX graph can
    determine output shapes for downstream ops.
    """
    # Output shape: [total_tokens, num_qo_heads, head_dim]
    # Same as input q shape
    return torch.empty_like(q)


# =============================================================================
# Sample Last Tokens Custom Op (Full Graph Capture)
# =============================================================================


@torch.library.custom_op("minisgl::sample_last", mutates_args=())
def sample_last_op(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Sample last tokens for LMHead during prefill.

    This custom op handles the conditional logic for sampling last tokens:
    - For prefill: index into x using last_indices from ForwardContext
    - For decode: return x unchanged (but cloned to satisfy aliasing constraint)

    The conditional logic is inside the custom op, making it opaque to Dynamo
    and avoiding graph breaks from the control flow.

    Args:
        x: Hidden states tensor [total_tokens, hidden_size]

    Returns:
        For prefill: [batch_size, hidden_size] (last token per sequence)
        For decode: [batch_size, hidden_size] (unchanged)
    """
    from minisgl.forward_context import get_forward_context

    ctx = get_forward_context()
    if ctx.is_prefill:
        indices = ctx.get_last_indices()
        return x[indices].contiguous()
    # Custom ops cannot return aliased tensors, must clone in decode mode
    return x.clone()


@sample_last_op.register_fake
def sample_last_op_fake(
    x: torch.Tensor,
) -> torch.Tensor:
    """FakeTensor implementation for tracing.

    During tracing, we don't know if it's prefill or decode, but the output
    shape is always [batch_size, hidden_size] which has the same hidden_size
    as input. The batch dimension is dynamic.
    """
    # Output has same dtype and device, potentially different first dimension
    # For tracing purposes, we return a tensor with symbolic shape
    return torch.empty_like(x)


# =============================================================================
# SiLU and Mul Activation Custom Op (Full Graph Capture)
# =============================================================================


@torch.library.custom_op("minisgl::silu_and_mul", mutates_args=())
def silu_and_mul_op(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Fused SiLU activation and element-wise multiplication via FlashInfer.

    This custom op wraps flashinfer's silu_and_mul which does lazy JIT compilation.
    Making it a custom op prevents graph breaks from the JIT compilation code.

    Args:
        x: Input tensor [..., 2 * hidden_size] where first half is for SiLU,
           second half is for multiplication

    Returns:
        Output tensor [..., hidden_size]
    """
    from flashinfer import silu_and_mul

    return silu_and_mul(x)


@silu_and_mul_op.register_fake
def silu_and_mul_op_fake(
    x: torch.Tensor,
) -> torch.Tensor:
    """FakeTensor implementation - output has half the last dimension."""
    # Output shape: [..., hidden_size] where input is [..., 2 * hidden_size]
    output_shape = list(x.shape)
    output_shape[-1] = output_shape[-1] // 2
    return torch.empty(output_shape, dtype=x.dtype, device=x.device)


# =============================================================================
# Utility to check if custom ops are available
# =============================================================================


def kernel_ops_available() -> bool:
    """Check if kernel custom ops are properly registered."""
    try:
        _ = torch.ops.minisgl.indexing
        _ = torch.ops.minisgl.store_cache
        return True
    except AttributeError:
        return False


def register_kernel_ops() -> bool:
    """
    Ensure kernel ops are registered.
    This function can be called at module initialization.
    Returns True if ops are available.
    """
    # The ops are registered when this module is imported
    # Just verify they're accessible
    return kernel_ops_available()


__all__ = [
    "indexing_op",
    "indexing_with_range_op",
    "store_cache_op",
    "fast_compare_key_op",
    "apply_rotary_op",
    "attention_op",
    "sample_last_op",
    "silu_and_mul_op",
    "kernel_ops_available",
    "register_kernel_ops",
]
