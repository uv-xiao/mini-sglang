"""PyTorch custom ops for mini-sglang kernels.

This module registers mini-sglang's JIT kernels as PyTorch custom ops,
making them compatible with torch.compile (fullgraph=True).

Following vLLM's pattern:
1. Register custom ops with torch.library
2. Provide fake implementations for tracing
3. Real implementations call the underlying JIT kernels

The JIT modules must be pre-warmed before torch.compile to avoid
compilation during tracing.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.library import Library

# Create library for mini-sglang custom ops
_lib = Library("minisgl", "DEF")


# ============================================================================
# Indexing (Embedding lookup)
# ============================================================================

def _indexing_impl(
    weights: Tensor,
    indices: Tensor,
    output: Tensor,
    vocab_start: int,
    vocab_length: int,
) -> Tensor:
    """Embedding lookup using JIT kernel."""
    from .index import _jit_index_module

    element_size = weights.shape[1] * weights.element_size()
    if element_size % 2048 == 0:
        num_splits = 4
    elif element_size % 1024 == 0:
        num_splits = 2
    else:
        num_splits = 1

    module = _jit_index_module(element_size, num_splits=num_splits)
    vocab_range = (vocab_start, vocab_length) if vocab_length > 0 else None
    module.launch(weights, indices, output, vocab_range)
    return output


_lib.define(
    "indexing(Tensor weights, Tensor indices, Tensor output, int vocab_start, int vocab_length) -> Tensor"
)
_lib.impl("indexing", _indexing_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::indexing")
    def _indexing_fake(
        weights: Tensor, indices: Tensor, output: Tensor, vocab_start: int, vocab_length: int
    ) -> Tensor:
        return output
except ImportError:
    pass


def indexing(
    weights: Tensor,
    indices: Tensor,
    *,
    output: Optional[Tensor] = None,
    vocab_range: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Embedding lookup - traceable by torch.compile."""
    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1])
    vocab_start = vocab_range[0] if vocab_range else 0
    vocab_length = vocab_range[1] if vocab_range else 0
    return torch.ops.minisgl.indexing(weights, indices, output, vocab_start, vocab_length)


# ============================================================================
# Store cache (KV cache update)
# ============================================================================

def _store_cache_impl(
    k_cache: Tensor,
    v_cache: Tensor,
    indices: Tensor,
    k: Tensor,
    v: Tensor,
) -> Tensor:
    """Store K/V into cache using JIT kernel."""
    from .store import _jit_store_module

    num_tokens = k_cache.shape[0]
    k_cache_flat = k_cache.view(num_tokens, -1)
    v_cache_flat = v_cache.view(num_tokens, -1)
    element_size = k_cache_flat.shape[1] * k_cache_flat.element_size()
    module = _jit_store_module(element_size)
    module.launch(k_cache_flat, v_cache_flat, indices, k, v)
    return torch.empty(0, device=k.device)  # Dummy return for mutation op


_lib.define(
    "store_cache(Tensor k_cache, Tensor v_cache, Tensor indices, Tensor k, Tensor v) -> Tensor"
)
_lib.impl("store_cache", _store_cache_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::store_cache")
    def _store_cache_fake(
        k_cache: Tensor, v_cache: Tensor, indices: Tensor, k: Tensor, v: Tensor
    ) -> Tensor:
        return torch.empty(0, device=k.device)
except ImportError:
    pass


def store_cache(
    k_cache: Tensor,
    v_cache: Tensor,
    indices: Tensor,
    k: Tensor,
    v: Tensor,
) -> None:
    """Store K/V into cache - traceable by torch.compile."""
    torch.ops.minisgl.store_cache(k_cache, v_cache, indices, k, v)


# ============================================================================
# FlashInfer wrappers
# ============================================================================

# RMSNorm
def _rmsnorm_impl(input: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm using FlashInfer."""
    from flashinfer.norm import get_norm_module
    from flashinfer.utils import device_support_pdl

    out = torch.empty_like(input)
    enable_pdl = device_support_pdl(input.device)
    get_norm_module().rmsnorm(out, input, weight, eps, enable_pdl)
    return out


_lib.define("rmsnorm(Tensor input, Tensor weight, float eps) -> Tensor")
_lib.impl("rmsnorm", _rmsnorm_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::rmsnorm")
    def _rmsnorm_fake(input: Tensor, weight: Tensor, eps: float) -> Tensor:
        return torch.empty_like(input)
except ImportError:
    pass


def rmsnorm(input: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm - traceable by torch.compile."""
    return torch.ops.minisgl.rmsnorm(input, weight, eps)


# Fused Add RMSNorm (mutates input and residual in-place)
def _fused_add_rmsnorm_impl(
    input: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> Tensor:
    """Fused add + RMSNorm using FlashInfer."""
    from flashinfer.norm import get_norm_module
    from flashinfer.utils import device_support_pdl

    enable_pdl = device_support_pdl(input.device)
    get_norm_module().fused_add_rmsnorm(input, residual, weight, eps, enable_pdl)
    return torch.empty(0, device=input.device)  # Dummy for mutation op


_lib.define(
    "fused_add_rmsnorm(Tensor input, Tensor residual, Tensor weight, float eps) -> Tensor"
)
_lib.impl("fused_add_rmsnorm", _fused_add_rmsnorm_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::fused_add_rmsnorm")
    def _fused_add_rmsnorm_fake(
        input: Tensor, residual: Tensor, weight: Tensor, eps: float
    ) -> Tensor:
        return torch.empty(0, device=input.device)
except ImportError:
    pass


def fused_add_rmsnorm(
    input: Tensor, residual: Tensor, weight: Tensor, eps: float = 1e-6
) -> None:
    """Fused add + RMSNorm - traceable by torch.compile. Mutates input/residual."""
    torch.ops.minisgl.fused_add_rmsnorm(input, residual, weight, eps)


# SiLU and Mul (SwiGLU activation)
def _silu_and_mul_impl(input: Tensor) -> Tensor:
    """SiLU(x) * y using FlashInfer."""
    from flashinfer.activation import get_act_and_mul_module

    d = input.shape[-1] // 2
    out = torch.empty(*input.shape[:-1], d, dtype=input.dtype, device=input.device)
    get_act_and_mul_module("silu").silu_and_mul(out, input)
    return out


_lib.define("silu_and_mul(Tensor input) -> Tensor")
_lib.impl("silu_and_mul", _silu_and_mul_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::silu_and_mul")
    def _silu_and_mul_fake(input: Tensor) -> Tensor:
        d = input.shape[-1] // 2
        return torch.empty(*input.shape[:-1], d, dtype=input.dtype, device=input.device)
except ImportError:
    pass


def silu_and_mul(input: Tensor) -> Tensor:
    """SiLU activation with multiplication - traceable by torch.compile."""
    return torch.ops.minisgl.silu_and_mul(input)


# RoPE (Rotary Position Embedding)
def _apply_rope_impl(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> Tensor:
    """Apply RoPE in-place using FlashInfer.

    FlashInfer's apply_rope_pos_ids_cos_sin_cache expects:
    - q, k: input tensors (used as both input and output for in-place)
    - q_rope, k_rope: output tensors (same as q, k for in-place)
    - cos_sin_cache: precomputed cache
    - pos_ids: position indices
    - interleave: opposite of is_neox
    """
    from flashinfer.rope import get_rope_module

    # Reshape to [nnz, num_heads, head_size] for FlashInfer
    nnz = query.shape[0]
    q_view = query.view(nnz, -1, head_size)
    k_view = key.view(nnz, -1, head_size)

    get_rope_module().apply_rope_pos_ids_cos_sin_cache(
        q_view,            # q
        k_view,            # k
        q_view,            # q_rope (same as q for in-place)
        k_view,            # k_rope (same as k for in-place)
        cos_sin_cache,     # cos_sin_cache
        positions,         # pos_ids
        not is_neox,       # interleave (opposite of is_neox)
    )
    return torch.empty(0, device=query.device)  # Dummy for mutation op


_lib.define(
    "apply_rope(Tensor positions, Tensor query, Tensor key, int head_size, Tensor cos_sin_cache, bool is_neox) -> Tensor"
)
_lib.impl("apply_rope", _apply_rope_impl, "CUDA")

try:
    from torch.library import register_fake

    @register_fake("minisgl::apply_rope")
    def _apply_rope_fake(
        positions: Tensor,
        query: Tensor,
        key: Tensor,
        head_size: int,
        cos_sin_cache: Tensor,
        is_neox: bool,
    ) -> Tensor:
        return torch.empty(0, device=query.device)
except ImportError:
    pass


def apply_rope_with_cos_sin_cache_inplace(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool = True,
) -> None:
    """Apply RoPE in-place - traceable by torch.compile."""
    torch.ops.minisgl.apply_rope(positions, query, key, head_size, cos_sin_cache, is_neox)


# ============================================================================
# Warmup function
# ============================================================================

def warmup_jit_kernels(
    hidden_size: int,
    head_dim: int,
    num_kv_heads: int,
    intermediate_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Pre-warm all JIT kernels before torch.compile.

    This must be called BEFORE torch.compile to ensure JIT compilation
    happens outside the traced graph.
    """
    from .index import _jit_index_module
    from .store import _jit_store_module
    from flashinfer.norm import get_norm_module
    from flashinfer.activation import get_act_and_mul_module
    from flashinfer.rope import get_rope_module

    dtype_size = dtype.itemsize

    # Index kernel
    index_element_size = hidden_size * dtype_size
    if index_element_size % 2048 == 0:
        num_splits = 4
    elif index_element_size % 1024 == 0:
        num_splits = 2
    else:
        num_splits = 1
    _jit_index_module(index_element_size, num_splits=num_splits)

    # Store kernel
    store_element_size = head_dim * num_kv_heads * dtype_size
    _jit_store_module(store_element_size)

    # FlashInfer modules
    _ = get_norm_module()
    _ = get_act_and_mul_module("silu")
    _ = get_rope_module()
