"""
CompileRunner: torch.compile integration for mini-sglang.

This module implements torch.compile support with compile_ranges approach
(matching vLLM's primary approach) using dynamic shapes and optional CUDA
graph capture on compiled subgraphs.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List

import torch
from minisgl.attention import register_custom_ops as register_attention_ops
from minisgl.kernel import register_custom_ops as register_kernel_ops
from minisgl.core import Batch, Context
from minisgl.engine.config import DynamicShapesType, Range
from minisgl.forward_context import set_forward_context
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend
    from minisgl.engine.config import EngineConfig
    from minisgl.models.base import BaseLLMModel

logger = init_logger(__name__)


@dataclass
class RangeEntry:
    """Entry for a compile range."""

    compile_range: Range
    compiled: bool = False
    runnable: Callable[[torch.Tensor], torch.Tensor] | None = None


class CompileRunner:
    """
    Manages torch.compile execution with compile_ranges approach.

    This class implements vLLM's primary compilation strategy:
    1. Compile ranges (e.g., [1,64], [65,256]) with dynamic batch dimension
    2. ONE compiled graph per range handles any batch size in that range
    3. Optional CUDA graph capture per-size (CUDAGraph requires fixed shapes)
    4. Guard dropping via guard_filter_fn for BACKED dynamic shapes mode

    This is more memory-efficient than per-size compilation (O(R) vs O(N) graphs).
    """

    def __init__(
        self,
        model: BaseLLMModel,
        ctx: Context,
        config: EngineConfig,
        attn_backend: BaseAttnBackend,
        device: torch.device,
        stream: torch.cuda.Stream,
    ):
        self.model = model
        self.ctx = ctx
        self.config = config
        self.attn_backend = attn_backend
        self.device = device
        self.stream = stream

        # Compile configuration
        self.cache_dir = config.compile_cache_dir
        self.backend = config.compile_backend
        self.dynamic_shapes_type = config.dynamic_shapes_type

        # Compile ranges from config (vLLM primary approach)
        self.compile_ranges: List[Range] = config.compile_ranges
        self.range_entries: Dict[Range, RangeEntry] = {}
        for r in self.compile_ranges:
            self.range_entries[r] = RangeEntry(compile_range=r)

        # Warmup state
        self.is_warmed_up = False

        # Register custom ops for torch.compile compatibility
        if not register_attention_ops():
            logger.warning("Failed to register attention custom ops for torch.compile")
        if not register_kernel_ops():
            logger.warning("Failed to register kernel custom ops for torch.compile")

    def _compute_cache_key(self) -> str:
        """Compute a unique cache key based on model and config."""
        factors = [
            self.config.model_path,
            str(self.config.dtype),
            str(self.config.tp_info.size),
            self.config.compile_backend,
            str(self.compile_ranges),
            self.dynamic_shapes_type.value,
        ]
        key_str = "|".join(factors)
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]

    def _get_cache_path(self) -> Path | None:
        """Get the cache directory path."""
        if self.cache_dir is None:
            return None
        cache_key = self._compute_cache_key()
        return self.cache_dir / cache_key

    def _setup_inductor_cache(self) -> None:
        """Set up torch.inductor cache directory."""
        if self.cache_dir is None:
            return

        cache_path = self._get_cache_path()
        if cache_path is not None:
            cache_path.mkdir(parents=True, exist_ok=True)
            # Set inductor cache environment variable
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_path)
            logger.info(f"Inductor cache directory: {cache_path}")

    def _mark_dynamic_inputs(self) -> None:
        """Mark batch dimension as dynamic for symbolic tracing.

        This must be called AFTER prepare_metadata (which sets attn_metadata.positions)
        and BEFORE the first forward pass that triggers compilation.
        The marking tells Dynamo to treat dimension 0 as symbolic rather than concrete.
        """
        batch = self.ctx.batch
        input_ids = batch.input_ids
        positions = batch.attn_metadata.positions

        if self.dynamic_shapes_type == DynamicShapesType.UNBACKED:
            # Guaranteed no guards, no 0/1 specialization
            # But may throw data-dependent errors on branches
            torch._dynamo.decorators.mark_unbacked(input_ids, 0)
            torch._dynamo.decorators.mark_unbacked(positions, 0)
        else:
            # BACKED or BACKED_SIZE_OBLIVIOUS: may add guards
            # Guards will be dropped via guard_filter_fn
            torch._dynamo.mark_dynamic(input_ids, 0)
            torch._dynamo.mark_dynamic(positions, 0)

    def _compile_model(self, compile_range: Range) -> Callable[[torch.Tensor], torch.Tensor]:
        """Compile the model for a range with dynamic shapes.

        Args:
            compile_range: The batch size range this graph will handle

        Returns:
            Compiled forward function that takes input_ids
        """
        logger.info(f"Compiling model for {compile_range} with backend={self.backend}")

        # Build compile options
        options = {}

        # Inductor-specific options
        if self.backend == "inductor":
            options["triton.cudagraphs"] = False  # We handle cudagraphs ourselves

            # Add guard dropping for BACKED mode (matches vLLM's approach)
            # This drops ALL guards to prevent recompilation on shape changes
            if self.dynamic_shapes_type == DynamicShapesType.BACKED:
                # Drop ALL guards - this is aggressive but matches vLLM's primary approach
                # Guards on shape changes are dropped, allowing one graph per range
                options["guard_filter_fn"] = lambda x: [False for _ in x]
                logger.debug("Using guard dropping for BACKED dynamic shapes mode")

        # Compile with fullgraph=True for monolithic graph capture
        # Custom ops (attention, rotary, sample_last) are opaque to Dynamo
        # All context access happens inside custom ops via ForwardContext
        #
        # backend options:
        #   - "eager": No codegen, just runs with custom ops (fast compile, baseline perf)
        #   - "inductor": Full codegen with Triton (slow compile, potentially faster)
        compiled = torch.compile(
            self.model.forward,
            fullgraph=True,  # Monolithic graph, no breaks allowed
            dynamic=True,  # Enable dynamic shapes with mark_dynamic
            backend=self.backend,
            options=options if options else None,
        )
        return compiled

    def warmup(self, dummy_batch_fn: Callable[[int], Batch]) -> None:
        """
        Warm up the compiled model for all ranges.

        This compiles ONE graph per range (vLLM primary approach) instead of
        per batch size. Each graph handles any batch size within its range
        due to dynamic shapes.

        Args:
            dummy_batch_fn: Function that creates a dummy batch for a given size
        """
        if self.is_warmed_up:
            logger.warning("CompileRunner already warmed up")
            return

        if not self.compile_ranges:
            logger.warning("No compile ranges specified, skipping warmup")
            self.is_warmed_up = True
            return

        logger.info(f"Warming up torch.compile for {len(self.compile_ranges)} ranges")

        # Set up cache directory
        self._setup_inductor_cache()

        # Compile for each range (ONE graph per range)
        for i, r in enumerate(self.compile_ranges):
            logger.info(f"Compiling range {i + 1}/{len(self.compile_ranges)}: {r}")
            self._compile_for_range(r, dummy_batch_fn)

        self.is_warmed_up = True
        logger.info("torch.compile warmup complete")

    def _compile_for_range(self, r: Range, dummy_batch_fn: Callable[[int], Batch]) -> None:
        """Compile and warmup for a specific range.

        Uses a representative batch size from the range (the start of the range)
        and marks the batch dimension as dynamic so the compiled graph can handle
        any batch size within the range.
        """
        # Reset Dynamo to ensure fresh compilation for this range
        # Without reset, Dynamo may reuse cached graphs from previous ranges
        torch._dynamo.reset()

        entry = self.range_entries[r]

        # Use representative size from range (start of range)
        bs = r.start
        batch = dummy_batch_fn(bs)

        with self.ctx.forward_batch(batch):
            # First prepare metadata (sets batch.attn_metadata including positions)
            self.attn_backend.prepare_metadata(batch)

            # Then mark dynamic shapes (requires attn_metadata.positions to exist)
            self._mark_dynamic_inputs()

            # Compile (first call triggers compilation)
            entry.runnable = self._compile_model(r)

            # Set forward context for custom ops (vLLM pattern)
            # Custom ops access this context to get runtime metadata
            with set_forward_context(
                attn_metadata=batch.attn_metadata,
                kvcache=self.attn_backend.kvcache,
                out_loc=batch.out_loc,
                is_prefill=batch.is_prefill,
                batch_size=batch.size,
            ):
                # Warmup with a few iterations, passing input_ids explicitly
                for _ in range(3):
                    _ = entry.runnable(batch.input_ids)
            torch.cuda.synchronize(self.device)

        entry.compiled = True
        logger.debug(f"Compiled and warmed up range {r}")

    def _find_range_for_size(self, bs: int) -> Range | None:
        """Find the range that contains this batch size."""
        for r in self.compile_ranges:
            if bs in r:
                return r
        return None

    def forward(self, batch: Batch) -> torch.Tensor:
        """
        Run forward pass with compiled model.

        Args:
            batch: The batch to process

        Returns:
            Output logits tensor
        """
        if not self.is_warmed_up:
            raise RuntimeError("CompileRunner not warmed up. Call warmup() first.")

        bs = batch.padded_size

        # Find matching range
        r = self._find_range_for_size(bs)
        if r is None:
            raise RuntimeError(f"No compile range found for batch_size={bs}")

        entry = self.range_entries[r]
        if not entry.compiled or entry.runnable is None:
            raise RuntimeError(f"Range {r} not compiled")

        # Run compiled graph with input_ids (works for any size in range due to dynamic shapes)
        return entry.runnable(batch.input_ids)

    def destroy(self) -> None:
        """Clean up resources."""
        for entry in self.range_entries.values():
            entry.runnable = None
            entry.compiled = False
        self.range_entries.clear()


def create_compile_runner(
    model: BaseLLMModel,
    ctx: Context,
    config: EngineConfig,
    attn_backend: BaseAttnBackend,
    device: torch.device,
    stream: torch.cuda.Stream,
) -> CompileRunner | None:
    """
    Create a CompileRunner if torch.compile is enabled.

    Args:
        model: The LLM model
        ctx: Inference context
        config: Engine configuration
        attn_backend: Attention backend
        device: CUDA device
        stream: CUDA stream

    Returns:
        CompileRunner instance or None if compile not enabled
    """
    if not config.use_torch_compile:
        return None

    return CompileRunner(
        model=model,
        ctx=ctx,
        config=config,
        attn_backend=attn_backend,
        device=device,
        stream=stream,
    )


__all__ = ["CompileRunner", "RangeEntry", "create_compile_runner"]
