from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, List, Literal

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig

# Compile mode types
CompileMode = Literal["eager", "cudagraph", "compile"]
# Backend options:
#   - "eager": No codegen, just runs with custom ops (fast compile, baseline perf)
#   - "inductor": Full codegen with Triton (slow compile, potentially faster)
CompileBackend = Literal["eager", "inductor"]


@dataclass(frozen=True)
class Range:
    """A range of batch sizes [start, end] inclusive.

    Used for compile_ranges to define batch size ranges that share a single
    compiled graph with dynamic shapes.
    """

    start: int
    end: int

    def __contains__(self, value: int) -> bool:
        return self.start <= value <= self.end

    def is_single_size(self) -> bool:
        return self.start == self.end

    def __hash__(self) -> int:
        return hash((self.start, self.end))

    def __repr__(self) -> str:
        return f"Range[{self.start}, {self.end}]"


class DynamicShapesType(str, Enum):
    """Dynamic shapes type for torch.compile.

    BACKED: Default, may add guards, 0/1 specialization. Requires guard dropping.
    UNBACKED: Guaranteed no guards, no 0/1 specialization, but may have data-dependent errors.
    BACKED_SIZE_OBLIVIOUS: Experimental balance between BACKED and UNBACKED.
    """

    BACKED = "backed"
    UNBACKED = "unbacked"
    BACKED_SIZE_OBLIVIOUS = "backed_size_oblivious"


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # if not None, will override the number of pages

    # Torch.compile configuration
    compile_mode: CompileMode = "cudagraph"  # default to current behavior
    compile_backend: CompileBackend = "eager"  # fast compile with custom kernels
    compile_cache_dir: Path | None = None  # directory to persist compiled graphs

    # Compile ranges configuration (vLLM primary approach)
    compile_ranges_split_points: List[int] | None = None  # e.g., [64, 256, 1024]
    dynamic_shapes_type: DynamicShapesType = DynamicShapesType.BACKED

    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:23333"

    # Compile mode helpers
    @property
    def use_torch_compile(self) -> bool:
        """Whether torch.compile is enabled."""
        return self.compile_mode == "compile"

    @property
    def use_legacy_cudagraph(self) -> bool:
        """Whether to use legacy CUDA graph mode (without compile)."""
        return self.compile_mode == "cudagraph"

    @property
    def use_eager(self) -> bool:
        """Whether to use eager mode (no compile, no cudagraph)."""
        return self.compile_mode == "eager"

    @property
    def compile_ranges(self) -> List[Range]:
        """Compute ranges from split points.

        For example, split_points = [64, 256, 1024] creates:
        - Range[1, 64]
        - Range[65, 256]
        - Range[257, 1024]

        Each range gets ONE compiled graph with dynamic batch dimension.
        """
        if self.compile_ranges_split_points is None:
            return []
        points = sorted(self.compile_ranges_split_points)
        ranges = []
        prev = 0
        for p in points:
            ranges.append(Range(start=prev + 1, end=p))
            prev = p
        return ranges

    @property
    def has_compile_ranges(self) -> bool:
        """Whether compile ranges are configured."""
        return len(self.compile_ranges) > 0

    @property
    def max_compile_range_size(self) -> int | None:
        """Maximum batch size covered by compile ranges."""
        if not self.has_compile_ranges:
            return None
        return self.compile_ranges[-1].end
