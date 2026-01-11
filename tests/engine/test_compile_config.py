"""Unit tests for compile configuration (Range, DynamicShapesType, EngineConfig)."""

from __future__ import annotations

import pytest
from minisgl.engine.config import DynamicShapesType, EngineConfig, Range
from minisgl.distributed import DistributedInfo
import torch


class TestRange:
    """Tests for Range dataclass."""

    def test_contains(self):
        r = Range(start=1, end=64)
        assert 1 in r
        assert 32 in r
        assert 64 in r
        assert 0 not in r
        assert 65 not in r

    def test_is_single_size(self):
        assert Range(start=1, end=1).is_single_size()
        assert not Range(start=1, end=64).is_single_size()

    def test_hash(self):
        r1 = Range(start=1, end=64)
        r2 = Range(start=1, end=64)
        r3 = Range(start=65, end=256)
        assert hash(r1) == hash(r2)
        assert hash(r1) != hash(r3)

    def test_repr(self):
        r = Range(start=1, end=64)
        assert repr(r) == "Range[1, 64]"


class TestDynamicShapesType:
    """Tests for DynamicShapesType enum."""

    def test_values(self):
        assert DynamicShapesType.BACKED.value == "backed"
        assert DynamicShapesType.UNBACKED.value == "unbacked"
        assert DynamicShapesType.BACKED_SIZE_OBLIVIOUS.value == "backed_size_oblivious"

    def test_from_string(self):
        assert DynamicShapesType("backed") == DynamicShapesType.BACKED
        assert DynamicShapesType("unbacked") == DynamicShapesType.UNBACKED


class TestEngineConfigCompileRanges:
    """Tests for EngineConfig compile_ranges properties."""

    def _make_config(self, **kwargs) -> EngineConfig:
        defaults = {
            "model_path": "test/model",
            "tp_info": DistributedInfo(0, 1),
            "dtype": torch.float16,
        }
        defaults.update(kwargs)
        return EngineConfig(**defaults)

    def test_compile_ranges_empty_by_default(self):
        config = self._make_config()
        assert config.compile_ranges == []
        assert not config.has_compile_ranges

    def test_compile_ranges_from_split_points(self):
        config = self._make_config(compile_ranges_split_points=[64, 256, 1024])
        ranges = config.compile_ranges

        assert len(ranges) == 3
        assert ranges[0] == Range(start=1, end=64)
        assert ranges[1] == Range(start=65, end=256)
        assert ranges[2] == Range(start=257, end=1024)

    def test_compile_ranges_sorted(self):
        # Split points should be sorted internally
        config = self._make_config(compile_ranges_split_points=[1024, 64, 256])
        ranges = config.compile_ranges

        assert ranges[0].end == 64
        assert ranges[1].end == 256
        assert ranges[2].end == 1024

    def test_has_compile_ranges(self):
        config = self._make_config(compile_ranges_split_points=[64])
        assert config.has_compile_ranges

    def test_max_compile_range_size(self):
        config = self._make_config(compile_ranges_split_points=[64, 256, 1024])
        assert config.max_compile_range_size == 1024

    def test_dynamic_shapes_type_default(self):
        config = self._make_config()
        assert config.dynamic_shapes_type == DynamicShapesType.BACKED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
