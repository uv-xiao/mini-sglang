"""Unit tests for CompileRunner and compile configuration."""

from __future__ import annotations

import torch
from minisgl.distributed import DistributedInfo
from minisgl.engine.config import DynamicShapesType, EngineConfig, Range
from minisgl.engine.compile import RangeEntry


# ============================================================================
# Range Tests
# ============================================================================

def test_range_contains():
    """Range should correctly check membership."""
    r = Range(start=1, end=64)
    assert 1 in r
    assert 32 in r
    assert 64 in r
    assert 0 not in r
    assert 65 not in r


def test_range_is_single_size():
    """Range should detect single-size ranges."""
    assert Range(start=1, end=1).is_single_size()
    assert Range(start=64, end=64).is_single_size()
    assert not Range(start=1, end=64).is_single_size()


def test_range_hash():
    """Equal ranges should have equal hashes."""
    r1 = Range(start=1, end=64)
    r2 = Range(start=1, end=64)
    r3 = Range(start=65, end=256)
    assert hash(r1) == hash(r2)
    assert hash(r1) != hash(r3)
    # Can be used as dict key
    d = {r1: "value"}
    assert d[r2] == "value"


def test_range_repr():
    """Range repr should be readable."""
    r = Range(start=1, end=64)
    assert repr(r) == "Range[1, 64]"


# ============================================================================
# DynamicShapesType Tests
# ============================================================================

def test_dynamic_shapes_type_values():
    """DynamicShapesType should have correct string values."""
    assert DynamicShapesType.BACKED.value == "backed"
    assert DynamicShapesType.UNBACKED.value == "unbacked"
    assert DynamicShapesType.BACKED_SIZE_OBLIVIOUS.value == "backed_size_oblivious"


def test_dynamic_shapes_type_from_string():
    """DynamicShapesType should be constructible from string."""
    assert DynamicShapesType("backed") == DynamicShapesType.BACKED
    assert DynamicShapesType("unbacked") == DynamicShapesType.UNBACKED


# ============================================================================
# EngineConfig Compile Ranges Tests
# ============================================================================

def _make_config(**kwargs) -> EngineConfig:
    """Helper to create EngineConfig with defaults."""
    defaults = {
        "model_path": "test/model",
        "tp_info": DistributedInfo(0, 1),
        "dtype": torch.float16,
    }
    defaults.update(kwargs)
    return EngineConfig(**defaults)


def test_compile_ranges_empty_by_default():
    """compile_ranges should be empty when no split points specified."""
    config = _make_config()
    assert config.compile_ranges == []
    assert not config.has_compile_ranges
    assert config.max_compile_range_size is None


def test_compile_ranges_from_split_points():
    """compile_ranges should be computed from split points."""
    config = _make_config(compile_ranges_split_points=[64, 256, 1024])
    ranges = config.compile_ranges

    assert len(ranges) == 3
    assert ranges[0] == Range(start=1, end=64)
    assert ranges[1] == Range(start=65, end=256)
    assert ranges[2] == Range(start=257, end=1024)


def test_compile_ranges_sorted():
    """Split points should be sorted internally."""
    config = _make_config(compile_ranges_split_points=[1024, 64, 256])
    ranges = config.compile_ranges

    # Should still produce correct ranges
    assert ranges[0].end == 64
    assert ranges[1].end == 256
    assert ranges[2].end == 1024


def test_compile_ranges_single_point():
    """Single split point should create single range."""
    config = _make_config(compile_ranges_split_points=[64])
    ranges = config.compile_ranges

    assert len(ranges) == 1
    assert ranges[0] == Range(start=1, end=64)


def test_has_compile_ranges():
    """has_compile_ranges should reflect whether ranges are configured."""
    config_with = _make_config(compile_ranges_split_points=[64])
    config_without = _make_config()

    assert config_with.has_compile_ranges
    assert not config_without.has_compile_ranges


def test_max_compile_range_size():
    """max_compile_range_size should return largest range end."""
    config = _make_config(compile_ranges_split_points=[64, 256, 1024])
    assert config.max_compile_range_size == 1024


def test_dynamic_shapes_type_default():
    """dynamic_shapes_type should default to BACKED."""
    config = _make_config()
    assert config.dynamic_shapes_type == DynamicShapesType.BACKED


def test_dynamic_shapes_type_custom():
    """dynamic_shapes_type should be configurable."""
    config = _make_config(dynamic_shapes_type=DynamicShapesType.UNBACKED)
    assert config.dynamic_shapes_type == DynamicShapesType.UNBACKED


# ============================================================================
# RangeEntry Tests
# ============================================================================

def test_range_entry_defaults():
    """RangeEntry should have correct defaults."""
    r = Range(1, 64)
    entry = RangeEntry(compile_range=r)

    assert entry.compile_range == r
    assert entry.compiled is False
    assert entry.runnable is None


def test_range_entry_mutable():
    """RangeEntry fields should be mutable."""
    entry = RangeEntry(compile_range=Range(1, 64))

    entry.compiled = True
    entry.runnable = lambda: None

    assert entry.compiled is True
    assert entry.runnable is not None


# ============================================================================
# Range Dispatch Logic Tests
# ============================================================================

def test_range_dispatch():
    """Batch sizes should dispatch to correct ranges."""
    compile_ranges = [Range(1, 64), Range(65, 256), Range(257, 1024)]

    def find_range(bs: int) -> Range | None:
        for r in compile_ranges:
            if bs in r:
                return r
        return None

    # First range [1, 64]
    assert find_range(1) == Range(1, 64)
    assert find_range(32) == Range(1, 64)
    assert find_range(64) == Range(1, 64)

    # Second range [65, 256]
    assert find_range(65) == Range(65, 256)
    assert find_range(100) == Range(65, 256)
    assert find_range(256) == Range(65, 256)

    # Third range [257, 1024]
    assert find_range(257) == Range(257, 1024)
    assert find_range(500) == Range(257, 1024)
    assert find_range(1024) == Range(257, 1024)

    # Out of range
    assert find_range(0) is None
    assert find_range(1025) is None


def test_o_r_complexity():
    """Should have O(R) ranges, not O(N) individual sizes."""
    config = _make_config(compile_ranges_split_points=[64, 256, 1024])

    # R = 3 ranges
    assert len(config.compile_ranges) == 3

    # Verify all batch sizes 1-1024 are covered
    for bs in [1, 32, 64, 65, 128, 256, 257, 512, 1024]:
        found = False
        for r in config.compile_ranges:
            if bs in r:
                found = True
                break
        assert found, f"Batch size {bs} not covered by any range"


if __name__ == "__main__":
    # Run tests manually
    import sys

    tests = [
        test_range_contains,
        test_range_is_single_size,
        test_range_hash,
        test_range_repr,
        test_dynamic_shapes_type_values,
        test_dynamic_shapes_type_from_string,
        test_compile_ranges_empty_by_default,
        test_compile_ranges_from_split_points,
        test_compile_ranges_sorted,
        test_compile_ranges_single_point,
        test_has_compile_ranges,
        test_max_compile_range_size,
        test_dynamic_shapes_type_default,
        test_dynamic_shapes_type_custom,
        test_range_entry_defaults,
        test_range_entry_mutable,
        test_range_dispatch,
        test_o_r_complexity,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"✓ {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
