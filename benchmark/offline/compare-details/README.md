# Eager vs Compile Mode Analysis

Comparing raw eager vs torch.compile (both without CUDA graphs).

## Results (Qwen3-0.6B)

| Mode | Throughput (8 seqs) | Throughput (32 seqs) | Init Time |
|------|---------------------|----------------------|-----------|
| Eager | 576 tok/s | 2156 tok/s | 3.3s |
| Compile | 630 tok/s (+9%) | 2326 tok/s (+8%) | 69s |

**torch.compile is ~8-9% faster** due to reduced CPU overhead (~12% less).

## Profiler Summary

| Metric | Eager | Compile |
|--------|-------|---------|
| Self CPU time | 947.8ms | 834.1ms (-12%) |
| Self CUDA time | 75.7ms | 75.0ms (~same) |

GPU kernel times are identical. Speedup comes from eliminating Python interpreter overhead.

## Usage

```bash
# Benchmark
PYTHONPATH=python python benchmark/offline/compare-details/compare.py --mode eager
PYTHONPATH=python python benchmark/offline/compare-details/compare.py --mode compile

# With profiling
PYTHONPATH=python python benchmark/offline/compare-details/compare.py --mode eager --profile
PYTHONPATH=python python benchmark/offline/compare-details/compare.py --mode compile --profile
```

## Traces

Chrome traces exported to `traces/` directory. View at `chrome://tracing`.
