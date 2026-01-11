# Torch.compile Support for Mini-SGLang

## Overview

Mini-sglang supports torch.compile as an execution mode alongside eager and cudagraph modes.

### Execution Modes

| Mode | torch.compile | CUDA Graph | Use Case |
|------|---------------|------------|----------|
| `eager` | No | No | Debugging |
| `cudagraph` | No | Yes | Default, best performance |
| `compile` | Yes | No | ~8-9% faster than raw eager |

## Architecture

### Key Components

```
Engine
├── model: BaseLLMModel
├── ctx: ForwardContext          # Thread-local context for runtime metadata
├── graph_runner: GraphRunner    # For cudagraph mode
└── compile_runner: CompileRunner  # For compile mode
    ├── compile_ranges: List[Range]
    ├── range_entries: Dict[Range, RangeEntry]
    └── backend: "eager" | "inductor"
```

### Compile Ranges

Uses vLLM's approach: compile ONE graph per batch size range with dynamic shapes.

```python
# Split points [256] creates range [1, 256]
compile_ranges_split_points = [256]

# Each range gets ONE compiled graph (not one per batch size)
```

### Custom Ops

All custom kernels registered as torch.library custom ops with FakeTensor implementations:

| Op | Purpose |
|----|---------|
| `minisgl::indexing` | Embedding lookup |
| `minisgl::attention` | FlashInfer attention |
| `minisgl::apply_rotary` | Rotary embeddings |
| `minisgl::rmsnorm` | RMSNorm |
| `minisgl::silu_and_mul` | SiLU activation |

### ForwardContext Pattern

Runtime metadata passed through thread-local context, accessed inside custom ops:

```python
# Set context BEFORE compiled graph
with set_forward_context(attn_metadata, kvcache, ...):
    logits = compiled_forward(input_ids)

# Access context INSIDE custom ops (opaque to compiler)
@torch.library.custom_op("minisgl::attention", ...)
def attention_op(q, k, v, layer_id):
    ctx = get_forward_context()
    return ctx.wrapper.run(q, paged_kv_cache=ctx.kv_cache)
```

## Configuration

### CLI Arguments

```bash
python -m minisgl.server --model-path ... \
  --compile-mode compile \
  --compile-ranges 256 \
  --dynamic-shapes-type backed
```

### CompileMode Options

- `eager`: No compilation
- `cudagraph`: CUDA graph capture (default)
- `compile`: torch.compile with eager backend

### CompileBackend Options

- `eager`: Fast compile, uses custom kernels (default)
- `inductor`: Full Triton codegen (slow compile)

## Performance

### Benchmark Results (Qwen3-0.6B, no CUDA graphs)

| Mode | Throughput | Init Time |
|------|------------|-----------|
| Eager | 576-2156 tok/s | 3.3s |
| Compile | 630-2326 tok/s (+8-9%) | 69s |

### Why Compile Mode is Faster

- CUDA kernel times identical (~75ms)
- CPU overhead reduced ~12% (834ms vs 948ms)
- Eliminates Python interpreter overhead via graph capture

### Why CUDA Graphs are Faster Still

CUDA graphs eliminate ALL CPU overhead by replaying GPU commands directly from GPU memory.

## References

- [vLLM torch.compile blog](https://blog.vllm.ai/2025/08/20/torch-compile.html)
- [vLLM torch.compile docs](https://docs.vllm.ai/en/latest/design/torch_compile/)
