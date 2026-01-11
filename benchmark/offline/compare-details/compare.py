#!/usr/bin/env python3
"""Compare eager vs compile mode (no CUDA graphs).

Usage:
    # Quick benchmark
    python benchmark/offline/compare-details/compare.py --mode eager
    python benchmark/offline/compare-details/compare.py --mode compile

    # With profiling
    python benchmark/offline/compare-details/compare.py --mode eager --profile
    python benchmark/offline/compare-details/compare.py --mode compile --profile
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "python"))

import torch

from minisgl.core import SamplingParams
from minisgl.engine.config import DynamicShapesType
from minisgl.llm import LLM


def parse_args():
    parser = argparse.ArgumentParser(description="Compare eager vs compile mode")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--mode", type=str, choices=["eager", "compile"], required=True)
    parser.add_argument("--compile-ranges", type=str, default="256")
    parser.add_argument("--num-seqs", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--num-runs", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="Enable torch profiler")
    parser.add_argument("--output-dir", type=str, default="benchmark/offline/compare-details/traces")
    return parser.parse_args()


def create_llm(args):
    """Create LLM with no CUDA graphs for fair comparison."""
    llm_kwargs = {
        "max_seq_len_override": 4096,
        "max_extend_tokens": 16384,
        "compile_mode": args.mode,
        "cuda_graph_max_bs": 0,  # Disable CUDA graphs
    }
    if args.mode == "compile" and args.compile_ranges:
        llm_kwargs["compile_ranges_split_points"] = [int(x) for x in args.compile_ranges.split(",")]
        llm_kwargs["dynamic_shapes_type"] = DynamicShapesType.BACKED
    return LLM(args.model_path, **llm_kwargs)


def run_benchmark(llm, prompts, sampling_params, num_runs):
    """Run benchmark and return timing stats."""
    tokens_generated = len(prompts) * sampling_params[0].max_tokens
    times = []

    for run in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        llm.generate(prompts, sampling_params)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        times.append(elapsed)
        throughput = tokens_generated / elapsed
        print(f"  Run {run + 1}: {elapsed:.3f}s, {throughput:.1f} tok/s")

    avg_time = sum(times) / len(times)
    return tokens_generated / avg_time


def run_with_profiler(llm, prompts, sampling_params, args):
    """Run with torch profiler and export trace."""
    from torch.profiler import profile, ProfilerActivity

    output_dir = Path(args.output_dir) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        llm.generate(prompts, sampling_params)

    print(f"\n{'='*70}")
    print(f"TOP 10 BY CPU TIME ({args.mode})")
    print("=" * 70)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

    print(f"\n{'='*70}")
    print(f"TOP 10 BY CUDA TIME ({args.mode})")
    print("=" * 70)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

    trace_path = output_dir / f"{args.mode}_trace.json"
    prof.export_chrome_trace(str(trace_path))
    print(f"\nTrace: {trace_path}")


def main():
    args = parse_args()

    print(f"Mode: {args.mode}")
    print(f"Model: {args.model_path}")
    print(f"Sequences: {args.num_seqs}, Max tokens: {args.max_tokens}")

    init_start = time.time()
    llm = create_llm(args)
    init_time = time.time() - init_start
    print(f"Init time: {init_time:.2f}s")

    # Warmup
    llm.generate(["Warmup"], SamplingParams(temperature=0.1, max_tokens=10))
    torch.cuda.synchronize()

    # Prepare prompts
    prompts = [f"Test prompt {i}: " for i in range(args.num_seqs)]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.max_tokens)
        for _ in prompts
    ]

    if args.profile:
        run_with_profiler(llm, prompts, sampling_params, args)
    else:
        print(f"\nRunning {args.num_runs} iterations...")
        avg_throughput = run_benchmark(llm, prompts, sampling_params, args.num_runs)
        print(f"\n{'='*50}")
        print(f"Mode: {args.mode}")
        print(f"Average throughput: {avg_throughput:.1f} tok/s")
        print(f"Init time: {init_time:.2f}s")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()
