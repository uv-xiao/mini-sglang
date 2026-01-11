# Adapted from: https://github.com/GeeeekExplorer/nano-vllm/blob/main/bench.py

import argparse
import time
from random import randint, seed

import torch
from minisgl.core import SamplingParams
from minisgl.engine.config import DynamicShapesType
from minisgl.llm import LLM


def parse_args():
    parser = argparse.ArgumentParser(description="Mini-SGLang Offline Benchmark")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=256)

    # Compile mode options
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="cudagraph",
        choices=["eager", "cudagraph", "compile"],
        help="Execution mode",
    )
    parser.add_argument(
        "--compile-ranges",
        type=str,
        default=None,
        help="Compile range split points, e.g., '64,256,1024'",
    )
    parser.add_argument(
        "--dynamic-shapes-type",
        type=str,
        default="backed",
        choices=["backed", "unbacked", "backed_size_oblivious"],
    )

    return parser.parse_args()


def run_benchmark(args) -> dict:
    """Run benchmark and return metrics."""
    seed(0)

    # Parse compile ranges
    compile_ranges_split_points = None
    if args.compile_ranges:
        compile_ranges_split_points = [int(x.strip()) for x in args.compile_ranges.split(",")]

    # Create LLM with compile options
    llm_kwargs = {
        "max_seq_len_override": 4096,
        "max_extend_tokens": 16384,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "compile_mode": args.compile_mode,
    }

    if compile_ranges_split_points:
        llm_kwargs["compile_ranges_split_points"] = compile_ranges_split_points
        llm_kwargs["dynamic_shapes_type"] = DynamicShapesType(args.dynamic_shapes_type)

    # Initialize LLM (includes compilation warmup)
    init_start = time.time()
    llm = LLM(args.model_path, **llm_kwargs)
    init_time = time.time() - init_start

    # Reset memory stats after init
    torch.cuda.reset_peak_memory_stats()

    # Generate random prompts
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, args.max_output_len))
        for _ in range(args.num_seqs)
    ]

    # Warmup
    llm.generate(["Benchmark: "], SamplingParams(temperature=0.1))

    # Run benchmark
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params)
    gen_time = time.time() - t

    # Collect metrics
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / gen_time
    peak_memory = torch.cuda.max_memory_allocated() / 1e9

    return {
        "mode": args.compile_mode,
        "compile_ranges": args.compile_ranges,
        "total_tokens": total_tokens,
        "gen_time": gen_time,
        "throughput": throughput,
        "init_time": init_time,
        "peak_memory": peak_memory,
    }


def main():
    args = parse_args()
    metrics = run_benchmark(args)

    print(f"\n{'='*60}")
    print(f"Mode: {metrics['mode']}")
    if metrics['compile_ranges']:
        print(f"Compile Ranges: {metrics['compile_ranges']}")
    print(f"{'='*60}")
    print(f"Total Tokens:  {metrics['total_tokens']}")
    print(f"Gen Time:      {metrics['gen_time']:.2f}s")
    print(f"Throughput:    {metrics['throughput']:.2f} tok/s")
    print(f"Init Time:     {metrics['init_time']:.2f}s")
    print(f"Peak Memory:   {metrics['peak_memory']:.2f} GB")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
