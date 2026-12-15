"""Report exact tensor sizes and correctness. Optionally time both CUDA paths."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from src.ragged import decode_cpu, prepare_decode
from src.reference import paged_attention_decode_reference

WORKLOADS = {
    "mixed": [1, 17, 256, 4000],
    "short": [15, 31, 63, 127],
    "uniform": [2048] * 4,
    "single": [4000],
}
PAGE, KV, HEADS, DIM, CAP = 16, 2, 12, 128, 16


def make_data(lengths):
    generator = torch.Generator().manual_seed(17)
    n = [(s + PAGE - 1) // PAGE for s in lengths]
    pages = torch.randperm(sum(n), generator=generator, dtype=torch.int32)
    table = torch.full((len(n), max(n)), -1, dtype=torch.int32)
    for row, ids in enumerate(pages.split(n)):
        table[row, :len(ids)] = ids
    q = torch.randn(len(n), HEADS, DIM, generator=generator)
    k, v = torch.randn(2, len(pages), PAGE, KV, DIM, generator=generator)
    return q, k, v, table, torch.tensor(lengths, dtype=torch.int32)


def gpu_comparison(data):
    from src.kernel_ragged import decode_triton
    from src.kernel_v4_split_k import paged_attention_decode_v4

    q, k, v, table, lens = data
    inputs = [x.half().cuda() for x in (q, k, v)]
    expected = paged_attention_decode_reference(*(x.float().cpu() for x in inputs), table, lens)
    table_gpu, lens_gpu = table.cuda(), lens.cuda()
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch = prepare_decode(table, lens, page_size=PAGE, num_pages=len(k), device="cuda", cap=CAP)
    torch.cuda.synchronize()
    setup_us = (time.perf_counter() - start) * 1e6

    def fixed():
        return paged_attention_decode_v4(*inputs, table_gpu, lens_gpu, num_splits=CAP)

    def packed():
        return decode_triton(*inputs, batch)

    errors = {}
    for fn in (fixed, packed):
        output = fn().float().cpu()
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-3)
        errors[fn.__name__] = (output - expected).abs().max().item()
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    samples = {"fixed": [], "packed": []}
    for trial in range(21):
        for fn in ((fixed, packed) if trial % 2 == 0 else (packed, fixed)):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(50):
                fn()
            end.record()
            end.synchronize()
            samples[fn.__name__].append(begin.elapsed_time(end) * 1000 / 50)
    medians = {k: statistics.median(v) for k, v in samples.items()}
    return {
        "device": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "gpu_max_abs_error": errors,
        "fixed_over_packed": medians["fixed"] / medians["packed"],
        "packed_prepare_once_us": setup_us,
        "median_decode_us": medians,
        "samples_us": samples,
    }


def report(lengths, cuda):
    data = make_data(lengths)
    q, k, v, table, lens = data
    prepared = prepare_decode(table, lens, page_size=PAGE, num_pages=len(k), cap=CAP)
    expected = paged_attention_decode_reference(*data)
    actual = decode_cpu(q, k, v, prepared)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    plan = prepared.plan
    fixed = len(lengths) * CAP
    packed = len(plan.tasks)
    result = {
        "lengths": lengths, "splits_per_request": plan.counts,
        "fixed_phase1_programs": fixed * KV, "packed_phase1_programs": packed * KV,
        "fixed_partial_bytes": fixed * HEADS * (DIM + 2) * 4,
        "packed_partial_bytes": plan.partial_bytes(HEADS, DIM),
        "partial_reduction_pct": 100 * (fixed - packed) / fixed,
        "task_and_offset_bytes": 4 * (prepared.tasks.numel() + prepared.offsets.numel()),
        "cpu_max_abs_error": (actual - expected).abs().max().item(),
    }
    if cuda:
        result["cuda"] = gpu_comparison(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also time prepared decode on NVIDIA GPU")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cuda and not torch.cuda.is_available():
        parser.error("--cuda requires a CUDA device")
    torch.set_num_threads(1)
    results = {
        "torch": torch.__version__, "page_size": PAGE, "kv_heads": KV,
        "query_heads": HEADS, "head_dim": DIM, "split_cap": CAP, "tile": 128,
        "workloads": {name: report(lengths, args.cuda) for name, lengths in WORKLOADS.items()},
    }
    if args.cuda:
        import triton

        results.update(cuda_runtime=torch.version.cuda, triton=triton.__version__,
                       trials=21, calls_per_trial=50, warmup_calls=10)
    output = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
