# Ragged split-KV attention for LLM decoding

A four-request batch with context lengths **1, 17, 256 and 4,000** needs just **20 split records** under this scheduler. The fixed 16-way split uses 64. Packing those records reduces fp32 partial-result storage by **68.75%** on that batch.

This extension adds a length-aware scheduler, two Triton kernels, a PyTorch CPU implementation and reproducible tests to an [existing paged-attention implementation](https://github.com/Kare0638/paged-attention-decode/tree/b7dcc93abb3d84a5c56194ca149a9004da0e2e03). The baseline kernels remain unchanged. [Original project notes](README.upstream.md) cover the earlier GPU measurements. This README documents the extension.

## What changes at decode time

With one query token per request, splitting a long context across GPU programs can provide useful parallelism. A fixed grid gives a one-token request the same split count as a 4,000-token request. Even an empty split gets space for a vector, maximum and normalization sum.

The [scheduler](src/ragged.py) counts 128-token tiles per request and allocates at most 16 splits. It balances whole tiles between splits, allowing a short final tile. Every scheduled interval is nonempty. A request with zero tokens gets no interval and a zero output.

| Request | Tokens | Scheduled splits | Range of split IDs |
|---|---:|---:|---|
| A | 1 | 1 | [0, 1) |
| B | 17 | 1 | [1, 2) |
| C | 256 | 2 | [2, 4) |
| D | 4,000 | 16 | [4, 20) |

The [Triton implementation](src/kernel_ragged.py) runs in two passes.

1. Each program reads a task and a KV head. It walks the page table, shares each KV tile across the query group and computes a partial numerator, maximum and softmax sum in fp32.
2. Each query head reads its request's interval from the offsets array. It rescales the partials to a shared maximum and reduces the split axis in parallel. For split maxima `mᵢ`, numerators `aᵢ` and sums `lᵢ`, the output is `Σ(wᵢ aᵢ) / Σ(wᵢ lᵢ)` with `wᵢ = exp(mᵢ − max(m))`.

## Results and limits

[Reproducible report](bench/results/ragged_cpu.json) · [Benchmark code](bench/bench_ragged.py) · [Fixed-split baseline](src/kernel_v4_split_k.py)

| Context lengths | Phase 1 programs, fixed → packed | Partial bytes, fixed → packed | Reduction |
|---|---:|---:|---:|
| 1, 17, 256, 4000 | 128 → 40 | 399,360 → 124,800 | **68.75%** |
| 15, 31, 63, 127 | 128 → 8 | 399,360 → 24,960 | 93.75% |
| 2048 × 4 | 128 → 128 | 399,360 → 399,360 | 0% |
| 4000 × 1 | 32 → 32 | 99,840 → 99,840 | 0% |

These are exact counts from the launch grids and tensor shapes. Each record uses `12 × (128 + 2) × 4 = 6,240` bytes with 12 query heads, 2 KV heads and head dimension 128. The KV cache, outputs, allocator overhead and scheduling metadata are excluded. The mixed case adds 260 bytes for task triples and row offsets. The cache uses 16-token pages.

The largest CPU absolute error across these workloads was **3.58 × 10⁻⁷** against the fp32 reference. The kernels compiled offline for SM80, SM86 and SM89 and ran in the Triton CPU interpreter. **GPU latency, throughput and peak device memory remain unmeasured.** Fewer programs may reduce available parallelism. Planning and metadata upload add work, especially when all rows already need 16 splits.

## Reproduce without a GPU

Use Python 3.12 on Linux. The first two commands set up a clean environment. The local checks used PyTorch 2.10.0+cpu, Triton 3.6.0, NumPy 2.4.2 and pytest 9.0.2.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install triton==3.6.0 numpy==2.4.2 pytest==9.0.2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest tests/test_ragged_compile.py -q
TRITON_INTERPRET=1 RAGGED_CASES=1000 python -m pytest tests/test_ragged.py -q
python -m bench.bench_ragged
```

The [test suite](tests/test_ragged.py) checks exact token coverage, balance, shared pages, invalid metadata, extreme logits, zero lengths and split invariance. Its 1,024 checks include 1,000 randomized CPU comparisons to PyTorch scaled dot-product attention and 15 Triton interpreter cases. The [three offline compilation tests](tests/test_ragged_compile.py) run separately. The CPU path alone needs only PyTorch and pytest.

## Run on NVIDIA hardware

For the laptop benchmark, see the [quick start](GPU_QUICKSTART.md) and run `bash run_gpu.sh` in Ubuntu. To set up manually, use a separate Linux environment with CUDA-enabled PyTorch and Triton, as pinned in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python -m pytest tests/test_ragged.py -q
python -m bench.bench_ragged --cuda --output ragged_gpu.json
```

The GPU benchmark first checks both outputs against the same fp16-rounded reference. It alternates the order of the two implementations over 21 trials of 50 calls each and reports median CUDA event time. Preparation is timed separately once. Include planning cost when evaluating end-to-end serving.

## Use in a decode loop

```python
from src.ragged import prepare_decode
from src.kernel_ragged import decode_triton

batch = prepare_decode(
    block_table_cpu, seq_lens_cpu,
    page_size=k.shape[1], num_pages=k.shape[0], device=q.device,
)
out = decode_triton(q, k, v, batch)
```

Supply integer scheduler metadata on the CPU. Keep the prepared tensors read-only and rebuild the plan when lengths, page mapping or cache geometry change. Layers with identical metadata can share the plan. The GPU path expects contiguous fp16 `Q[B,H,D]` and `K,V[pages,page_size,kv_heads,D]` with `D` in 16, 32, 64 or 128 and 1–16 query heads per KV head. For CPU fp32 inputs, use `device="cpu"` and `src.ragged.decode_cpu`.

## Project history

The [Apache 2.0 license](LICENSE), source history and original benchmark data are retained. This branch replaces the landing page, preserves the previous README in `README.upstream.md` and includes local interpreter and offline compilation tests. The new workload results are in `bench/results/ragged_cpu.json`.
