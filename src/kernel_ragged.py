"""Packed split-KV Triton kernels for length-aware, paged GQA decode."""

import math
import os

import torch
import triton
import triton.language as tl

from .ragged import PreparedDecode


@triton.jit
def _partials(Q, K, V, Table, Tasks, Partial, Stats, scale,
              WIDTH: tl.constexpr, PAGE: tl.constexpr, KV: tl.constexpr,
              GROUP: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr):
    # Each task owns a nonempty range. All queries in a group reuse the same KV tiles.
    task = tl.program_id(0)
    kv = tl.program_id(1)
    row = tl.load(Tasks + 3 * task)
    start = tl.load(Tasks + 3 * task + 1)
    stop = tl.load(Tasks + 3 * task + 2)
    g = tl.arange(0, 16)
    d = tl.arange(0, D)
    h = kv * GROUP + g
    q_base = row.to(tl.int64) * KV * GROUP + h
    q = tl.load(Q + q_base[:, None] * D + d[None, :], g[:, None] < GROUP, other=0.)
    peak = tl.full((16,), -float("inf"), tl.float32)
    mass = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)

    pos = start
    while pos < stop:
        t = pos + tl.arange(0, TILE)
        valid = t < stop
        page = tl.load(Table + row.to(tl.int64) * WIDTH + t // PAGE, valid, other=0)
        token = page.to(tl.int64) * PAGE + t % PAGE
        addr = (token[:, None] * KV + kv) * D + d[None, :]
        keys = tl.load(K + addr, valid[:, None], other=0.)
        values = tl.load(V + addr, valid[:, None], other=0.)
        scores = tl.dot(q, tl.trans(keys)) * scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_peak = tl.maximum(peak, tl.max(scores, 1))
        correction = tl.exp(peak - next_peak)
        w = tl.exp(scores - next_peak[:, None])
        acc = acc * correction[:, None] + tl.dot(w.to(tl.float16), values)
        mass = mass * correction + tl.sum(w, 1)
        peak = next_peak
        pos += TILE

    dst = task.to(tl.int64) * KV * GROUP + h
    tl.store(Partial + dst[:, None] * D + d[None, :], acc, g[:, None] < GROUP)
    tl.store(Stats + dst * 2, peak, g < GROUP)
    tl.store(Stats + dst * 2 + 1, mass, g < GROUP)


@triton.jit
def _merge(Partial, Stats, Offsets, Out, HEADS: tl.constexpr, D: tl.constexpr,
           LANES: tl.constexpr):
    # One parallel reduction per query head, limited to this row's packed slice.
    row = tl.program_id(0)
    h = tl.program_id(1)
    lo = tl.load(Offsets + row)
    hi = tl.load(Offsets + row + 1)
    d = tl.arange(0, D)
    dst = (row.to(tl.int64) * HEADS + h) * D + d
    if lo == hi:
        tl.store(Out + dst, tl.zeros((D,), tl.float32))
    else:
        s = lo + tl.arange(0, LANES)
        idx = s.to(tl.int64) * HEADS + h
        peak = tl.load(Stats + 2 * idx, s < hi, other=-float("inf"))
        mass = tl.load(Stats + 2 * idx + 1, s < hi, other=0.)
        partial = tl.load(Partial + idx[:, None] * D + d[None, :],
                          s[:, None] < hi, other=0.)
        weight = tl.exp(peak - tl.max(peak, 0))
        result = tl.sum(partial * weight[:, None], 0) / tl.sum(mass * weight, 0)
        tl.store(Out + dst, result)


@torch.no_grad()
def decode_triton(q, k, v, batch: PreparedDecode, *, scale=None):
    """Use a prepared batch on CUDA, or CPU with TRITON_INTERPRET=1 for tests."""
    batch.check(q, k, v)
    if not q.is_cuda and not (q.device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"):
        raise ValueError("requires CUDA or Triton interpreter mode")
    if q.dtype != torch.float16 or any(not x.is_contiguous() for x in (q, k, v)):
        raise ValueError("expected contiguous fp16 Q, K and V")
    _, heads, dim = q.shape
    kv = k.shape[2]
    group = heads // kv
    if dim not in (16, 32, 64, 128) or group > 16:
        raise ValueError("expected head_dim in {16,32,64,128} and GQA ratio <= 16")
    if not batch.plan.tasks:
        return torch.zeros_like(q)
    if q.is_cuda:
        with torch.cuda.device(q.device):
            return _launch(q, k, v, batch, scale)
    return _launch(q, k, v, batch, scale)


def _launch(q, k, v, batch, scale):
    rows, heads, dim = q.shape
    kv = k.shape[2]
    tasks = len(batch.plan.tasks)
    partial = torch.empty((tasks, heads, dim), device=q.device, dtype=torch.float32)
    stats = torch.empty((tasks, heads, 2), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    _partials[(tasks, kv)](
        q, k, v, batch.table, batch.tasks, partial, stats,
        1 / math.sqrt(dim) if scale is None else float(scale),
        batch.table.shape[1], batch.page_size, kv, heads // kv, dim, batch.plan.tile,
        num_stages=1,
    )
    _merge[(rows, heads)](
        partial, stats, batch.offsets, out, heads, dim,
        triton.next_power_of_2(batch.max_splits),
    )
    return out
