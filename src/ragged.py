"""Length-aware split-KV scheduling and a CPU implementation for paged decode."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch


@dataclass(frozen=True)
class SplitPlan:
    """Half-open token ranges and row offsets, in batch order."""

    tasks: tuple[tuple[int, int, int], ...]
    offsets: tuple[int, ...]
    tile: int
    cap: int

    @property
    def counts(self):
        return tuple(b - a for a, b in zip(self.offsets, self.offsets[1:]))

    def partial_bytes(self, query_heads: int, head_dim: int) -> int:
        # One fp32 numerator vector, running maximum and sum per query head.
        return len(self.tasks) * query_heads * (head_dim + 2) * 4


def plan_splits(lengths, *, tile=128, cap=16) -> SplitPlan:
    """Balance whole tiles across at most cap splits per row."""
    if type(tile) is not int or tile not in (16, 32, 64, 128):
        raise ValueError("tile must be 16, 32, 64 or 128")
    if type(cap) is not int or not 1 <= cap <= 64:
        raise ValueError("cap must be an integer in [1, 64]")
    tasks = []
    offsets = [0]
    for row, length in enumerate(lengths):
        if type(length) is not int or not 0 <= length <= 2**31 - tile:
            raise ValueError("lengths must be nonnegative integers within int32 tile bounds")
        tiles = (length + tile - 1) // tile
        count = min(tiles, cap)
        for split in range(count):
            start = (split * tiles // count) * tile
            end = ((split + 1) * tiles // count) * tile
            tasks.append((row, start, min(end, length)))
        offsets.append(len(tasks))
    return SplitPlan(tuple(tasks), tuple(offsets), tile, cap)


@dataclass(frozen=True)
class PreparedDecode:
    """Read-only metadata for one batch. Reuse across layers with the same page map."""

    plan: SplitPlan
    table: torch.Tensor
    tasks: torch.Tensor
    offsets: torch.Tensor
    max_splits: int
    page_size: int
    num_pages: int

    def check(self, q, k, v):
        if q.ndim != 3 or k.ndim != 4 or k.shape != v.shape:
            raise ValueError("expected Q[B,H,D] and matching K,V[P,S,K,D]")
        batch, heads, dim = q.shape
        pages, size, kv_heads, cache_dim = k.shape
        if (pages, size) != (self.num_pages, self.page_size) or batch != self.table.shape[0]:
            raise ValueError("batch or cache geometry differs from the prepared plan")
        if not kv_heads or not heads or heads % kv_heads or dim != cache_dim or not dim:
            raise ValueError("incompatible GQA heads or head dimension")
        if any(t.device != self.table.device for t in (q, k, v)):
            raise ValueError("inputs and prepared metadata must share a device")
        if q.dtype != k.dtype or k.dtype != v.dtype:
            raise TypeError("Q, K and V must have the same dtype")


def prepare_decode(block_table, seq_lens, *, page_size, num_pages, device="cpu",
                   tile=128, cap=16) -> PreparedDecode:
    """Validate host metadata before upload. Unused table entries may contain sentinels."""
    if any(t.device.type != "cpu" or t.dtype not in (torch.int32, torch.int64)
           for t in (block_table, seq_lens)):
        raise TypeError("provide CPU int32/int64 block_table and seq_lens")
    if seq_lens.ndim != 1 or block_table.ndim != 2 or len(seq_lens) != len(block_table):
        raise ValueError("expected block_table[B,M] and seq_lens[B]")
    if (type(page_size) is not int or page_size <= 0
            or type(num_pages) is not int or not 0 <= num_pages < 2**31):
        raise ValueError("invalid cache geometry")
    lengths = seq_lens.tolist()
    plan = plan_splits(lengths, tile=tile, cap=cap)
    for row, length in enumerate(lengths):
        n = (length + page_size - 1) // page_size
        if n > block_table.shape[1]:
            raise ValueError("sequence exceeds block table capacity")
        used = block_table[row, :n]
        if ((used < 0) | (used >= num_pages)).any():
            raise ValueError("physical page index out of bounds")
    # Own the storage so later scheduler updates cannot affect a prepared batch.
    return PreparedDecode(
        plan,
        block_table.to(device=device, dtype=torch.int32, copy=True).contiguous(),
        torch.tensor(plan.tasks, device=device, dtype=torch.int32).reshape(-1, 3),
        torch.tensor(plan.offsets, device=device, dtype=torch.int32),
        max(plan.counts, default=0), page_size, num_pages,
    )


@torch.no_grad()
def decode_cpu(q, k, v, batch: PreparedDecode, *, scale=None):
    """Execute the same packed schedule with fp32 PyTorch operations on CPU."""
    batch.check(q, k, v)
    if q.device.type != "cpu" or q.dtype != torch.float32:
        raise TypeError("decode_cpu requires CPU float32 tensors")
    _, heads, dim = q.shape
    kv = k.shape[2]
    scale = 1 / sqrt(dim) if scale is None else scale
    plan = batch.plan
    partial = q.new_empty((len(plan.tasks), heads, dim))
    stats = q.new_empty((len(plan.tasks), heads, 2))
    for task, (row, start, end) in enumerate(plan.tasks):
        query = q[row].reshape(kv, heads // kv, dim)
        peak = q.new_full((kv, heads // kv), -torch.inf)
        mass = torch.zeros_like(peak)
        acc = torch.zeros_like(query)
        for pos in range(start, end, plan.tile):
            t = torch.arange(pos, min(end, pos + plan.tile))
            page = batch.table[row, t // batch.page_size]
            slot = t % batch.page_size
            keys = k[page, slot].transpose(0, 1)
            values = v[page, slot].transpose(0, 1)
            scores = (query @ keys.transpose(1, 2)) * scale
            new_peak = torch.maximum(peak, scores.amax(-1))
            correction = (peak - new_peak).exp()
            weights = (scores - new_peak[..., None]).exp()
            acc = acc * correction[..., None] + weights @ values
            mass = mass * correction + weights.sum(-1)
            peak = new_peak
        partial[task] = acc.reshape(heads, dim)
        stats[task, :, 0] = peak.flatten()
        stats[task, :, 1] = mass.flatten()

    out = torch.zeros_like(q)
    for row, (lo, hi) in enumerate(zip(plan.offsets, plan.offsets[1:])):
        if lo == hi:
            continue
        peak, mass = stats[lo:hi].unbind(-1)
        factors = (peak - peak.amax(0)).exp()
        numerator = (partial[lo:hi] * factors[..., None]).sum(0)
        out[row] = numerator / (mass * factors).sum(0)[:, None]
    return out
