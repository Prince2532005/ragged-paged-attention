"""Check the schedule, the packed CPU implementation and the actual Triton programs."""
import os
import random

import pytest
import torch

from src.ragged import decode_cpu, plan_splits, prepare_decode
from tests.case_generators import random_case
from tests.oracle_sdpa import sdpa_oracle


def test_mixed_batch_budget():
    plan = plan_splits([1, 17, 256, 4000])
    assert plan.counts == (1, 1, 2, 16)
    assert plan.partial_bytes(12, 128) == 124800


@pytest.mark.parametrize("cap", [1, 3, 16, 64])
def test_exact_cover_and_balance(cap):
    rng = random.Random(17)
    for tile in (16, 32, 64, 128):
        lengths = [0, 1, tile - 1, tile, tile + 1] + [rng.randrange(100000) for _ in range(100)]
        plan = plan_splits(lengths, tile=tile, cap=cap)
        assert plan.offsets[0] == 0 and plan.offsets[-1] == len(plan.tasks)
        for i, n in enumerate(lengths):
            lo, hi = plan.offsets[i:i + 2]
            assert hi - lo == min(cap, (n + tile - 1) // tile)
            cursor, sizes = 0, []
            for row, start, stop in plan.tasks[lo:hi]:
                assert row == i and cursor == start < stop <= n and start % tile == 0
                sizes.append((stop - start + tile - 1) // tile)
                cursor = stop
            assert cursor == n
            if sizes:
                assert max(sizes) - min(sizes) <= 1


def test_metadata_validation_and_snapshot():
    table = torch.tensor([[0, -1]])
    args = dict(page_size=16, num_pages=1)
    prepared = prepare_decode(table, torch.tensor([16]), **args)
    for length in [-1, 17, 33]:
        with pytest.raises(ValueError):
            prepare_decode(table, torch.tensor([length]), **args)
    table[0, 0] = 2**32
    assert prepared.table[0, 0].item() == 0
    with pytest.raises(ValueError):
        prepare_decode(table, torch.tensor([1]), **args)
    with pytest.raises(TypeError):
        prepare_decode(table, torch.tensor([1.5]), **args)
    for kw in [dict(cap=0), dict(cap=65), dict(tile=8), dict(tile=32.0)]:
        with pytest.raises(ValueError):
            plan_splits([1], **kw)


@pytest.mark.parametrize("seed", range(int(os.getenv("RAGGED_CASES", "100"))))
def test_cpu_against_sdpa(seed):
    q, k, v, table, lengths, page = random_case(seed, max_seq_len=401)
    batch = prepare_decode(table, lengths, page_size=page, num_pages=len(k),
                           tile=(16, 32, 64, 128)[seed % 4], cap=(1, 3, 16)[seed % 3])
    expected = sdpa_oracle(q, k, v, table, lengths, page)
    torch.testing.assert_close(decode_cpu(q, k, v, batch), expected, atol=2e-5, rtol=2e-5)


def edge_case(lengths, page=16, dim=128, group=6):
    torch.manual_seed(42)
    n = (max(lengths) + page - 1) // page
    # Shared pages in reverse order. Unreferenced slots contain invalid page IDs.
    table = torch.arange(n - 1, -1, -1).repeat(len(lengths), 1)
    for i, length in enumerate(lengths):
        table[i, (length + page - 1) // page:] = -1
    k, v = torch.randn(2, n, page, 2, dim)
    q = torch.randn(len(lengths), 2 * group, dim)
    return q, k, v, table, torch.tensor(lengths), page


def test_extreme_logits_and_split_invariance():
    q, k, v, table, lengths, page = edge_case([0, 1, 17, 256, 4000])
    q *= 40
    expected = sdpa_oracle(q, k, v, table, lengths, page)
    for cap in (1, 3, 16, 64):
        batch = prepare_decode(table, lengths, page_size=page, num_pages=len(k), cap=cap)
        torch.testing.assert_close(decode_cpu(q, k, v, batch), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("lengths", [[0, 0], [0, 15, 16, 17, 543]])
def test_uniform_attention(lengths):
    q, k, v, table, lens, page = edge_case(lengths)
    batch = prepare_decode(table, lens, page_size=page, num_pages=len(k))
    actual = decode_cpu(q, k, v, batch, scale=0.0)
    expected = sdpa_oracle(torch.zeros_like(q), k, v, table, lens, page)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("case", ["empty", "mixed", "tail", *range(12)])
def test_triton_against_sdpa(case):
    from src.kernel_ragged import decode_triton

    if case == "empty":
        data = edge_case([0, 0])
    elif case == "mixed":
        data = edge_case([0, 1, 17, 256, 4000])
    elif case == "tail":
        data = edge_case([1, 7, 16, 31], page=7, dim=32, group=1)
    else:
        data = random_case(case, max_seq_len=401)
    q, k, v, table, lengths, page = data
    q, k, v = q.half(), k.half(), v.half()
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    opts = dict(tile=32, cap=3) if isinstance(case, int) else {}
    batch = prepare_decode(table, lengths, page_size=page, num_pages=len(k), device=device, **opts)
    actual = decode_triton(q.to(device), k.to(device), v.to(device), batch)
    expected = sdpa_oracle(q.float(), k.float(), v.float(), table, lengths, page)
    torch.testing.assert_close(actual.float().cpu(), expected, atol=1e-3, rtol=1e-2)
