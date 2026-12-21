# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.config import SchedulerConfig
from vllm.v1.core.sched.scheduler import _balanced_chunk_size

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("num_tokens", "budget", "min_budget", "expected"),
    [
        # Disabled, below min_budget, or already fits in one step
        (33300, 32768, 0, 33300),
        (33300, 2048, 4096, 33300),
        (16384, 32768, 4096, 16384),
        (32768, 32768, 4096, 32768),
        # 2-chunk balanced split (avoids 32768 + 532 ragged tail)
        (33300, 32768, 4096, 16650),
        (32769, 32768, 4096, 16385),
        # 3-chunk balanced split across consecutive steps
        (70000, 32768, 4096, 23334),
        (46666, 32768, 4096, 23333),
        (23333, 32768, 4096, 23333),
    ],
)
def test_balanced_chunk_size(
    num_tokens: int, budget: int, min_budget: int, expected: int
) -> None:
    assert _balanced_chunk_size(num_tokens, budget, min_budget) == expected


def test_scheduler_config_packing_defaults_preserve_existing_behavior() -> None:
    cfg = SchedulerConfig(
        max_num_batched_tokens=1024, max_num_seqs=16, max_model_len=2048
    )
    assert cfg.enable_whole_request_prefill_packing is False
    assert cfg.prefill_packing_lookahead_window == 0
    assert cfg.prefill_packing_max_skips == 2
    assert cfg.balanced_prefill_chunk_min_budget == 0


def test_whole_request_prefill_packing_avoids_tail_split() -> None:
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_model_len=2048,
        enable_whole_request_prefill_packing=True,
        prefill_packing_lookahead_window=0,
    )
    req1 = create_requests(1, num_tokens=600, req_ids=["r1"])[0]
    req2 = create_requests(1, num_tokens=600, req_ids=["r2"])[0]
    scheduler.add_request(req1)
    scheduler.add_request(req2)

    out = scheduler.schedule()
    # Without packing, r2 would be split into 424 + 176 across two steps.
    # With whole-request packing, r2 waits for the next step instead.
    assert out.num_scheduled_tokens == {"r1": 600}
    assert scheduler.waiting.peek_request().request_id == "r2"


def test_prefill_packing_bounded_lookahead_and_aging() -> None:
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_model_len=2048,
        enable_whole_request_prefill_packing=True,
        prefill_packing_lookahead_window=2,
        prefill_packing_max_skips=1,
    )
    req1 = create_requests(1, num_tokens=600, req_ids=["r1"])[0]
    req_big = create_requests(1, num_tokens=600, req_ids=["r_big"])[0]
    req_small = create_requests(1, num_tokens=300, req_ids=["r_small"])[0]
    scheduler.add_request(req1)
    scheduler.add_request(req_big)
    scheduler.add_request(req_small)

    out = scheduler.schedule()
    # r_big does not fit in the remaining 424 tokens, so lookahead skips it once
    # and packs r_small (300 tokens) whole into the same step.
    assert out.num_scheduled_tokens == {"r1": 600, "r_small": 300}
    assert scheduler._prefill_pack_skips["r_big"] == 1
    assert scheduler.waiting.peek_request().request_id == "r_big"


def test_balanced_prefill_chunk_splitting_eliminates_tiny_tail() -> None:
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_model_len=2048,
        balanced_prefill_chunk_min_budget=256,
    )
    req_long = create_requests(1, num_tokens=1100, req_ids=["r_long"])[0]
    scheduler.add_request(req_long)

    out = scheduler.schedule()
    # Instead of 1024 + 76, balanced split schedules 550 on the first chunk.
    assert out.num_scheduled_tokens == {"r_long": 550}
