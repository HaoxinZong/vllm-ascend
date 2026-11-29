# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.mla_transfer import MLACacheTransferLayout

from .helpers import make_pp_metadata
from .test_pull_worker import make_thread


def make_cache(layout: str, dtype: torch.dtype, padding: int):
    num_blocks, tokens, nope_size, rope_size = 7, 128, 512, 64
    widths = (nope_size, rope_size) if layout == "split" else (nope_size + rope_size,)
    buffers = [torch.full((num_blocks, tokens * width + padding), -9, dtype=dtype) for width in widths]
    if layout == "split":
        nope, rope = (
            buffer[:, : tokens * width].view(num_blocks, tokens, 1, width) for buffer, width in zip(buffers, widths)
        )
        shapes = [(tokens, 1, width) for width in widths]
    elif layout == "fused":
        cache = buffers[0][:, : tokens * widths[0]].view(num_blocks, tokens, 1, widths[0])
        nope, rope = cache[..., :nope_size], cache[..., nope_size:]
        shapes = [(tokens, 1, widths[0])]
    else:
        nope = buffers[0][:, : tokens * nope_size].view(num_blocks, tokens, 1, nope_size)
        rope = buffers[0][:, tokens * nope_size : tokens * widths[0]].view(num_blocks, tokens, 1, rope_size)
        shapes = [(tokens * widths[0],)]
    metadata = dict(
        base_addrs=[buffer.data_ptr() for buffer in buffers],
        block_shapes=shapes,
        block_strides=[buffer.stride(0) * buffer.element_size() for buffer in buffers],
        block_lens=[tokens * width * buffers[0].element_size() for width in widths],
    )
    return buffers, nope, rope, metadata


@pytest.mark.parametrize(
    "local_layout,remote_layout",
    [
        ("fused", "split"),
        ("split", "fused"),
        ("fused", "component"),
        ("component", "fused"),
        ("component", "split"),
        ("split", "component"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("padding", [0, 128])
@pytest.mark.parametrize("sliding", [False, True])
def test_dense_mla_read_writes_final_layout(local_layout, remote_layout, dtype, padding, sliding):
    """Exercise the real receiver's byte addresses, including PCP endpoint selection."""
    buffers, nope, rope, local = make_cache(local_layout, dtype, padding)
    remote_buffers, remote_nope, remote_rope, source = make_cache(remote_layout, dtype, padding + 64)
    torch.manual_seed(1024)
    remote_nope.copy_(torch.randn(remote_nope.shape).to(dtype))
    remote_rope.copy_(torch.randn(remote_rope.shape).to(dtype))
    untouched_source = [buffer.clone() for buffer in remote_buffers]
    expected_nope, expected_rope = nope.clone(), rope.clone()
    local_ids, remote_ids = [4, 1], [2, 5]
    expected_nope[local_ids] = remote_nope[remote_ids]
    expected_rope[local_ids] = remote_rope[remote_ids]
    spec_kwargs = dict(block_size=128, num_kv_heads=1, head_size=576, dtype=dtype)
    spec = SlidingWindowMLASpec(**spec_kwargs, sliding_window=2048) if sliding else MLAAttentionSpec(**spec_kwargs)
    engine = MagicMock()

    def transfer(session, local_addrs, remote_addrs, lengths):
        assert session == "10.1.0.4:9103"
        assert sum(lengths) == len(local_ids) * 128 * 576 * 2
        for local_addr, remote_addr, length in zip(local_addrs, remote_addrs, lengths):
            ctypes.memmove(local_addr, remote_addr, length)
        return 0

    engine.batch_transfer_sync_read.side_effect = transfer
    thread = make_thread(
        engine=engine,
        tp_size=8,
        tp_rank=7,
        kv_cache_specs=[spec],
        kv_caches_base_addr=[local.pop("base_addrs")],
        **{name: [value] for name, value in local.items()},
    )
    thread.vllm_config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    )
    remote = make_pp_metadata(
        pcp_tp_base_addrs={0: {0: [[1]]}, 1: {3: [source.pop("base_addrs")]}},
        **{name: [value] for name, value in source.items()},
    )
    thread._execute_tp_transfer_bucket(0, 1, 3, 2, 4, 1, remote, {0: {(0, 0): [("request", local_ids, remote_ids)]}})
    engine.batch_transfer_sync_read.assert_called_once()
    torch.testing.assert_close(nope, expected_nope, atol=0, rtol=0)
    torch.testing.assert_close(rope, expected_rope, atol=0, rtol=0)
    for buffer in buffers:
        if padding:
            assert torch.all(buffer[:, -padding:] == -9)
    for buffer, expected in zip(remote_buffers, untouched_source):
        torch.testing.assert_close(buffer, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"block_shapes": [(128, 2, 576)]},
        {"block_shapes": [(128, 1, 575)]},
        {"block_shapes": [(128 * 576 + 1,)]},
        {"block_strides": [1]},
        {"block_lens": [1]},
        {"base_addrs": [0]},
        {"base_addrs": [1, 2]},
    ],
)
def test_dense_mla_rejects_invalid_layout_before_transfer(bad_metadata):
    _, _, _, metadata = make_cache("fused", torch.bfloat16, 0)
    metadata.update(bad_metadata)
    with pytest.raises(ValueError, match="Mooncake"):
        MLACacheTransferLayout.from_metadata(**metadata, component_sizes=(512, 64), element_size=2)


def test_dense_mla_token_mismatch_does_not_submit_read():
    _, _, _, local = make_cache("fused", torch.bfloat16, 0)
    _, _, _, source = make_cache("split", torch.bfloat16, 0)
    source["block_shapes"] = [(64, 1, 512), (64, 1, 64)]
    thread = make_thread(
        engine=MagicMock(),
        kv_cache_specs=[MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)],
        kv_caches_base_addr=[local.pop("base_addrs")],
        **{name: [value] for name, value in local.items()},
    )
    remote = make_pp_metadata(
        tp_base_addrs={0: [source.pop("base_addrs")]}, **{name: [value] for name, value in source.items()}
    )
    with pytest.raises(ValueError, match="token/block counts"):
        thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, {0: {(0, 0): [("request", [1], [2])]}})
    thread.engine.batch_transfer_sync_read.assert_not_called()
