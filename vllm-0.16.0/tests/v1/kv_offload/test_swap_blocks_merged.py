# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm import _custom_ops as ops


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_swap_blocks_merged_matches_swap_blocks_cpu_to_gpu():
    src = torch.randn((32, 16), dtype=torch.float16, device="cpu", pin_memory=True)
    dst_non_merged = torch.zeros((32, 16), dtype=torch.float16, device="cuda")
    dst_merged = torch.zeros((32, 16), dtype=torch.float16, device="cuda")
    mapping = torch.tensor(
        [[0, 8], [1, 9], [2, 10], [5, 20], [6, 21]], dtype=torch.int64
    )

    block_size_in_bytes = int(src.stride(0) * src.element_size())
    ops.swap_blocks(src, dst_non_merged, block_size_in_bytes, mapping)
    ops.swap_blocks_merged(src, dst_merged, mapping)
    torch.cuda.synchronize()

    torch.testing.assert_close(dst_non_merged, dst_merged)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_swap_blocks_merged_matches_swap_blocks_gpu_to_cpu():
    src = torch.randn((32, 16), dtype=torch.float16, device="cuda")
    dst_non_merged = torch.zeros((32, 16), dtype=torch.float16, device="cpu")
    dst_merged = torch.zeros((32, 16), dtype=torch.float16, device="cpu")
    mapping = torch.tensor([[0, 1], [1, 2], [2, 3], [7, 8]], dtype=torch.int64)

    block_size_in_bytes = int(src.stride(0) * src.element_size())
    ops.swap_blocks(src, dst_non_merged, block_size_in_bytes, mapping)
    ops.swap_blocks_merged(src, dst_merged, mapping)
    torch.cuda.synchronize()

    torch.testing.assert_close(dst_non_merged, dst_merged)
