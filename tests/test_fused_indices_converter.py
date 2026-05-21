# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

import pytest
import torch


def _load_fused_indices_converter():
    path = (
        Path(__file__).parents[1]
        / "cosmos_rl/policy/kernel/megatron_moe/fused_indices_converter.py"
    )
    spec = importlib.util.spec_from_file_location("fused_indices_converter", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _reference_indices_to_multihot(indices, probs, num_experts):
    num_tokens = indices.shape[0]
    routing_map = torch.zeros(
        (num_tokens, num_experts), dtype=torch.bool, device=indices.device
    )
    probs_full = torch.zeros(
        (num_tokens, num_experts), dtype=probs.dtype, device=probs.device
    )

    valid_mask = (indices != -1) & (indices < num_experts)
    valid_indices = indices[valid_mask]
    row_indices = torch.arange(num_tokens, device=indices.device).repeat_interleave(
        valid_mask.sum(dim=1)
    )
    routing_map[row_indices, valid_indices] = True
    probs_full[row_indices, valid_indices] = probs[valid_mask]
    return routing_map, probs_full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("num_tokens", "num_experts", "topk"),
    [(7, 8, 2), (128, 64, 4), (1024, 128, 8)],
)
def test_scatter_indices_to_multihot_matches_reference(num_tokens, num_experts, topk):
    converter = _load_fused_indices_converter()
    torch.manual_seed(1234)
    device = torch.device("cuda")

    scores = torch.randn(num_tokens, num_experts, device=device)
    indices = torch.topk(scores, topk, dim=1).indices

    probs = torch.randn(num_tokens, topk, device=device, requires_grad=True)
    probs_ref = probs.detach().clone().requires_grad_(True)

    routing_map, probs_full = converter.scatter_indices_to_multihot(
        indices, probs, num_experts
    )
    routing_map_ref, probs_full_ref = _reference_indices_to_multihot(
        indices, probs_ref, num_experts
    )

    assert torch.equal(routing_map, routing_map_ref)
    assert torch.allclose(probs_full, probs_full_ref)

    grad = torch.randn_like(probs_full)
    (probs_full * grad).sum().backward()
    (probs_full_ref * grad).sum().backward()
    assert torch.allclose(probs.grad, probs_ref.grad)
