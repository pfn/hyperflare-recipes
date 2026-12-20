# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""W4A16 expert checkpoints ship calibrated activation scales that A16 serving does not consume."""

from __future__ import annotations

import pytest

from ignition.preparation.checkpoint import CheckpointError, TensorMetadata

from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_tensors
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import TEXT_PREFIX


def _w4a16_quantization():
    """Mirror a W4A16_NVFP4 checkpoint: experts declared on the group, no per-projection entries."""
    entries = {}
    for layer in range(qwen38.QWEN38_GEOMETRY.num_hidden_layers):
        entries[f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"] = {
            "group_size": 16,
            "quant_algo": "W4A16_NVFP4",
        }
    entries["mtp.layers.0.mlp.experts"] = {"group_size": 16, "quant_algo": "W4A16_NVFP4"}
    return entries


def _tensor_map(quantization, extras=()):
    tensors = {}
    for name, dtype, shape in qwen38.expected_tensors(quantization):
        tensors[name] = TensorMetadata(name, "shard", 0, 0, shape, dtype)
    for name, dtype, shape in extras:
        tensors[name] = TensorMetadata(name, "shard", 0, 0, shape, dtype)
    return tensors


def test_w4a16_expert_activation_scales_are_ignored():
    quantization = _w4a16_quantization()
    geometry = qwen38.QWEN38_GEOMETRY
    extras = []
    for layer in range(geometry.num_hidden_layers):
        for expert in range(geometry.num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                extras.append((
                    f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{expert}.{projection}.input_scale",
                    "F32",
                    (),
                ))
    _validate_tensors(_tensor_map(quantization, extras), quantization, geometry)


def test_input_scale_under_an_unrelated_module_stays_unmapped():
    quantization = _w4a16_quantization()
    geometry = qwen38.QWEN38_GEOMETRY
    extras = [(f"{TEXT_PREFIX}.layers.0.linear_attn.in_proj_a.input_scale", "F32", ())]
    with pytest.raises(CheckpointError, match="unmapped tensor"):
        _validate_tensors(_tensor_map(quantization, extras), quantization, geometry)
