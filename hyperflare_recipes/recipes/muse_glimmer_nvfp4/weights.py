# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank-local direct transfers of Muse Glimmer NVFP4 projections and BF16 norms."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cached_property
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from .config import PREFIX, ModelConfig
from .draft_config import DraftConfig

VISION_PREFIX = "model.vision_"
_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@dataclass(frozen=True)
class LayerWeights:
    """One decoder layer.

    ``qkv`` rows are ``[q | k | v]`` (``heads × head_dim``, then two ``kv_heads × head_dim`` blocks) and
    ``gate`` is the attention gate on its own: the checkpoint calibrates ``gate_proj`` with a
    ``weight_scale_2`` that differs from q/k/v, which forbids one fused NVFP4 group. Packed NVFP4 gives
    no shape signal on a swapped order, so the loader asserts the fused width instead.
    """
    qkv: object
    gate: object
    output: object
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp: MLPWeights


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    scale_scratch: tuple = ()

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None,
             vision=False, host_allocator=None):
        """``vision`` loads the BF16 tower, adapter and projection; the text-only path reads none of them."""
        before = torch.cuda.memory_allocated(device)
        loading = nullcontext if core_storage is None else core_storage.transient
        with loading(), MuseGlimmerWeightLoader(manifest, device, shard=shard, progress=progress) as loader:
            config = loader.config
            if draft_snapshot is not None:
                config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
            embedding = loader.load_embedding()
            norm = loader.load_tensor(PREFIX + ".norm.weight")
            head = loader.load_head()
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import DraftWeights
            with loading():
                draft = DraftWeights.load(draft_snapshot, config.draft, device, shard, progress=progress)
        tower = None
        if vision:
            from .vision import VisionWeights
            with loading(), DirectWeightLoader(manifest, device, prefixes=(VISION_PREFIX,), progress=progress,
                                               progress_label="Load vision weights") as loader:
                # The mapped-host tower reads garbage on shared-host gb202
                # systems (verified A/B: identical stack, resident tower
                # answers image prompts correctly, mapped tower hallucinates
                # on any image). Keep the BF16 tower resident; the 96 GB
                # deployment does not need the host-memory trim.
                tower = VisionWeights.load(
                    vision_model(manifest.snapshot), loader, host_allocator=None,
                )
        return cls(config, shard, embedding, norm, head, layers, torch.cuda.memory_allocated(device) - before,
                   draft=draft, vision=tower)


def vision_model(snapshot):
    """The canonical tower on the meta device: parameter names for the loader, modules for each vision graph."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionModel

    config = MuseGlimmerVisionConfig(**json.loads((Path(snapshot) / "config.json").read_text())["vision_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        module = MuseGlimmerVisionModel(config)
    return module.eval().requires_grad_(False)


class MuseGlimmerWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config, self.shard = ModelConfig.load(manifest.snapshot), shard
        self.config.validate_shard(shard)

    @cached_property
    def quantization(self):
        return self.config.quantization

    def _selected_names(self):
        return {n for n in super()._selected_names() if n.startswith(PREFIX + ".") or n.startswith("lm_head.")}

    def _dequantize_w4a16(self, prefix):
        if (self.quantization.get(prefix) or {}).get("quant_algo") != "W4A16_NVFP4":
            raise ValueError(f"{prefix}: expected W4A16_NVFP4 quantization")
        source = self._sources[prefix + ".weight"]
        scale = self._sources[prefix + ".weight_scale"]
        scale2 = self._sources[prefix + ".weight_scale_2"]
        rows, packed = source.shape
        hidden = packed * 2
        if (source.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn
                or scale.shape != (rows, hidden // 16)
                or scale2.dtype != torch.float32 or scale2.numel() != 1
                or not bool((torch.isfinite(scale2) & (scale2 > 0)).all())):
            raise ValueError(f"{prefix}: invalid W4A16_NVFP4 storage")
        gain = float(scale2.item())
        out = persistent_empty((rows, hidden), dtype=torch.bfloat16, device=self.device)
        lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=self.device)
        chunk_rows = 4096
        w_buf = torch.empty((chunk_rows, packed), dtype=torch.uint8, device=self.device)
        s_buf = torch.empty((chunk_rows, hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        for start in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - start)
            w = w_buf[:count]
            s = s_buf[:count]
            self._copy(w, source[start:start + count], numeric=False)
            self._copy(s, scale[start:start + count], numeric=False)
            self._session.flush()
            lo = lut[(w & 0x0F).to(torch.int64)]
            hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
            deq = torch.stack((lo, hi), dim=-1).view(count, hidden // 16, 16)
            out[start:start + count].copy_(
                (deq * (s.float() * gain).unsqueeze(-1)).reshape(count, hidden).to(torch.bfloat16)
            )
        record_numeric_tensor(out)
        return out

    def load_embedding(self):
        prefix = PREFIX + ".embed_tokens"
        if prefix in self.quantization:
            return self._dequantize_w4a16(prefix)
        first, last = self.shard.partition(self.config.hidden)
        return self.load_tensor(prefix + ".weight", extent=(slice(None), slice(first, last)))

    def load_head(self):
        first, last, width = self.config.vocabulary_partition(self.shard)
        if "lm_head" in self.quantization:
            head = self._dequantize_w4a16("lm_head")
            return head if (first, last) == (0, head.shape[0]) else persistent_copy(head[first:last])
        head = torch.zeros((width, self.config.hidden), dtype=torch.bfloat16, device=self.device)
        self._copy(head[:last-first], self._sources["lm_head.weight"][first:last])
        self._session.flush()
        return head

    def load_layer(self, layer):
        shard = self.shard
        prefix = f"{PREFIX}.layers.{layer}"
        a = self.config.attention(layer)
        q0, q1 = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        k0, k1 = shard.replicated_partition(a.kv_heads)
        kv = (k0 * a.key_dim, k1 * a.key_dim)
        attn = prefix + ".self_attn"
        qkv = self.load_linear_group(tuple(attn + "." + name + "_proj" for name in ("q", "k", "v")),
                                     row_ranges=((q0, q1), kv, kv))
        gate = self.load_linear(attn + ".gate_proj", rows=(q0, q1))
        heads, kv_heads = a.local(shard)
        if qkv.out_features + gate.out_features != 2 * heads * a.key_dim + kv_heads * (a.key_dim + a.value_dim):
            raise ValueError(f"{attn}: fused q/k/v and gate rows must fill the attention projection scratch")
        intermediate = shard.partition(self.config.intermediate, alignment=128)
        mlp = prefix + ".mlp"
        return LayerWeights(qkv, gate, self.load_linear(attn + ".o_proj", columns=(q0, q1)),
            *self.load_tensors(tuple(prefix + "." + name + ".weight" for name in (
                "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"))),
            MLPWeights(self.load_linear_group((mlp + ".gate_proj", mlp + ".up_proj"), row_ranges=(intermediate, intermediate)),
                       self.load_linear(mlp + ".down_proj", columns=intermediate)))
