# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 30B single-GPU NVFP4 text and vision preparation with the z-lab DFlash2 drafter."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    ParameterScope,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse Glimmer 30B NVFP4."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar (v1 rank 2 or v2 rank 1..3); v2 accepts scalar or vector"
             " strength in [0, 2] and optional post_o_proj read_basis, not pre_o_proj; scaled per request by"
             " core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )

    def validate(self, context):
        super().validate(context)
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")

    def manifest_parameters(self, context):
        entries = super().manifest_parameters(context)
        if self.steering_sidecar is not None:
            # Weight reuse compares target parameters independently of the forward cache.
            path = Path(self.steering_sidecar).expanduser()
            try:
                with path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {path}: {exc}") from exc
            entries.append(("muse_glimmer_nvfp4.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if ranks is not None or plan.world_size != 1:
        raise ValueError("Muse Glimmer preparation runs on exactly one GPU")
    draft_snapshot = None
    if plan.speculation is not None:
        from huggingface_hub import snapshot_download
        from .draft_config import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
                                                allow_patterns=("config.json", "model.safetensors")))
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
                                    retain_graphs=retain_graphs),
        device=0, draft_snapshot=draft_snapshot)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# Export VRAM inventory (RTX PRO 6000 Blackwell export at --max-concurrency 16): graph scratch pools 2,870.81 MiB +
# capture pool 1,126.00 MiB + disposable vision arena 843.03 MiB + other owned tensors 1,008.16 MiB + graph I/O
# 90.16 MiB.
_GRAPH_BYTES = 6_226_612_060
# The BF16 vision tower, adapter and projection weights stay device-resident: the
# mapped-host tower reads garbage on shared-host gb202 systems, and the 96 GB
# deployment does not need the host-memory trim.

RECIPE = Recipe(name="muse_glimmer_nvfp4", served_model_name="Muse-Glimmer-1.5-30B",
    sampling_defaults=SamplingDefaults(temperature=1., top_p=0.95, top_k=64),
    prepare=prepare, usage=usage,
    checkpoints=(Checkpoint(alias="muse-glimmer-1.5-30b-nvfp4",
        repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        revision="10be8b0abc62ea899ac715f7d9ad29517b203604", architecture="MuseGlimmerForConditionalGeneration",
        stored_bytes=17_401_429_896, device_bytes=28_000_000_000, expansion_bytes=2_000_000_000,
        mapped_host_bytes=0, draft_bytes=1_870_271_176),),
    # Declared context 1,048,576 over the native 131,072; no rope scaling — the sliding layers are bounded at 2048
    # and the full layers carry no positional encoding, so the window is page-bound (ignition/planning.py).
    # Eight admitted requests by default and sixteen at `--max-concurrency 16` on one 96 GB RTX PRO 6000; 128 packed
    # target rows keep the full fifteen-draft depth through eight active requests (served acceptance puts 18% of
    # accepted drafts at depths 8-15) and seven at sixteen.
    context=1048576, page_tokens=128,
    parameters=MuseGlimmerParameters(
        max_concurrency=8, max_concurrency_limit=16, prefill_chunk=4096,
        # The packed round catalog is bounded by `graph_budget` (64 rounds: 17 + 18 + 16 + 13 across batches 8, 4, 2,
        # 1 by default; 9 + 16 + 16 + 13 + 10 across 16, 8, 4, 2, 1 at the ceiling); the manifest requires it declared.
        speculation=SpeculationParameters(draft_tokens=15, max_draft_tokens=15, token_capacity=128,
                                          packed_verification=True, graph_budget=64),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4, image_bytes=128 << 20,
    verification_rows=0,
    # 39 FP8 sliding rings of 2048 × 2 × 128 per key/value, 13 paged full layers at 128-token pages, and with
    # drafting five FP8 draft rings of 2048 × 8 × 128: `continuation_layout` / `page_bytes` at TP1.
    ranks=MappingProxyType({1: RankCosts(62_914_560, 851_968, _GRAPH_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(41_943_040, 851_968, _GRAPH_BYTES)}))
