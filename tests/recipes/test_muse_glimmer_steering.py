# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA tests for Muse-Glimmer Schema-v2 runtime steering sidecars."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights

from hyperflare_recipes.components.steering import (
    STEERING_BUFFER,
    STEERING_PARAMETER,
    SteeringSidecarV2,
)
from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.muse_glimmer.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoder
from hyperflare_recipes.recipes.muse_glimmer.recipe import MuseGlimmerParameters, RECIPE


def _write_schema_v2_sidecar(
    path: Path,
    *,
    hidden: int = 64,
    layers: tuple[int, ...] = (1, 3),
    rank: int = 2,
    strength: float | list[float] = 1.15,
    oblique: bool = True,
    seed: int = 7,
) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        q, _ = torch.linalg.qr(torch.randn((hidden, rank), generator=gen, dtype=torch.float32))
        basis = q.T.contiguous()
        tensors[f"layers.{layer}.basis"] = basis
        if isinstance(strength, list):
            tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        else:
            tensors[f"layers.{layer}.strength"] = torch.tensor(float(strength), dtype=torch.float32)
        if oblique:
            raw = basis + 0.15 * torch.randn((rank, hidden), generator=gen, dtype=torch.float32)
            # Biorthogonalize so read_basis @ basis.T == I_rank.
            rb = torch.linalg.solve(raw @ basis.T, raw).contiguous()
            tensors[f"layers.{layer}.read_basis"] = rb
    metadata = {
        "format": "flare-runtime-steering-v2",
        "schema_version": "2",
        "read_site": "post_o_proj",
    }
    save_file(tensors, str(path), metadata=metadata)
    return path


def _param_context() -> ParameterContext:
    return ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1)


def test_parameters_validate_and_manifest_digest(tmp_path: Path):
    sidecar = _write_schema_v2_sidecar(tmp_path / "muse_v2.safetensors")
    params = MuseGlimmerParameters(steering_sidecar=str(sidecar))
    ctx = _param_context()
    params.validate(ctx)

    entries = params.manifest_parameters(ctx)
    expected_digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert ("muse_glimmer.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, expected_digest) in entries

    # Unsteered default emits no steering manifest parameter.
    default_entries = MuseGlimmerParameters().manifest_parameters(ctx)
    assert all(name != "muse_glimmer.steering_sidecar_sha256" for name, _, _ in default_entries)

    # PreparationConfig forwards the sidecar path.
    cfg = PreparationConfig(parameters=params, draft_snapshot=tmp_path)
    assert cfg.steering_sidecar == str(sidecar)


def test_parameters_reject_blank_or_missing_sidecar(tmp_path: Path):
    with pytest.raises(ValueError, match="non-empty"):
        MuseGlimmerParameters(steering_sidecar="   ")

    missing = MuseGlimmerParameters(steering_sidecar=str(tmp_path / "missing.safetensors"))
    with pytest.raises(UsageError, match="does not exist"):
        missing.validate(_param_context())


def test_steering_sidecar_cli_flag_registered():
    spec = RECIPE.parameters.__dataclass_fields__["steering_sidecar"].metadata["ignition_param_spec"]
    assert spec.flag == "--steering-sidecar"
    assert spec.scope == ParameterScope.COMBINE
    assert spec.status_label("/tmp/cobalt-v2.safetensors") == "steering sidecar (cobalt-v2.safetensors)"
    assert spec.status_label(None) is None


def test_contract_binds_steering_across_all_text_forward_kinds():
    pool = SimpleNamespace(
        kv_dtype=torch.float8_e4m3fn,
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
            regions=(),
        ),
        pages={},
    )
    buffers = {
        "state_pool": torch.zeros((4, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 2), dtype=torch.int32),
        STEERING_BUFFER: torch.zeros((4,), dtype=torch.float32),
    }
    base_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask")
    steered_fields = (*base_fields, STEERING_BUFFER)
    signatures = {
        "prefill64": GraphSignature("prefill", 1, 64, (*steered_fields, "token_ids", "query_lengths", "page_tables")),
        "scored_prefill64": GraphSignature(
            "scored_prefill", 1, 64, (*steered_fields, "token_ids", "query_lengths", "page_tables", "prompt_target_tokens")
        ),
        "decode4": GraphSignature("decode", 4, 1, (*steered_fields, "query_lengths", "page_tables")),
        "speculative4x8-tokens32": GraphSignature("speculative", 4, 8, (*steered_fields, "query_lengths", "page_tables")),
        "resume4": GraphSignature("resume", 4, 1, steered_fields),
        "init4": GraphSignature("init", 4, 1, ("request_state_rows",)),
    }

    contract = prepare_contract(signatures, buffers, pool, vocabulary=1024, steering=True)
    assert len(contract["core_parameters"]) == 1
    param = contract["core_parameters"][0]
    assert param == {"name": STEERING_PARAMETER, "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    graphs = {g["graph"]: g for g in contract["graphs"]}
    for name in ("prefill64", "scored_prefill64", "decode4", "speculative4x8-tokens32", "resume4"):
        steering_inputs = [b for b in graphs[name]["inputs"] if b["buffer"] == STEERING_BUFFER]
        assert len(steering_inputs) == 1
        assert steering_inputs[0]["parameter"] == STEERING_PARAMETER
    assert STEERING_BUFFER not in {b["buffer"] for b in graphs["init4"]["inputs"]}

    unsteered_sigs = {
        k: dataclasses.replace(v, inputs=tuple(f for f in v.inputs if f != STEERING_BUFFER))
        for k, v in signatures.items()
    }
    unsteered = prepare_contract(unsteered_sigs, buffers, pool, vocabulary=1024, steering=False)
    assert not unsteered.get("core_parameters")


def test_sidecar_validation_and_rebuild_weight_declaration(tmp_path: Path):
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "valid.safetensors", hidden=64, layers=(0, 2))
    loaded = SteeringSidecarV2.load(
        sidecar_path,
        torch.device("cpu"),
        hidden_size=64,
        layer_count=4,
        label="Muse-Glimmer",
    )
    assert set(loaded.layers.keys()) == {0, 2}

    # Wrong hidden width fails closed.
    with pytest.raises(ValueError, match="shape"):
        SteeringSidecarV2.load(
            sidecar_path,
            torch.device("cpu"),
            hidden_size=128,
            layer_count=4,
            label="Muse-Glimmer",
        )

    # pre_o_proj read_site fails closed (unsupported on Muse-Glimmer).
    pre_path = tmp_path / "pre_o_proj.safetensors"
    q, _ = torch.linalg.qr(torch.randn((64, 1), dtype=torch.float32))
    save_file(
        {
            "layers.0.basis": q.T.contiguous(),
            "layers.0.read_basis": torch.randn((1, 64), dtype=torch.float32),
            "layers.0.strength": torch.tensor(1.0, dtype=torch.float32),
        },
        str(pre_path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2", "read_site": "pre_o_proj"},
    )
    with pytest.raises(ValueError, match="read_site|pre_o_proj"):
        SteeringSidecarV2.load(
            pre_path,
            torch.device("cpu"),
            hidden_size=64,
            layer_count=4,
            label="Muse-Glimmer",
        )

    # declare_weights registers the steering component.
    fake_weights = SimpleNamespace(
        embedding=torch.zeros((8, 64), dtype=torch.bfloat16),
        norm=torch.ones((64,), dtype=torch.bfloat16),
        head=torch.zeros((8, 64), dtype=torch.bfloat16),
        draft=None,
        vision=None,
        steering=loaded,
        layers=(),
    )
    declared = declare_weights(fake_weights, components=("embedding", "norm", "head", "draft", "vision", "steering"))
    assert ("steering", "steering") in declared.components


def test_decoder_validates_steering_scale_metadata_fail_fast(tmp_path: Path):
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "s.safetensors", hidden=64, layers=(0,))
    loaded = SteeringSidecarV2.load(
        sidecar_path, torch.device("cpu"), hidden_size=64, layer_count=2, label="Muse-Glimmer"
    )
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.weights = SimpleNamespace(steering=loaded)
    decoder.metadata = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64), steering_scale=None)
    with pytest.raises(ValueError, match="metadata.steering_scale"):
        decoder._validate_steering_metadata(decoder.metadata, torch.device("cpu"))

    bad_dtype = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        steering_scale=torch.zeros((4, 1), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="FP32"):
        decoder._validate_steering_metadata(bad_dtype, torch.device("cpu"))


def _reference_post_mlp_steer(hidden: torch.Tensor, layer_steering, scale: torch.Tensor) -> torch.Tensor:
    out = hidden.clone()
    active = scale[:, 0] != 0.0
    if not bool(active.any()):
        return out
    x = hidden[active].float()
    b = layer_steering.basis.float()
    rb = b if layer_steering.read_basis is None else layer_steering.read_basis.float()
    s = layer_steering.strength
    if isinstance(s, torch.Tensor):
        s_vec = s.float().reshape(1, -1)
    else:
        s_vec = torch.full((1, b.shape[0]), float(s), dtype=torch.float32, device=x.device)
    proj = (x @ rb.T) * (scale[active] * s_vec)
    y = (x - proj @ b).to(hidden.dtype)
    out[active] = y
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rank,oblique,vec_strength", [(1, False, False), (2, True, False), (3, True, True)])
def test_cuda_post_mlp_steering_parity_bit_exact_zero_and_mixed_batch(
    tmp_path: Path, rank: int, oblique: bool, vec_strength: bool
):
    device = torch.device("cuda")
    hidden = 6656
    strength = [0.85, 1.15, 1.4][:rank] if vec_strength else 1.15
    sidecar_path = _write_schema_v2_sidecar(
        tmp_path / f"r{rank}_{oblique}_{vec_strength}.safetensors",
        hidden=hidden,
        layers=(14,),
        rank=rank,
        strength=strength,
        oblique=oblique,
    )
    loaded = SteeringSidecarV2.load(
        sidecar_path, device, hidden_size=hidden, layer_count=52, label="Muse-Glimmer"
    )
    layer_steering = loaded.layers[14]

    gen = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn((8, hidden), generator=gen, device=device, dtype=torch.bfloat16)

    # 1. Scale 0.0 is strictly bit-exact (uint16 equality) across all rows.
    zeros = torch.zeros((8, 1), device=device, dtype=torch.float32)
    y0 = PreparedDecoder._apply_layer_steering(x, layer_steering, zeros)
    assert torch.equal(y0.view(torch.uint16), x.view(torch.uint16))

    # 2. Mixed batch [0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.0] matches FP32 reference;
    #    zero/inactive rows remain bit-exact.
    scales = torch.tensor([0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.0], device=device, dtype=torch.float32).unsqueeze(1)
    y_mix = PreparedDecoder._apply_layer_steering(x, layer_steering, scales)
    ref_mix = _reference_post_mlp_steer(x, layer_steering, scales)
    for row in (0, 3, 5, 7):
        assert torch.equal(y_mix[row].view(torch.uint16), x[row].view(torch.uint16))
    for row in (1, 2, 4, 6):
        assert (y_mix[row].float() - ref_mix[row].float()).abs().max().item() <= 2e-2
        assert not torch.equal(y_mix[row], x[row])

    # 3. CUDA graph capture + dynamic scale replay (0.0 -> 1.0 -> 0.0 without recapture).
    buf_x = x.clone()
    buf_s = torch.zeros((8, 1), device=device, dtype=torch.float32)
    buf_out = torch.empty_like(buf_x)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        buf_out.copy_(PreparedDecoder._apply_layer_steering(buf_x, layer_steering, buf_s))
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        buf_out.copy_(PreparedDecoder._apply_layer_steering(buf_x, layer_steering, buf_s))

    buf_s.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_out.view(torch.uint16), x.view(torch.uint16))

    buf_s.copy_(scales)
    graph.replay()
    torch.cuda.synchronize(device)
    for row in (0, 3, 5, 7):
        assert torch.equal(buf_out[row].view(torch.uint16), x[row].view(torch.uint16))
    for row in (1, 2, 4, 6):
        assert (buf_out[row].float() - ref_mix[row].float()).abs().max().item() <= 2e-2

    buf_s.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_out.view(torch.uint16), x.view(torch.uint16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_compiled_post_mlp_steering_matches_eager(tmp_path: Path):
    device = torch.device("cuda")
    hidden = 6656
    sidecar_path = _write_schema_v2_sidecar(
        tmp_path / "compiled_rk2.safetensors", hidden=hidden, layers=(14,), rank=2, strength=1.15, oblique=True
    )
    loaded = SteeringSidecarV2.load(
        sidecar_path, device, hidden_size=hidden, layer_count=52, label="Muse-Glimmer"
    )
    layer_steering = loaded.layers[14]

    def fn(h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return PreparedDecoder._apply_layer_steering(h, layer_steering, s)

    compiled_fn = torch.compile(fn, fullgraph=True)
    gen = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn((4, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    s_zero = torch.zeros((4, 1), device=device, dtype=torch.float32)
    s_mix = torch.tensor([[0.0], [1.0], [0.5], [0.0]], device=device, dtype=torch.float32)

    out_zero = compiled_fn(x, s_zero)
    assert torch.equal(out_zero.view(torch.uint16), x.view(torch.uint16))

    out_mix = compiled_fn(x, s_mix)
    ref_mix = fn(x, s_mix)
    assert torch.equal(out_mix.view(torch.uint16), ref_mix.view(torch.uint16))
