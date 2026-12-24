# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipient-header prompt syntax, reasoning_effort template patching, and ATEM tools for Muse-Glimmer."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    annotated_template_asset,
    prepare_frontend as _prepare_frontend,
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset

FRONTEND = c.frontend(
    tools=p.ATEM,
    assistant_marker="<|start|>assistant",
    message_end_markers=["<|eom|>", "<|eot|>"],
    prefix_boundary=None,
)
FRONTEND["image_preparation"] = p.WINDOWED_PATCH_IMAGE_PREPARATION
FRONTEND["image_layout"] = p.WINDOWED_IMAGE_LAYOUT
FRONTEND["image_tokens"] = dict(feature_token=200092, span=None, video_feature_token=200091)
FRONTEND["rejected_tokens"] = []
FRONTEND["reasoning"] = dict(
    kind=p.RECIPIENT_HEADERS,
    open="<|start|>assistant to=self<|message|>",
    close="<|eom|>",
    wrapping_newlines=0,
    terminal_markers=[],
)

_REQUIRED_TOKENS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|start|>": 200022,
    "<|message|>": 200023,
}

_IMAGE_TOKENS = {
    "<|image_start|>": 200080,
    "<|image_end|>": 200081,
    "<|video|>": 200091,
    "<|patch|>": 200092,
}


def prepare_frontend(snapshot: str | Path, *, eos_token_ids, vision: bool = True) -> dict:
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for marker, expected in _REQUIRED_TOKENS.items():
        if tokenizer.token_to_id(marker) != expected:
            raise ValueError(f"Muse-Glimmer requires {marker} token ID {expected}")
    eos_ids = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if 200007 in eos_ids:
        raise ValueError("Muse-Glimmer <|eom|> is an internal message boundary")
    settings = _prepare_frontend(snapshot, eos_token_ids=list(dict.fromkeys([*eos_ids, 200001, 200008])))
    if vision:
        for marker, expected in _IMAGE_TOKENS.items():
            if tokenizer.token_to_id(marker) != expected:
                raise ValueError(f"Muse-Glimmer multimodal frontend requires {marker} token ID {expected}")
        processor_path = snapshot / "processor_config.json"
        if not processor_path.is_file():
            raise ValueError("Muse-Glimmer multimodal frontend requires processor_config.json")
        processor = json.loads(processor_path.read_text())
        if processor.get("processor_class") != "MuseGlimmerProcessor":
            raise ValueError("unsupported Muse-Glimmer processor_class")
        image = processor.get("image_processor")
        if not isinstance(image, dict):
            raise ValueError("Muse-Glimmer processor_config.json requires image_processor")
        max_image_tokens = image.get("max_image_tokens")
        if (
            image.get("image_processor_type") != "MuseGlimmerImageProcessor"
            or image.get("patch_size") != 14
            or image.get("merge_size") != 2
            or image.get("temporal_patch_size") != 2
            or image.get("image_mean") != [0.5, 0.5, 0.5]
            or image.get("image_std") != [0.5, 0.5, 0.5]
            or type(max_image_tokens) is not int
            or not 0 < max_image_tokens <= 4096
        ):
            raise ValueError("unsupported Muse-Glimmer image preprocessing configuration")
        # The windowed layout expands <|video|> into the vid envelope form; the
        # tokenizer must carry each marker atomically for the expansion to
        # re-encode it.
        for marker in ("<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"):
            vid_id = tokenizer.token_to_id(marker)
            if vid_id is None or tokenizer.encode(marker, add_special_tokens=False).ids != [vid_id]:
                raise ValueError(f"Muse Glimmer tokenizer must encode {marker} as one atomic token")
        # The fork-path video pipeline samples at a fixed rate and pairs frames; a
        # checkpoint whose video preprocessor disagrees would decode differently
        # than the reference sampler.
        video = processor.get("video_processor")
        expected = {"fps": 2.0, "temporal_patch_size": 2, "max_video_frame_tokens": 256}
        if not isinstance(video, dict) or any(video.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Muse Glimmer video processor must sample at fps 2.0 with "
                "temporal_patch_size 2 and 256 max frame tokens"
            )
        settings["image"] = {
            "windowed_patch": dict(
                max_image_tokens=max_image_tokens,
                image_mean=image["image_mean"],
                image_std=image["image_std"],
                envelope={"start_token": "<|image_start|>", "end_token": "<|image_end|>"},
                video_token_id=200091,
            )
        }
    return settings


def template_asset(snapshot: str | Path) -> dict:
    """Replace training-only generation spans for MiniJinja and apply verified message marks."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    opening, closing = b"{%- generation %}", b"{%- endgeneration %}"
    if source.count(opening) != 1 or source.count(closing) != 1:
        raise ValueError("Muse-Glimmer chat template must contain one assistant generation span")
    stripped = source.replace(opening, b"{%- if true %}").replace(closing, b"{%- endif %}")
    return annotated_template_asset(
        stripped,
        Path(__file__).with_name("assets") / "chat_template.patch.json",
    )


def runtime_assets(snapshot: str | Path) -> dict:
    snapshot = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": template_asset(snapshot),
    }
