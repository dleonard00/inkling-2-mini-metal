"""Inkling-2 vision encoder (`inkling2`, `inkling2_loop`).

Covers:
  - Inkling-2-Mini                         (inkling2_loop, model.visual.* 422 BF16, H=2304)
  - Inkling-2-Mini-MTPLX-Optimized-Quality (inkling2_loop, model.visual.* 422 BF16, H=2304)
  - Inkling-2-Small                        (inkling2,      model.visual.* 422 BF16, H=4608)

Architecture highlights:
  - 23-layer ViT with 20x20 native patches + 2x2 adapter merge (40x40 pixel block = 1 LLM token),
    bilinear-interpolated 32x32 learned pos embeddings + 2D RoPE + LayerScale (lambda_1/lambda_2)
    + GELU 2-layer projector (proj_in -> proj_out).
  - Standard 1D causal LLM attention (no M-RoPE, no bidirectional vision mask).
  - Safety resolution cap for multi-megapixel photos: Inkling2ImageProcessor does not resize
    by default, so a 50 MP photo (8640x5760) would create 31,104 tokens (124,416 ViT patches)
    and OOM. We downscale ONLY images exceeding `max_pixels` (default 1,638,400 px = ~1024 tokens,
    configurable via `max_image_pixels` or `MM_INKLING2_MAX_PIXELS`); any image at or below the
    cap is untouched (100% bit-exact with `mlx_vlm.models.inkling2`).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_vlm.models.inkling2.config import ModelConfig
from mlx_vlm.models.inkling2.processing_inkling2 import Inkling2Processor
from mlx_vlm.models.inkling2.vision import VisionModel

from .base import (
    MM_TYPE_IMAGE,
    BaseMultimodalEncoder,
    EncodeResult,
    MediaSpec,
    ParsedRequestMeta,
    apply_selective_quantization,
    detect_in_thinking,
    load_pil_image,
    load_selected_weights,
    mlx_to_bf16_u16,
)

_VIS_PREFIXES = ("model.visual.", "vision_tower.")


def _sanitize_inkling2_vision_key(k: str) -> str:
    if k.startswith("model.visual."):
        sub = k[len("model.visual.") :].removeprefix("backbone.")
        sub = (
            sub.replace("ln_pre.", "pre_layernorm.")
            .replace(".ln_1.", ".layernorm_before.")
            .replace(".ln_2.", ".layernorm_after.")
            .replace(".ls_1.gamma", ".lambda_1")
            .replace(".ls_2.gamma", ".lambda_2")
            .replace(".mlp.c_fc.", ".mlp.fc1.")
            .replace(".mlp.c_proj.", ".mlp.fc2.")
        )
        return sub
    if k.startswith("vision_tower."):
        return k[len("vision_tower.") :]
    return k


def _maybe_cap_image(img: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0 or img.width * img.height <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(img.width * img.height))
    new_w = max(40, int(round(img.width * scale)))
    new_h = max(40, int(round(img.height * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


class Inkling2Encoder(BaseMultimodalEncoder):
    """Vision-only persistent MLX encoder for Inkling-2 (Mini / Mini-MTPLX / Small)."""

    family = "inkling2"
    modalities = ("image",)

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        super().__init__(model_dir, config_dict)
        self.cfg = ModelConfig.from_dict(config_dict)
        self.cfg.vision_config.text_hidden_size = self.cfg.text_config.hidden_size
        self.cfg.vision_config.out_hidden_size = self.cfg.text_config.hidden_size
        self.hidden_size = int(self.cfg.text_config.hidden_size)

        # 1. Load Inkling2Processor (pure numpy/PIL, zero torch)
        self.processor = Inkling2Processor.from_pretrained(str(self.model_dir))
        self.tokenizer = self.processor.tokenizer
        self.image_token_id = int(self.processor.image_token_id)

        # 2. Build VisionModel ONLY (NEVER load model.llm.* NVFP4/MXFP8 weights!)
        self.vision_tower = VisionModel(self.cfg.vision_config)
        raw_weights = load_selected_weights(
            self.model_dir,
            lambda k: k.startswith(_VIS_PREFIXES),
        )
        if not raw_weights:
            raise ValueError(f"No Inkling-2 vision weights found in {self.model_dir}")

        clean_w = {_sanitize_inkling2_vision_key(k): v for k, v in raw_weights.items()}
        quant_cfg = config_dict.get("quantization") or config_dict.get("quantization_config")
        apply_selective_quantization(self.vision_tower, clean_w, quant_cfg, prefix="vision_tower.")
        self.vision_tower.load_weights(list(clean_w.items()), strict=True)
        self.vision_tower.eval()
        mx.eval(self.vision_tower.parameters())

    def _render_prompt(
        self, messages: List[Dict[str, Any]], meta: ParsedRequestMeta
    ) -> tuple[str, bool]:
        kw: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": meta.add_generation_prompt,
        }
        if meta.tools is not None:
            kw["tools"] = meta.tools
        if meta.reasoning_effort is not None:
            kw["reasoning_effort"] = meta.reasoning_effort
        elif meta.enable_thinking is False:
            kw["reasoning_effort"] = "none"
        prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        return prompt_str, detect_in_thinking(prompt_str)

    def _per_image_caps(
        self, images: List[MediaSpec], pil_images: List[Image.Image], meta: ParsedRequestMeta
    ) -> List[int]:
        default_cap = int(os.environ.get("MM_INKLING2_MAX_PIXELS", str(40 * 40 * 1024)))
        caps: List[int] = []
        for spec in images:
            if spec.max_pixels is not None and spec.max_pixels > 0:
                caps.append(int(spec.max_pixels))
            elif meta.max_image_pixels is not None and meta.max_image_pixels > 0:
                caps.append(int(meta.max_image_pixels))
            elif spec.detail == "low":
                caps.append(min(default_cap, 40 * 40 * 256))
            else:
                caps.append(default_cap)

        env_budget = int(os.environ.get("MM_MAX_TOTAL_TOKENS", "16384"))
        budget = meta.max_total_mm_tokens
        if budget is None and len(images) > 1 and env_budget > 0:
            budget = env_budget
        if budget is not None and budget > 0 and len(images) > 0:
            est = sum(
                max(1, math.ceil(min(im.width * im.height, cap) / 1600.0))
                for im, cap in zip(pil_images, caps)
            )
            if est > budget:
                per_img = max(40 * 40 * 64, (budget // len(images)) * 1600)
                caps = [min(c, per_img) for c in caps]
        return caps

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        if videos or audios:
            raise ValueError(
                f"Model family '{self.family}' supports image inputs only (got videos={len(videos)}, audios={len(audios)})"
            )

        prompt_str, in_thinking = self._render_prompt(messages, meta)
        if not images:
            ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
            return EncodeResult(
                input_ids=np.asarray(ids, dtype=np.int32),
                mm_positions=np.zeros((0,), dtype=np.int32),
                mm_embeds_bf16=np.zeros((0, self.hidden_size), dtype=np.uint16),
                hidden_size=self.hidden_size,
                mm_token_types=np.zeros(len(ids), dtype=np.uint8),
                in_thinking=in_thinking,
            )

        default_cap = int(os.environ.get("MM_INKLING2_MAX_PIXELS", str(40 * 40 * 1024)))
        pil_images = [
            load_pil_image(spec, draft_max_pixels=meta.max_image_pixels or default_cap)
            for spec in images
        ]
        caps = self._per_image_caps(images, pil_images, meta)
        sized_images = [_maybe_cap_image(im, cap) for im, cap in zip(pil_images, caps)]

        proc_out = self.processor(images=sized_images, text=[prompt_str])
        for im in pil_images:
            im.close()
        for im in sized_images:
            im.close()
        del pil_images, sized_images
        input_ids_arr = np.asarray(proc_out["input_ids"][0].tolist(), dtype=np.int32)
        pixel_values = proc_out["pixel_values"]
        image_grid_thw = proc_out["image_grid_thw"]

        # Encode one image at a time for minimal peak RSS (VisionModel already loops per grid!)
        grids = np.asarray(image_grid_thw.tolist(), dtype=np.int32)
        feat_list: List[mx.array] = []
        offset = 0
        for g in grids:
            t, r, c = int(g[0]), int(g[1]), int(g[2])
            cnt = r * c
            pv_slice = pixel_values[offset : offset + cnt]
            offset += cnt
            out_i = self.vision_tower(pv_slice, image_grid_thw=mx.array([[t, r, c]], dtype=mx.int32))
            mx.eval(out_i)
            feat_list.append(out_i)
            if len(grids) > 2:
                mx.clear_cache()

        feats = mx.concatenate(feat_list, axis=0) if len(feat_list) > 1 else feat_list[0]
        mx.eval(feats)

        mm_positions = np.where(input_ids_arr == self.image_token_id)[0].astype(np.int32)
        if int(feats.shape[0]) != len(mm_positions):
            raise ValueError(
                f"Inkling2 feature count ({feats.shape[0]}) != placeholder slots ({len(mm_positions)})"
            )

        mm_token_types = np.zeros(len(input_ids_arr), dtype=np.uint8)
        mm_token_types[mm_positions] = MM_TYPE_IMAGE

        return EncodeResult(
            input_ids=np.ascontiguousarray(input_ids_arr, dtype=np.int32),
            mm_positions=np.ascontiguousarray(mm_positions, dtype=np.int32),
            mm_embeds_bf16=mlx_to_bf16_u16(feats),
            hidden_size=self.hidden_size,
            position_ids_3d=None,
            mrope_delta=0,
            mm_token_types=mm_token_types,
            bidir_spans=None,
            embeds_post_scale=False,
            in_thinking=in_thinking,
        )
