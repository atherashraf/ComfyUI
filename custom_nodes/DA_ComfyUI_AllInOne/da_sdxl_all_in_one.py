import json
import os

import torch
import torch.nn.functional as F

import folder_paths
import comfy.utils
import comfy.samplers
import comfy.model_management
import nodes


# ---------------------------------------------------------------------------
# presets.json loader (with automatic hot-reload on file edit)
# ---------------------------------------------------------------------------
_PRESETS_PATH = os.path.join(os.path.dirname(__file__), "presets.json")
_PRESETS_CACHE = {"mtime": 0.0, "data": {}}


def _load_presets() -> dict:
    """Load presets.json from the root folder, auto-reloading when modified."""
    if not os.path.exists(_PRESETS_PATH):
        print(f"[DA_SDXL] Warning: presets.json not found at {_PRESETS_PATH}")
        return {}

    try:
        mtime = os.path.getmtime(_PRESETS_PATH)
        if mtime != _PRESETS_CACHE["mtime"]:
            with open(_PRESETS_PATH, "r", encoding="utf-8") as f:
                _PRESETS_CACHE["data"] = json.load(f)
            _PRESETS_CACHE["mtime"] = mtime
    except Exception as exc:
        print(f"[DA_SDXL] Error reading presets.json: {exc}")

    return _PRESETS_CACHE["data"]


def _flatten_preset_dict(data: dict, prefix: str = "") -> dict[str, str]:
    """Flatten nested preset dicts into {'group/item': 'prompt text'}."""
    flat = {}
    for k, v in data.items():
        full_key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten_preset_dict(v, full_key))
        else:
            flat[full_key] = str(v or "")
    return flat


def _get_preset_keys(category: str, fallback: list[str]) -> list[str]:
    data = _load_presets().get(category, {})
    if isinstance(data, dict) and data:
        return list(_flatten_preset_dict(data).keys())
    return fallback


def _get_preset_text(category: str, key: str) -> str:
    data = _load_presets().get(category, {})
    if isinstance(data, dict):
        return _flatten_preset_dict(data).get(key, "")
    return ""


# ---------------------------------------------------------------------------
# Model & image helpers
# ---------------------------------------------------------------------------
def _safe_filename_list(*folder_types: str) -> list[str]:
    """Collect unique model filenames from registered folders."""
    filenames = set()
    for folder_type in folder_types:
        try:
            filenames.update(folder_paths.get_filename_list(folder_type))
        except KeyError:
            continue
    return sorted(filenames) or ["none"]


def _optional_choices(default_label: str, *folder_types: str):
    """Collect optional filenames with a custom default first option."""
    filenames = set()
    for folder_type in folder_types:
        try:
            filenames.update(folder_paths.get_filename_list(folder_type))
        except KeyError:
            continue
    choices = [default_label] + sorted(filenames)
    return (choices, {"default": default_label})


def _snap_to_8(value: float, min_val: int = 64, max_val: int = 8192) -> int:
    """Snap a pixel dimension to the nearest multiple of 8 within bounds."""
    snapped = int(round(value / 8.0) * 8)
    return max(min_val, min(max_val, snapped))


def _prepare_mask_2d(mask: torch.Tensor, target_h: int, target_w: int, device) -> torch.Tensor:
    """Normalize a ComfyUI MASK tensor to shape [1, H, W] on target device."""
    print(
        f"[DA_SDXL] Raw mask shape={tuple(mask.shape)}, dtype={mask.dtype}, "
        f"min={float(mask.min()):.4f}, max={float(mask.max()):.4f}"
    )
    if mask.ndim == 2:
        m = mask.unsqueeze(0)
    elif mask.ndim == 3:
        m = mask[:1]
    elif mask.ndim == 4:
        m = mask[:1, 0]
    else:
        raise ValueError(f"Unsupported mask tensor shape: {tuple(mask.shape)}")

    m = m.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    if m.shape[1] != target_h or m.shape[2] != target_w:
        print(f"[DA_SDXL] Resizing mask from {m.shape[2]}x{m.shape[1]} -> {target_w}x{target_h}")
        m = comfy.utils.common_upscale(
            m.unsqueeze(1),
            target_w,
            target_h,
            "bilinear",
            "disabled",
        ).squeeze(1)

    return m


def _feather_mask_2d(mask: torch.Tensor, radius: int = 12) -> torch.Tensor:
    """Soften mask edges so inpainted/outpainted borders blend seamlessly."""
    if radius <= 0:
        return mask.clamp(0.0, 1.0)
    k = radius * 2 + 1
    soft = F.avg_pool2d(mask.unsqueeze(1), kernel_size=k, stride=1, padding=radius).squeeze(1)
    return soft.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------
class SDXLAllInOneNode:

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    FUNCTION = "generate"
    CATEGORY = "DA_SDXL"

    DESCRIPTION = (
        "DA_SDXL image generation, img2img, inpainting, and outpainting "
        "using standard SDXL checkpoints with optional VAE override, LoRA, "
        "styles, style modes, hair color, skin tone, clothes, clothes top/bottom, "
        "shoes & footwear, aurora, backgrounds, lighting, poses, and body shape (via presets.json)."
    )

    def __init__(self):
        self._ckpt_key = None
        self._model = None
        self._clip = None
        self._vae = None

        self._vae_override_key = None
        self._vae_override = None

        self._lora_key = None
        self._lora_model = None
        self._lora_clip = None

    @classmethod
    def INPUT_TYPES(cls):
        ckpts = _safe_filename_list("checkpoints")
        preferred_ckpt = "RealVisXL_V5.0_fp16.safetensors"
        if preferred_ckpt in ckpts:
            ckpts.remove(preferred_ckpt)
            ckpts.insert(0, preferred_ckpt)
        default_ckpt = ckpts[0]

        retouch_keys = _get_preset_keys("retouch", ["none"])
        style_keys = _get_preset_keys("styles", ["none"])
        style_mode_keys = _get_preset_keys("style_mode", ["none"])
        camera_keys = _get_preset_keys("camera_angles", ["none"])
        rotation_keys = _get_preset_keys("subject_rotation", ["none"])
        hair_keys = _get_preset_keys("hair_styles", ["none"])
        hair_color_keys = _get_preset_keys("hair_color", ["none"])
        skin_tone_keys = _get_preset_keys("skin_tone", ["none"])
        piercing_keys = _get_preset_keys("body_piercing", ["none"])
        clothes_keys = _get_preset_keys("clothes", ["none"])
        clothes_top_keys = _get_preset_keys("clothes_top", ["none"])
        clothes_bottom_keys = _get_preset_keys("clothes_bottom", ["none"])
        shoes_and_footwear_keys = _get_preset_keys("shoes_and_footwear", ["none"])
        aurora_keys = _get_preset_keys("aurora", ["none"])
        background_keys = _get_preset_keys("backgrounds", ["none"])
        lighting_keys = _get_preset_keys("lighting", ["none"])
        pose_and_interaction_presets_keys = _get_preset_keys("pose_and_interaction_presets", ["none"])
        body_shape_keys = _get_preset_keys("body_shape", ["none"])
        makup_presets_keys = _get_preset_keys("makeup", ["none"])

        return {
            "required": {
                # --- Core Checkpoint & VAE ---
                "ckpt_name": (ckpts, {"default": default_ckpt}),
                "vae_name": _optional_choices("baked_in", "vae"),

                # --- LoRA ---
                "lora_name": _optional_choices("none", "loras"),

                "lora_strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.01,
                    },
                ),

                "lora_strength_clip": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.01,
                    },
                ),

                # --- Operation & Presets (All above prompt) ---
                "operation": (
                    ["generate", "img2img", "inpaint", "outpaint", "resize", "crop_resize"],
                    {"default": "generate"},
                ),

                "retouch_preset": (
                    retouch_keys,
                    {"default": retouch_keys[0]},
                ),

                "style_preset": (
                    style_keys,
                    {"default": style_keys[0]},
                ),

                "style_mode": (
                    style_mode_keys,
                    {"default": "none" if "none" in style_mode_keys else style_mode_keys[0]},
                ),

                "camera_angle": (
                    camera_keys,
                    {"default": camera_keys[0]},
                ),

                "subject_rotation": (
                    rotation_keys,
                    {"default": rotation_keys[0]},
                ),

                "hair_style": (
                    hair_keys,
                    {"default": hair_keys[0]},
                ),

                "hair_color": (
                    hair_color_keys,
                    {"default": "none" if "none" in hair_color_keys else hair_color_keys[0]},
                ),

                "skin_tone": (
                    skin_tone_keys,
                    {"default": "none" if "none" in skin_tone_keys else skin_tone_keys[0]},
                ),

                "body_piercing": (
                    piercing_keys,
                    {"default": piercing_keys[0]},
                ),

                "clothes_preset": (
                    clothes_keys,
                    {"default": clothes_keys[0]},
                ),

                "clothes_top": (
                    clothes_top_keys,
                    {"default": "none" if "none" in clothes_top_keys else clothes_top_keys[0]},
                ),

                "clothes_bottom": (
                    clothes_bottom_keys,
                    {"default": "none" if "none" in clothes_bottom_keys else clothes_bottom_keys[0]},
                ),

                "shoes_and_footwear": (
                    shoes_and_footwear_keys,
                    {"default": "none" if "none" in shoes_and_footwear_keys else shoes_and_footwear_keys[0]},
                ),

                "aurora_preset": (
                    aurora_keys,
                    {"default": "none" if "none" in aurora_keys else aurora_keys[0]},
                ),

                "background_preset": (
                    background_keys,
                    {"default": "none" if "none" in background_keys else background_keys[0]},
                ),

                "lighting_preset": (
                    lighting_keys,
                    {"default": "none" if "none" in lighting_keys else lighting_keys[0]},
                ),

                "pose_and_interaction_presets": (
                    pose_and_interaction_presets_keys,
                    {"default": "none" if "none" in pose_and_interaction_presets_keys else pose_and_interaction_presets_keys[0]},
                ),

                "body_shape": (
                    body_shape_keys,
                    {"default": "none" if "none" in body_shape_keys else body_shape_keys[0]},
                ),

                "makup_presets": (
                    makup_presets_keys,
                    {"default": "none" if "none" in makup_presets_keys else makup_presets_keys[0]},
                ),

                # --- Prompt ---
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "",
                    },
                ),

                # --- Dimensions & Sampling ---
                "size_mode": (
                    ["fixed", "auto", "scaled"],
                    {"default": "fixed"},
                ),

                "scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 4.0,
                        "step": 0.05,
                    },
                ),

                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                    },
                ),

                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                    },
                ),

                "anchor": (
                    ["center", "left", "right", "top", "bottom"],
                    {"default": "center"},
                ),

                "denoise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                    },
                ),

                "feather_radius": (
                    "INT",
                    {
                        "default": 12,
                        "min": 0,
                        "max": 128,
                        "step": 1,
                    },
                ),

                "steps": (
                    "INT",
                    {
                        "default": 25,
                        "min": 1,
                        "max": 150,
                        "step": 1,
                    },
                ),

                "cfg": (
                    "FLOAT",
                    {
                        "default": 6.5,
                        "min": 1.0,
                        "max": 30.0,
                        "step": 0.1,
                    },
                ),

                "sampler_name": (
                    comfy.samplers.KSampler.SAMPLERS,
                    {"default": "dpmpp_2m"},
                ),

                "scheduler": (
                    comfy.samplers.KSampler.SCHEDULERS,
                    {"default": "karras"},
                ),

                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                    },
                ),

                "batch_size": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                    },
                ),
            },

            "optional": {
                "image_1": ("IMAGE",),
                "mask": ("MASK",),

                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "blurry, low quality, distorted, watermark, text",
                    },
                ),
            },
        }

    @staticmethod
    def _resolve_dimensions(
        size_mode: str,
        width: int,
        height: int,
        scale: float,
        image_1=None,
    ) -> tuple[int, int]:
        """Resolve target width and height snapped to multiples of 8 for SDXL."""
        has_img1 = image_1 is not None
        if has_img1 and image_1.ndim != 4:
            raise ValueError("Expected image_1 format: [B, H, W, C].")

        if size_mode == "fixed":
            return _snap_to_8(width), _snap_to_8(height)

        if not has_img1:
            raise ValueError(f"Connect image_1 when size_mode is '{size_mode}'.")

        img1_h, img1_w = image_1.shape[1], image_1.shape[2]

        if size_mode == "auto":
            return _snap_to_8(img1_w), _snap_to_8(img1_h)

        if size_mode == "scaled":
            return _snap_to_8(img1_w * float(scale)), _snap_to_8(img1_h * float(scale))

        raise ValueError(f"Unsupported size_mode: '{size_mode}'.")

    def _load_checkpoint(self, ckpt_name: str):
        """Load and cache an SDXL checkpoint (model, dual CLIP, baked-in VAE)."""
        if ckpt_name == "none":
            raise ValueError("Select a valid SDXL checkpoint.")

        if self._ckpt_key == ckpt_name and self._model is not None:
            return self._model, self._clip, self._vae

        self._model = None
        self._clip = None
        self._vae = None
        self._ckpt_key = None
        self._lora_key = None
        self._lora_model = None
        self._lora_clip = None

        print(f"[DA_SDXL] Loading checkpoint: {ckpt_name}")
        model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(ckpt_name)

        self._model = model
        self._clip = clip
        self._vae = vae
        self._ckpt_key = ckpt_name
        return model, clip, vae

    def _resolve_vae(self, baked_vae, vae_name: str):
        """Return baked-in VAE or load an optional external VAE override."""
        if not vae_name or vae_name in ("baked_in", "none"):
            return baked_vae

        if self._vae_override_key == vae_name and self._vae_override is not None:
            return self._vae_override

        print(f"[DA_SDXL] Loading external VAE: {vae_name}")
        vae = nodes.VAELoader().load_vae(vae_name)[0]
        self._vae_override = vae
        self._vae_override_key = vae_name
        return vae

    def _apply_lora(self, model, clip, lora_name: str, strength_model: float, strength_clip: float):
        """Optionally apply and cache a LoRA on the model and clip."""
        if not lora_name or lora_name == "none" or (strength_model == 0.0 and strength_clip == 0.0):
            return model, clip

        lora_key = (self._ckpt_key, lora_name, float(strength_model), float(strength_clip))
        if self._lora_key == lora_key and self._lora_model is not None and self._lora_clip is not None:
            return self._lora_model, self._lora_clip

        print(
            f"[DA_SDXL] Loading LoRA: {lora_name} "
            f"(model={strength_model}, clip={strength_clip})"
        )
        lora_model, lora_clip = nodes.LoraLoader().load_lora(
            model,
            clip,
            lora_name,
            float(strength_model),
            float(strength_clip),
        )
        self._lora_key = lora_key
        self._lora_model = lora_model
        self._lora_clip = lora_clip
        return lora_model, lora_clip

    @staticmethod
    def _encode_prompt(clip, text: str):
        """Encode positive or negative prompt with SDXL's dual CLIP."""
        tokens = clip.tokenize(text or "")
        return clip.encode_from_tokens_scheduled(tokens)

    @staticmethod
    def _create_empty_latent(width: int, height: int, batch_size: int = 1):
        """Create an empty SDXL latent tensor (4 channels, 1/8 resolution)."""
        latent = torch.zeros(
            (batch_size, 4, height // 8, width // 8),
            device=comfy.model_management.intermediate_device(),
        )
        return {"samples": latent}

    @staticmethod
    def _prepare_rgb(image: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
        """Trim alpha channel if present and resize image to target dimensions."""
        rgb = image[..., :3]
        if rgb.shape[1] != target_h or rgb.shape[2] != target_w:
            print(f"[DA_SDXL] Resizing image_1 from {rgb.shape[2]}x{rgb.shape[1]} -> {target_w}x{target_h}")
            rgb = comfy.utils.common_upscale(
                rgb.movedim(-1, 1),
                target_w,
                target_h,
                "bicubic",
                "disabled",
            ).movedim(1, -1)
        return rgb

    @torch.inference_mode()
    def generate(
        self,
        ckpt_name,
        vae_name,
        lora_name,
        lora_strength_model,
        lora_strength_clip,
        operation,
        retouch_preset,
        style_preset,
        style_mode,
        camera_angle,
        subject_rotation,
        hair_style,
        hair_color,
        skin_tone,
        body_piercing,
        clothes_preset,
        clothes_top,
        clothes_bottom,
        shoes_and_footwear,
        aurora_preset,
        background_preset,
        lighting_preset,
        pose_and_interaction_presets,
        body_shape,
        makup_presets,
        prompt,
        size_mode,
        scale,
        width,
        height,
        anchor,
        denoise,
        feather_radius,
        steps,
        cfg,
        sampler_name,
        scheduler,
        seed,
        batch_size=1,
        image_1=None,
        mask=None,
        negative_prompt="blurry, low quality, distorted, watermark, text",
    ):
        width, height = self._resolve_dimensions(
            size_mode=size_mode,
            width=width,
            height=height,
            scale=scale,
            image_1=image_1,
        )

        # Compose prompt prefixes from presets.json
        prefixes = []
        for category, value in (
            ("retouch", retouch_preset),
            ("styles", style_preset),
            ("style_mode", style_mode),
            ("camera_angles", camera_angle),
            ("subject_rotation", subject_rotation),
            ("hair_styles", hair_style),
            ("hair_color", hair_color),
            ("skin_tone", skin_tone),
            ("body_piercing", body_piercing),
            ("clothes", clothes_preset),
            ("clothes_top", clothes_top),
            ("clothes_bottom", clothes_bottom),
            ("shoes_and_footwear", shoes_and_footwear),
            ("aurora", aurora_preset),
            ("backgrounds", background_preset),
            ("lighting", lighting_preset),
            ("pose_and_interaction_presets", pose_and_interaction_presets),
            ("body_shape", body_shape),
            ("makeup", makup_presets),
        ):
            if value != "none":
                text = _get_preset_text(category, value)
                if text:
                    prefixes.append(text.strip())

        user_prompt = (prompt or "").strip()
        if user_prompt:
            prefixes.append(user_prompt)

        prompt = " ".join(prefixes)

        print(
            f"[DA_SDXL] === START === {width}x{height} "
            f"(op={operation}, mode={size_mode}, scale={scale}, "
            f"img1={'yes' if image_1 is not None else 'no'}, "
            f"mask={'yes' if mask is not None else 'no'})"
        )
        print(
            f"[DA_SDXL] Presets: retouch={retouch_preset}, style={style_preset}, "
            f"style_mode={style_mode}, cam={camera_angle}, rot={subject_rotation}, "
            f"hair={hair_style}, hair_color={hair_color}, skin_tone={skin_tone}, "
            f"piercing={body_piercing}, clothes={clothes_preset}, top={clothes_top}, "
            f"bottom={clothes_bottom}, shoes={shoes_and_footwear}, aurora={aurora_preset}, "
            f"background={background_preset}, lighting={lighting_preset}, "
            f"pose={pose_and_interaction_presets}, body_shape={body_shape}, makeup={makup_presets}"
        )
        print(
            f"[DA_SDXL] Params: steps={steps} | cfg={cfg} | denoise={denoise} | "
            f"feather={feather_radius} | sampler={sampler_name} | scheduler={scheduler} | "
            f"seed={seed} | lora={lora_name}"
        )
        print(
            f"[DA_SDXL] Final prompt ({len(prompt)} chars): "
            f"{prompt[:200]}{'...' if len(prompt) > 200 else ''}"
        )

        if operation != "generate" and image_1 is None:
            raise ValueError(f"Connect image_1 for operation '{operation}'.")

        if operation in ("resize", "crop_resize"):
            result = comfy.utils.common_upscale(
                image_1.movedim(-1, 1),
                width,
                height,
                "bicubic",
                "center" if operation == "crop_resize" else "disabled",
            ).movedim(1, -1)
            print("[DA_SDXL] === DONE (resize) ===")
            return (result.clamp(0.0, 1.0),)

        model, clip, baked_vae = self._load_checkpoint(ckpt_name)
        vae = self._resolve_vae(baked_vae, vae_name)
        model, clip = self._apply_lora(
            model, clip, lora_name, lora_strength_model, lora_strength_clip
        )

        positive = self._encode_prompt(clip, prompt)
        negative = self._encode_prompt(clip, negative_prompt)

        outpaint_ctx = None
        inpaint_ctx = None

        if operation == "generate":
            latent_dict = self._create_empty_latent(width, height, batch_size=batch_size)
            effective_denoise = 1.0

        elif operation == "img2img":
            base_img = self._prepare_rgb(image_1, width, height)
            samples = vae.encode(base_img)
            if batch_size > 1 and samples.shape[0] == 1:
                samples = samples.repeat(batch_size, 1, 1, 1)
            latent_dict = {"samples": samples}
            effective_denoise = float(denoise)

        elif operation == "inpaint":
            if mask is None:
                raise ValueError("Connect a MASK input when operation is 'inpaint'.")
            if image_1.shape[0] != 1 or batch_size != 1:
                raise ValueError("Inpaint currently supports one image at a time.")

            base_img = self._prepare_rgb(image_1, width, height)
            px_mask = _prepare_mask_2d(mask, height, width, base_img.device)
            soft_mask = _feather_mask_2d(px_mask, radius=feather_radius)

            mask_mean = float(soft_mask.mean().item())
            mask_nonzero = float((soft_mask > 0.5).float().mean().item())
            print(
                f"[DA_SDXL] Inpaint mask coverage: mean={mask_mean * 100:.1f}%, "
                f">0.5={mask_nonzero * 100:.1f}%, shape={tuple(soft_mask.shape)}"
            )
            if mask_mean < 0.001:
                raise ValueError(
                    "Inpaint mask is completely empty (0% white). "
                    "Paint over the area to change in Mask Editor or invert the mask."
                )

            latent_mask = comfy.utils.common_upscale(
                soft_mask.unsqueeze(1),
                width // 8,
                height // 8,
                "bilinear",
                "disabled",
            ).squeeze(1)
            print(
                f"[DA_SDXL] Inpaint latent_mask shape={tuple(latent_mask.shape)}, "
                f"min={float(latent_mask.min()):.3f}, max={float(latent_mask.max()):.3f}"
            )

            latent_dict = {
                "samples": vae.encode(base_img),
                "noise_mask": latent_mask,
            }
            inpaint_ctx = (base_img, soft_mask)
            effective_denoise = float(denoise)

        elif operation == "outpaint":
            if image_1.shape[0] != 1 or batch_size != 1:
                raise ValueError("Outpaint currently supports one image at a time.")

            src = image_1[..., :3]
            src_h, src_w = src.shape[1:3]

            if src_w > width or src_h > height:
                fit_scale = min(width / src_w, height / src_h)
                fit_w = min(width, _snap_to_8(src_w * fit_scale))
                fit_h = min(height, _snap_to_8(src_h * fit_scale))
                src = comfy.utils.common_upscale(
                    src.movedim(-1, 1), fit_w, fit_h, "bicubic", "disabled"
                ).movedim(1, -1)
                src_h, src_w = src.shape[1:3]

            if width == src_w and height == src_h:
                raise ValueError(
                    "Outpaint canvas equals image size. Set scale > 1.0 or larger width/height."
                )

            x = {"left": 0, "right": width - src_w}.get(anchor, (width - src_w) // 2)
            y = {"top": 0, "bottom": height - src_h}.get(anchor, (height - src_h) // 2)

            # Implicit edge-replicate padding so border colors/limbs extend naturally
            pad_left = x
            pad_right = width - src_w - x
            pad_top = y
            pad_bottom = height - src_h - y
            canvas = F.pad(
                src.movedim(-1, 1),
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="replicate",
            ).movedim(1, -1)

            # 1 = outer area to generate, 0 = original image area
            px_mask = torch.ones((1, height, width), device=src.device, dtype=torch.float32)
            px_mask[:, y:y + src_h, x:x + src_w] = 0.0
            soft_mask = _feather_mask_2d(px_mask, radius=feather_radius)

            latent_mask = comfy.utils.common_upscale(
                soft_mask.unsqueeze(1),
                width // 8,
                height // 8,
                "bilinear",
                "disabled",
            ).squeeze(1)
            print(
                f"[DA_SDXL] Outpaint canvas={width}x{height} (replicate pad), "
                f"src={src_w}x{src_h} at ({x},{y}), latent_mask={tuple(latent_mask.shape)}"
            )

            latent_dict = {
                "samples": vae.encode(canvas),
                "noise_mask": latent_mask,
            }
            outpaint_ctx = (src, x, y, src_w, src_h, soft_mask)
            effective_denoise = float(denoise)

        else:
            raise ValueError(f"Unsupported operation: '{operation}'.")

        print(
            f"[DA_SDXL] Sampling... latent shape={tuple(latent_dict['samples'].shape)}, "
            f"has_noise_mask={'noise_mask' in latent_dict}, effective_denoise={effective_denoise}"
        )
        sampled_latent = nodes.common_ksampler(
            model,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent_dict,
            denoise=effective_denoise,
        )[0]

        print("[DA_SDXL] Decoding image...")
        decoded = vae.decode(sampled_latent["samples"]).clamp(0.0, 1.0)

        if outpaint_ctx is not None:
            src, x, y, src_w, src_h, soft_mask = outpaint_ctx
            decoded = decoded.clone()
            keep_mask = (1.0 - soft_mask).unsqueeze(-1).to(decoded.device)
            decoded[:, y:y + src_h, x:x + src_w, :3] = (
                decoded[:, y:y + src_h, x:x + src_w, :3]
                * (1.0 - keep_mask[:, y:y + src_h, x:x + src_w, :])
                + src.to(decoded) * keep_mask[:, y:y + src_h, x:x + src_w, :]
            )
            print("[DA_SDXL] Outpaint blend applied.")
        elif inpaint_ctx is not None:
            base_img, soft_mask = inpaint_ctx
            m = soft_mask.unsqueeze(-1).to(decoded.device)
            decoded = (decoded * m + base_img.to(decoded) * (1.0 - m)).clamp(0.0, 1.0)
            print("[DA_SDXL] Inpaint soft-mask blend applied.")

        print("[DA_SDXL] === DONE ===")
        return (decoded,)