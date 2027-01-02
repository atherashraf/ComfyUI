import json
import os

import torch
import torch.nn.functional as F

import folder_paths
import comfy.sd
import comfy.utils
import comfy.samplers
import comfy.model_management

import nodes
import node_helpers

from .da_align_utils import align_image2_to_image1, harmonize_color_to_target


# ---------------------------------------------------------------------------
# presets.json loader (with automatic hot-reload on file edit)
# ---------------------------------------------------------------------------
_PRESETS_PATH = os.path.join(os.path.dirname(__file__), "presets.json")
_PRESETS_CACHE = {"mtime": 0.0, "data": {}}


def _load_presets() -> dict:
    """Load presets.json from the root folder, auto-reloading when modified."""
    if not os.path.exists(_PRESETS_PATH):
        print(f"[DA_FLUX2] Warning: presets.json not found at {_PRESETS_PATH}")
        return {}

    try:
        mtime = os.path.getmtime(_PRESETS_PATH)
        if mtime != _PRESETS_CACHE["mtime"]:
            with open(_PRESETS_PATH, "r", encoding="utf-8") as f:
                _PRESETS_CACHE["data"] = json.load(f)
            _PRESETS_CACHE["mtime"] = mtime
    except Exception as exc:
        print(f"[DA_FLUX2] Error reading presets.json: {exc}")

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


def _model_choices(preferred, *folders):
    choices = _safe_filename_list(*folders)
    if preferred in choices:
        choices.remove(preferred)
        choices.insert(0, preferred)
    return (choices, {"default": choices[0]})


def _lora_choices():
    """Collect LoRA filenames with 'none' as the default first option."""
    filenames = set()
    try:
        filenames.update(folder_paths.get_filename_list("loras"))
    except KeyError:
        pass
    choices = ["none"] + sorted(filenames)
    return (choices, {"default": "none"})


def _resolve_model_path(filename: str, *folder_types: str) -> str:
    """Resolve a model filename from registered model folders."""
    if not filename or filename == "none":
        raise ValueError("No valid model selected.")

    for folder_type in folder_types:
        try:
            path = folder_paths.get_full_path(folder_type, filename)
            if path:
                return path
        except KeyError:
            continue

    raise FileNotFoundError(f"Model '{filename}' not found in {folder_types}.")


def _get_registered_node(node_name: str):
    """Instantiate an existing ComfyUI node."""
    node_class = nodes.NODE_CLASS_MAPPINGS.get(node_name)
    if node_class is None:
        raise RuntimeError(
            f"Required ComfyUI node '{node_name}' is not registered. "
            "Install or update ComfyUI-GGUF and restart ComfyUI."
        )
    return node_class()


def _snap_to_16(value: float, min_val: int = 16, max_val: int = 8192) -> int:
    """Snap a pixel dimension to the nearest multiple of 16 within bounds."""
    snapped = int(round(value / 16.0) * 16)
    return max(min_val, min(max_val, snapped))


def _prepare_mask_2d(mask: torch.Tensor, target_h: int, target_w: int, device) -> torch.Tensor:
    """Normalize a ComfyUI MASK tensor to shape [1, H, W] on target device."""
    print(
        f"[DA_FLUX2] Raw mask shape={tuple(mask.shape)}, dtype={mask.dtype}, "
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
        print(f"[DA_FLUX2] Resizing mask from {m.shape[2]}x{m.shape[1]} -> {target_w}x{target_h}")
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
class Flux2AllInOneNode:

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "aligned_image_2")

    FUNCTION = "generate"
    CATEGORY = "DA_FLUX2"

    DESCRIPTION = (
        "DA_FLUX2 text-to-image, image editing, face/hair/makeup reference swapping, "
        "inpainting, outpainting, skin retouching, styles, style modes, camera angles, "
        "subject rotation, hair styles, hair color, skin tone, piercings, clothes, "
        "clothes top/bottom, shoes & footwear, aurora, backgrounds, lighting, poses, "
        "and body shape (via presets.json)."
    )

    def __init__(self):
        self._model = None
        self._clip = None
        self._vae = None

        self._model_key = None
        self._clip_key = None
        self._vae_key = None

        # LoRA cache
        self._lora_key = None
        self._lora_model = None
        self._lora_clip = None

    @classmethod
    def INPUT_TYPES(cls):
        img2_roles = _get_preset_keys("image_2_roles", ["general_reference"])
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
                # --- Core Models ---
                "unet_name": _model_choices(
                    "flux-2-klein-4b-fp8.safetensors",
                    "diffusion_models",
                    "unet",
                    "unet_gguf",
                ),

                "weight_dtype": (
                    ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
                    {"default": "default"},
                ),

                "clip_name": _model_choices(
                    "qwen3-4b-abl-q4_0.gguf",
                    "text_encoders",
                    "clip",
                    "clip_gguf",
                ),

                "vae_name": _model_choices("flux2-vae.safetensors", "vae"),

                # --- LoRA ---
                "lora_name": _lora_choices(),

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
                    ["text2img", "generate_edit", "swap", "outpaint", "inpaint", "resize", "crop_resize"],
                    {"default": "generate_edit"},
                ),

                "image_2_role": (
                    img2_roles,
                    {"default": img2_roles[0]},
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
                    ["scaled", "auto", "fixed"],
                    {"default": "scaled"},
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
                        "min": 16,
                        "max": 8192,
                        "step": 16,
                    },
                ),

                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": 8192,
                        "step": 16,
                    },
                ),

                "anchor": (
                    ["center", "left", "right", "top", "bottom"],
                    {"default": "center"},
                ),

                "steps": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                    },
                ),

                "guidance": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 20.0,
                        "step": 0.1,
                    },
                ),

                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 20.0,
                        "step": 0.1,
                    },
                ),

                "sampler_name": (
                    comfy.samplers.KSampler.SAMPLERS,
                    {"default": "euler"},
                ),

                "scheduler": (
                    comfy.samplers.KSampler.SCHEDULERS,
                    {"default": "simple"},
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
                "image_2": ("IMAGE",),
                "mask": ("MASK",),

                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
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
        """Resolve target width and height from image_1, scale, or explicit width/height."""
        has_img1 = image_1 is not None
        if has_img1 and image_1.ndim != 4:
            raise ValueError("Expected image_1 format: [B, H, W, C].")

        img1_h = image_1.shape[1] if has_img1 else None
        img1_w = image_1.shape[2] if has_img1 else None

        if size_mode == "fixed":
            return _snap_to_16(width), _snap_to_16(height)

        if not has_img1:
            raise ValueError(f"Connect image_1 when size_mode is '{size_mode}'.")

        if size_mode == "auto":
            return _snap_to_16(img1_w), _snap_to_16(img1_h)

        if size_mode == "scaled":
            return (
                _snap_to_16(img1_w * float(scale)),
                _snap_to_16(img1_h * float(scale)),
            )

        raise ValueError(f"Unsupported size_mode: '{size_mode}'.")

    def _load_unet(self, unet_name: str, weight_dtype: str):
        """Load and cache the DA_FLUX2 diffusion model."""
        if unet_name == "none":
            raise ValueError("Select a valid diffusion model.")

        is_gguf = unet_name.lower().endswith(".gguf")
        model_key = (unet_name, "gguf" if is_gguf else weight_dtype)

        if self._model is not None and self._model_key == model_key:
            return self._model

        self._model = None
        self._model_key = None
        self._lora_key = None
        self._lora_model = None
        self._lora_clip = None

        print(f"[DA_FLUX2] Loading diffusion model: {unet_name}")

        if is_gguf:
            loader = _get_registered_node("UnetLoaderGGUF")
            model = loader.load_unet(unet_name)[0]
        else:
            model = nodes.UNETLoader().load_unet(unet_name, weight_dtype)[0]

        if model is None:
            raise RuntimeError(f"Failed to load diffusion model: {unet_name}")

        self._model = model
        self._model_key = model_key
        return model

    def _load_clip(self, clip_name: str):
        """Load and cache the DA_FLUX2 text encoder."""
        if clip_name == "none":
            raise ValueError("Select a valid text encoder.")

        if self._clip is not None and self._clip_key == clip_name:
            return self._clip

        self._clip = None
        self._clip_key = None
        self._lora_key = None
        self._lora_model = None
        self._lora_clip = None

        print(f"[DA_FLUX2] Loading text encoder: {clip_name}")

        if clip_name.lower().endswith(".gguf"):
            loader = _get_registered_node("CLIPLoaderGGUF")
            clip = loader.load_clip(clip_name, "flux2")[0]
        else:
            clip_path = _resolve_model_path(clip_name, "text_encoders", "clip")
            clip_type = getattr(comfy.sd.CLIPType, "FLUX2", None)
            if clip_type is None:
                raise RuntimeError(
                    "This ComfyUI version does not support DA_FLUX2. Please update ComfyUI."
                )
            clip = comfy.sd.load_clip(
                ckpt_paths=[clip_path],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=clip_type,
            )

        if clip is None:
            raise RuntimeError(f"Failed to load text encoder: {clip_name}")

        self._clip = clip
        self._clip_key = clip_name
        return clip

    def _load_vae(self, vae_name: str):
        """Load and cache the DA_FLUX2 VAE."""
        if vae_name == "none":
            raise ValueError("Select a valid VAE.")

        if self._vae is not None and self._vae_key == vae_name:
            return self._vae

        self._vae = None
        self._vae_key = None

        print(f"[DA_FLUX2] Loading VAE: {vae_name}")
        vae = nodes.VAELoader().load_vae(vae_name)[0]

        if vae is None:
            raise RuntimeError(f"Failed to load VAE: {vae_name}")

        self._vae = vae
        self._vae_key = vae_name
        return vae

    def _apply_lora(self, model, clip, lora_name: str, strength_model: float, strength_clip: float):
        """Optionally apply and cache a LoRA on the model and clip."""
        if not lora_name or lora_name == "none" or (strength_model == 0.0 and strength_clip == 0.0):
            return model, clip

        lora_key = (
            self._model_key,
            self._clip_key,
            lora_name,
            float(strength_model),
            float(strength_clip),
        )
        if self._lora_key == lora_key and self._lora_model is not None and self._lora_clip is not None:
            return self._lora_model, self._lora_clip

        print(
            f"[DA_FLUX2] Loading LoRA: {lora_name} "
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
    def _build_conditioning(clip, text: str, guidance: float | None = None):
        """Create ComfyUI-compatible text conditioning."""
        tokens = clip.tokenize(text or "")
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        if guidance is not None:
            conditioning = node_helpers.conditioning_set_values(
                conditioning,
                {"guidance": float(guidance)},
            )

        return conditioning

    @staticmethod
    def _prepare_reference_image(image):
        """Prepare an RGB reference image for VAE encoding."""
        if image is None:
            return None

        if image.ndim != 4:
            raise ValueError("Expected image format: [B, H, W, C].")

        if image.shape[-1] < 3:
            raise ValueError("Reference image must have RGB channels.")

        image = image[:, :, :, :3]
        height = image.shape[1]
        width = image.shape[2]

        new_height = max(16, (height // 16) * 16)
        new_width = max(16, (width // 16) * 16)

        if new_height != height or new_width != width:
            image = comfy.utils.common_upscale(
                image.movedim(-1, 1),
                new_width,
                new_height,
                "bilinear",
                "center",
            ).movedim(1, -1)

        return image

    def _encode_references(self, vae, image_1=None, image_2=None):
        """Encode each reference image exactly once."""
        reference_latents = []

        for index, image in enumerate((image_1, image_2), start=1):
            if image is None:
                continue

            print(f"[DA_FLUX2] Encoding reference image {index} (shape={tuple(image.shape)})")
            image = self._prepare_reference_image(image)
            latent = vae.encode(image)
            reference_latents.append(latent)

        return reference_latents

    @staticmethod
    def _apply_reference_latents(conditioning, reference_latents):
        """Attach reference latents to conditioning."""
        if not reference_latents:
            return conditioning

        return node_helpers.conditioning_set_values(
            conditioning,
            {"reference_latents": reference_latents},
            append=True,
        )

    @staticmethod
    def _create_empty_latent(width: int, height: int, batch_size: int = 1):
        """Create an empty DA_FLUX2 latent tensor."""
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError("Width and height must be divisible by 16.")

        latent = torch.zeros(
            (batch_size, 128, height // 16, width // 16),
            device=comfy.model_management.intermediate_device(),
        )
        return {"samples": latent}

    @torch.inference_mode()
    def generate(
        self,
        unet_name,
        weight_dtype,
        clip_name,
        vae_name,
        lora_name,
        lora_strength_model,
        lora_strength_clip,
        operation,
        image_2_role,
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
        steps,
        guidance,
        cfg,
        sampler_name,
        scheduler,
        seed,
        batch_size=1,
        image_1=None,
        image_2=None,
        mask=None,
        negative_prompt="",
    ):
        if operation == "text2img":
            width, height = _snap_to_16(width), _snap_to_16(height)
        else:
            width, height = self._resolve_dimensions(
                size_mode=size_mode,
                width=width,
                height=height,
                scale=scale,
                image_1=image_1,
            )

        # Compose prompt prefixes from presets.json
        prefixes = []
        if operation != "text2img" and image_2 is not None and image_2_role != "general_reference":
            role_prefix = _get_preset_text("image_2_roles", image_2_role)
            if role_prefix:
                prefixes.append(role_prefix.strip())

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
            f"[DA_FLUX2] === START === {width}x{height} "
            f"(op={operation}, mode={size_mode}, scale={scale}, "
            f"img1={'yes' if image_1 is not None else 'no'}, "
            f"img2={'yes' if image_2 is not None else 'no'}, "
            f"mask={'yes' if mask is not None else 'no'})"
        )
        print(
            f"[DA_FLUX2] Presets: img2_role={image_2_role}, retouch={retouch_preset}, "
            f"style={style_preset}, style_mode={style_mode}, cam={camera_angle}, "
            f"rot={subject_rotation}, hair={hair_style}, hair_color={hair_color}, "
            f"skin_tone={skin_tone}, piercing={body_piercing}, clothes={clothes_preset}, "
            f"top={clothes_top}, bottom={clothes_bottom}, shoes={shoes_and_footwear}, "
            f"aurora={aurora_preset}, background={background_preset}, "
            f"lighting={lighting_preset}, pose={pose_and_interaction_presets}, "
            f"body_shape={body_shape}, makeup={makup_presets}"
        )
        print(
            f"[DA_FLUX2] Params: steps={steps} | guidance={guidance} | cfg={cfg} | "
            f"sampler={sampler_name} | scheduler={scheduler} | seed={seed} | lora={lora_name}"
        )

        if operation not in ("generate_edit", "text2img") and image_1 is None:
            raise ValueError(f"Connect image_1 for operation '{operation}'.")

        if operation in ("resize", "crop_resize"):
            result = comfy.utils.common_upscale(
                image_1.movedim(-1, 1),
                width,
                height,
                "bicubic",
                "center" if operation == "crop_resize" else "disabled",
            ).movedim(1, -1).clamp(0, 1)
            print("[DA_FLUX2] === DONE (resize) ===")
            return (result, result)

        # Default fallback for aligned_image_2 output when image_2 is absent
        aligned_image_2_out = None

        # Align & harmonize image_2 (size, face, eyes, and color tone) to image_1
        if operation != "text2img" and image_1 is not None and image_2 is not None:
            image_2, align_method = align_image2_to_image1(
                image_1=image_1,
                image_2=image_2,
                target_w=width,
                target_h=height,
            )
            tgt_for_color = comfy.utils.common_upscale(
                image_1[..., :3].movedim(-1, 1), width, height, "bicubic", "center"
            ).movedim(1, -1)
            image_2 = harmonize_color_to_target(image_2, tgt_for_color, strength=0.7)
            aligned_image_2_out = image_2
            print(f"[DA_FLUX2] Aligned & harmonized image_2 -> image_1 via method='{align_method}'")

        outpaint_ctx = None
        inpaint_ctx = None

        if operation == "outpaint":
            if image_1.shape[0] != 1 or batch_size != 1:
                raise ValueError("Outpaint currently supports one image at a time.")
            if width % 16 or height % 16:
                raise ValueError("Outpaint dimensions must be divisible by 16.")

            src = image_1[..., :3]
            src_h, src_w = src.shape[1:3]

            if src_w > width or src_h > height:
                fit_scale = min(width / src_w, height / src_h)
                fit_w = min(width, max(16, (int(src_w * fit_scale) // 16) * 16))
                fit_h = min(height, max(16, (int(src_h * fit_scale) // 16) * 16))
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

            # 1 = outer zoom-out area to generate, 0 = original subject area
            px_mask = torch.ones((1, height, width), device=src.device, dtype=torch.float32)
            px_mask[:, y:y + src_h, x:x + src_w] = 0.0
            soft_mask = _feather_mask_2d(px_mask, radius=12)

            latent_mask = comfy.utils.common_upscale(
                soft_mask.unsqueeze(1),
                width // 16,
                height // 16,
                "bilinear",
                "disabled",
            ).squeeze(1)

            print(
                f"[DA_FLUX2] Outpaint canvas={width}x{height} (replicate pad), "
                f"src={src_w}x{src_h} at ({x},{y}), latent_mask={tuple(latent_mask.shape)}"
            )

            outpaint_ctx = (src, x, y, src_w, src_h, soft_mask)
            zoom_prefix = (
                "Zoom out and pull back the camera to seamlessly extend the scene "
                "beyond the borders, continuing the subject, body, and surroundings naturally."
            )
            if zoom_prefix.lower() not in prompt.lower():
                prompt = f"{zoom_prefix} {prompt}".strip()

        elif operation == "swap":
            if image_1 is None or image_2 is None:
                raise ValueError("Connect both image_1 (target) and image_2 (source reference) for 'swap'.")
            if image_2_role == "general_reference":
                swap_prefix = (
                    "Seamlessly swap the specified element from image 2 onto image 1 "
                    "while strictly preserving image 1's pose, framing, lighting, and background."
                )
                if swap_prefix.lower() not in prompt.lower():
                    prompt = f"{swap_prefix} {prompt}".strip()

            if mask is not None:
                if image_1.shape[0] != 1 or batch_size != 1:
                    raise ValueError("Masked swap currently supports one image at a time.")

                base_img = self._prepare_reference_image(image_1)
                if base_img.shape[1] != height or base_img.shape[2] != width:
                    base_img = comfy.utils.common_upscale(
                        base_img.movedim(-1, 1), width, height, "bicubic", "disabled"
                    ).movedim(1, -1)

                px_mask = _prepare_mask_2d(mask, height, width, base_img.device)
                soft_mask = _feather_mask_2d(px_mask, radius=8)
                if float(soft_mask.mean().item()) < 0.001:
                    raise ValueError("Swap mask is completely empty. Paint over the area to swap.")

                latent_mask = comfy.utils.common_upscale(
                    soft_mask.unsqueeze(1),
                    width // 16,
                    height // 16,
                    "bilinear",
                    "disabled",
                ).squeeze(1)

                inpaint_ctx = (base_img, soft_mask)

        elif operation == "inpaint":
            if mask is None:
                raise ValueError("Connect a MASK input when operation is 'inpaint'.")
            if image_1.shape[0] != 1 or batch_size != 1:
                raise ValueError("Inpaint currently supports one image at a time.")

            base_img = self._prepare_reference_image(image_1)
            if base_img.shape[1] != height or base_img.shape[2] != width:
                print(f"[DA_FLUX2] Resizing inpaint base_img from {base_img.shape[2]}x{base_img.shape[1]} -> {width}x{height}")
                base_img = comfy.utils.common_upscale(
                    base_img.movedim(-1, 1), width, height, "bicubic", "disabled"
                ).movedim(1, -1)

            px_mask = _prepare_mask_2d(mask, height, width, base_img.device)
            soft_mask = _feather_mask_2d(px_mask, radius=8)

            mask_mean = float(soft_mask.mean().item())
            mask_nonzero = float((soft_mask > 0.5).float().mean().item())
            print(
                f"[DA_FLUX2] Inpaint mask coverage: mean={mask_mean * 100:.1f}%, "
                f">0.5={mask_nonzero * 100:.1f}%, shape={tuple(soft_mask.shape)}"
            )
            if mask_mean < 0.001:
                raise ValueError(
                    "Inpaint mask is completely empty (0% white). "
                    "Paint over the area to change in Mask Editor or invert the mask."
                )

            latent_mask = comfy.utils.common_upscale(
                soft_mask.unsqueeze(1),
                width // 16,
                height // 16,
                "bilinear",
                "disabled",
            ).squeeze(1)
            print(
                f"[DA_FLUX2] Inpaint latent_mask shape={tuple(latent_mask.shape)}, "
                f"min={float(latent_mask.min()):.3f}, max={float(latent_mask.max()):.3f}"
            )

            inpaint_ctx = (base_img, soft_mask)

        print(f"[DA_FLUX2] Final prompt ({len(prompt)} chars): {prompt[:200]}{'...' if len(prompt) > 200 else ''}")

        model = self._load_unet(unet_name, weight_dtype)
        clip = self._load_clip(clip_name)
        vae = self._load_vae(vae_name)

        model, clip = self._apply_lora(
            model,
            clip,
            lora_name,
            lora_strength_model,
            lora_strength_clip,
        )

        positive = self._build_conditioning(clip, prompt, guidance=guidance)

        if cfg > 1.0:
            negative = self._build_conditioning(clip, negative_prompt, guidance=guidance)
        else:
            negative = nodes.ConditioningZeroOut().zero_out(positive)[0]

        if operation == "text2img":
            print("[DA_FLUX2] text2img mode: ignoring image_1/image_2 reference_latents")
            reference_latents = []
        elif inpaint_ctx is not None:
            print("[DA_FLUX2] Inpaint/Masked-swap mode: skipping image_1 reference_latents (using image_2 only if provided)")
            reference_latents = self._encode_references(vae, image_1=None, image_2=image_2)
        else:
            reference_latents = self._encode_references(vae, image_1=image_1, image_2=image_2)

        print(f"[DA_FLUX2] Reference latents count: {len(reference_latents)}")
        positive = self._apply_reference_latents(positive, reference_latents)
        negative = self._apply_reference_latents(negative, reference_latents)

        if outpaint_ctx is not None:
            latent_dict = {
                "samples": vae.encode(canvas),
                "noise_mask": latent_mask,
            }
        elif inpaint_ctx is not None:
            latent_dict = {
                "samples": vae.encode(base_img),
                "noise_mask": latent_mask,
            }
        else:
            latent_dict = self._create_empty_latent(
                width=width,
                height=height,
                batch_size=batch_size,
            )

        print(
            f"[DA_FLUX2] Sampling... latent shape={tuple(latent_dict['samples'].shape)}, "
            f"has_noise_mask={'noise_mask' in latent_dict}"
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
            denoise=1.0,
        )[0]

        print("[DA_FLUX2] Decoding image...")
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
            print("[DA_FLUX2] Outpaint blend applied.")
        elif inpaint_ctx is not None:
            base_img, soft_mask = inpaint_ctx
            m = soft_mask.unsqueeze(-1).to(decoded.device)
            decoded = (decoded * m + base_img.to(decoded) * (1.0 - m)).clamp(0.0, 1.0)
            print("[DA_FLUX2] Inpaint/Swap soft-mask blend applied.")

        if aligned_image_2_out is None:
            aligned_image_2_out = torch.zeros_like(decoded)

        print("[DA_FLUX2] === DONE ===")
        return (decoded, aligned_image_2_out)