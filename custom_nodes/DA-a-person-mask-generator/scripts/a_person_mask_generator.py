from functools import reduce
import cv2
import gradio as gr
import os
from PIL import Image
import numpy as np
import mediapipe as mp
import urllib.request

import modules.scripts as scripts
from modules.paths_internal import models_path
from modules.ui_components import FormRow, FormGroup

BaseOptions = mp.tasks.BaseOptions
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MASK_OPTION_0_BACKGROUND = 'background'
MASK_OPTION_1_HAIR = 'hair'
MASK_OPTION_2_BODY = 'body (skin)'
MASK_OPTION_3_FACE = 'face (skin)'
MASK_OPTION_4_CLOTHES = 'clothes'

TARGET_MAP = {
    MASK_OPTION_0_BACKGROUND: 0,
    MASK_OPTION_1_HAIR: 1,
    MASK_OPTION_2_BODY: 2,
    MASK_OPTION_3_FACE: 3,
    MASK_OPTION_4_CLOTHES: 4,
}

title = "A Person Mask Generator"


class Script(scripts.Script):

    def __init__(self):
        super().__init__()
        self.img2img = None
        self._segmenter = None
        self._model_path = None
        self.current_mask = None

    def title(self):
        return title

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def _get_segmenter(self) -> ImageSegmenter:
        """Cache and retrieve the segmenter instance to avoid re-init latency."""
        model_folder_name = 'mediapipe'
        model_file_name = 'selfie_multiclass_256x256.tflite'
        model_folder_path = os.path.join(models_path, model_folder_name) if not models_path.endswith(model_folder_name) else models_path
        os.makedirs(model_folder_path, exist_ok=True)

        model_path = os.path.join(model_folder_path, model_file_name)
        if not os.path.exists(model_path):
            model_url = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite'
            print("Downloading 'selfie_multiclass_256x256.tflite' model...")
            urllib.request.urlretrieve(model_url, model_path)

        if self._segmenter is None or self._model_path != model_path:
            self._model_path = model_path
            options = ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.IMAGE,
                output_category_mask=True
            )
            self._segmenter = ImageSegmenter.create_from_options(options)

        return self._segmenter

    def get_mediapipe_image(self, image: Image.Image) -> mp.Image:
        numpy_image = np.asarray(image)

        # Gradio/PIL delivers RGB or RGBA; do not run BGR2RGB
        if numpy_image.ndim == 2:
            numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_GRAY2RGB)
            image_format = mp.ImageFormat.SRGB
        elif numpy_image.shape[-1] == 4:
            image_format = mp.ImageFormat.SRGBA
        else:
            image_format = mp.ImageFormat.SRGB

        return mp.Image(image_format=image_format, data=np.ascontiguousarray(numpy_image))

    def generate_mask(self, image: Image.Image, mask_targets: list[str], mask_dilation: int) -> Image.Image:
        if image is None or not mask_targets:
            return None

        segmenter = self._get_segmenter()
        media_pipe_image = self.get_mediapipe_image(image=image)
        segmented_masks = segmenter.segment(media_pipe_image)

        target_indices = [TARGET_MAP[t] for t in mask_targets if t in TARGET_MAP]
        if not target_indices:
            return None

        masks = [segmented_masks.confidence_masks[idx].numpy_view() for idx in target_indices]

        # Stack into single binary mask (thresholded at 0.25 confidence)
        binary_masks = [m > 0.25 for m in masks]
        merged_mask = reduce(np.logical_or, binary_masks).astype(np.uint8) * 255

        # Handle dilation / erosion safely
        k_size = abs(mask_dilation) * 2 + 1
        if mask_dilation != 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            if mask_dilation > 0:
                merged_mask = cv2.dilate(merged_mask, kernel)
            else:
                merged_mask = cv2.erode(merged_mask, kernel)

        return Image.fromarray(merged_mask, mode="L")

    def ui(self, is_img2img):
        if not is_img2img:
            return ()

        with gr.Accordion(title, open=False, elem_id="a_person_mask_generator_accordion"):
            with gr.Row():
                with gr.Column():
                    enabled = gr.Checkbox(
                        label="Enable",
                        value=False,
                        elem_id="a_person_mask_generator_enable_checkbox"
                    )

                    mask_targets = gr.Dropdown(
                        label="Mask Targets",
                        multiselect=True,
                        choices=list(TARGET_MAP.keys()),
                        value=[MASK_OPTION_3_FACE],
                        elem_id="a_person_mask_generator_mask_dropdown",
                        interactive=True,
                    )

                    gr.HTML("<div style='margin: 8px 0px !important;'></div>")
                    preview_button = gr.Button(value="Preview Mask", elem_id="person_mask_generator_preview_button")

                    inpaint_dilation = gr.Slider(
                        label='Mask dilation / erosion, pixels',
                        minimum=-64,
                        maximum=64,
                        step=1,
                        value=0,
                        elem_id="a_person_mask_generator_inpaint_dilation"
                    )

                    with FormRow():
                        output_mask = gr.Checkbox(
                            label="Output mask to gallery",
                            value=False,
                            elem_id="a_person_mask_generator_output_mask"
                        )
                        output_clipped = gr.Checkbox(
                            label="Output clipped image (cutout)",
                            value=False,
                            elem_id="a_person_mask_generator_output_clipped"
                        )

                    override_inpaint_enabled = gr.Checkbox(
                        label="Override mask settings",
                        value=False,
                        elem_id="a_person_mask_generator_override_checkbox"
                    )

                    with FormGroup(elem_id="a_person_mask_generator_inpaint_controls", visible=False) as inpaint_controls:
                        with FormRow():
                            mask_blur = gr.Slider(label='Mask blur', minimum=0, maximum=64, step=1, value=4)
                        with FormRow():
                            inpainting_mask_invert = gr.Radio(label='Mask mode', choices=['Inpaint masked', 'Inpaint not masked'], value='Inpaint masked', type="index")
                        with FormRow():
                            inpainting_fill = gr.Radio(label='Masked content', choices=['fill', 'original', 'latent noise', 'latent nothing'], value='original', type="index")
                        with FormRow():
                            inpaint_full_res = gr.Radio(label="Inpaint area", choices=["Whole picture", "Only masked"], type="index", value="Whole picture")
                        with FormRow():
                            inpaint_full_res_padding = gr.Slider(label='Only masked padding, pixels', minimum=0, maximum=256, step=4, value=32)

                with gr.Column():
                    preview_mask_image = gr.Image(
                        value=None,
                        label="Mask Preview",
                        show_label=True,
                        interactive=False,
                        height=256,
                        width=256,
                        elem_id="a_person_mask_generator_preview_mask_image"
                    )

            def update_preview_image(targets: list[str], dilation: float):
                if self.img2img is None:
                    return gr.update()
                try:
                    mask = self.generate_mask(image=self.img2img, mask_targets=targets, mask_dilation=int(dilation))
                    return gr.update(value=mask)
                except Exception as e:
                    print(f"[PersonMaskGenerator] Preview error: {e}")
                    return gr.update()

            for component in [mask_targets, enabled, preview_button]:
                event = component.click if isinstance(component, gr.Button) else component.change
                event(
                    fn=update_preview_image,
                    inputs=[mask_targets, inpaint_dilation],
                    outputs=preview_mask_image
                )

            inpaint_dilation.release(
                fn=update_preview_image,
                inputs=[mask_targets, inpaint_dilation],
                outputs=preview_mask_image
            )

            override_inpaint_enabled.change(
                fn=lambda show: gr.update(visible=show),
                inputs=[override_inpaint_enabled],
                outputs=inpaint_controls
            )

        return [
            enabled,
            mask_targets,
            override_inpaint_enabled,
            mask_blur,
            inpainting_mask_invert,
            inpainting_fill,
            inpaint_full_res,
            inpaint_full_res_padding,
            inpaint_dilation,
            output_mask,
            output_clipped,
        ]

    def after_component(self, component, **kwargs):
        def update_image(image):
            self.img2img = image

        elem_ids = ["img2img_image", "img2img_sketch", "inpaint_sketch", "img_inpaint_base"]
        if getattr(component, "elem_id", None) in elem_ids:
            component.change(fn=update_image, inputs=[component])
        return component

    def before_process(
        self,
        p,
        enabled: bool = False,
        mask_targets: list[str] = None,
        override_inpaint_enabled: bool = False,
        mask_blur: int = 0,
        inpainting_mask_invert: int = 0,
        inpainting_fill: int = 0,
        inpaint_full_res: int = 0,
        inpaint_full_res_padding: int = 0,
        inpaint_dilation: int = 0,
        output_mask: bool = False,
        output_clipped: bool = False,
    ):
        self.current_mask = None
        if not enabled or not p.init_images or not mask_targets:
            return

        mask = self.generate_mask(
            image=p.init_images[0],
            mask_targets=mask_targets,
            mask_dilation=inpaint_dilation
        )
        if mask is not None:
            p.image_mask = mask
            self.current_mask = mask

        if override_inpaint_enabled:
            p.mask_blur = mask_blur
            p.inpainting_mask_invert = inpainting_mask_invert
            p.inpainting_fill = inpainting_fill
            p.inpaint_full_res = bool(inpaint_full_res)
            p.inpaint_full_res_padding = inpaint_full_res_padding

    def postprocess(
        self,
        p,
        processed,
        enabled: bool = False,
        mask_targets: list[str] = None,
        override_inpaint_enabled: bool = False,
        mask_blur: int = 0,
        inpainting_mask_invert: int = 0,
        inpainting_fill: int = 0,
        inpaint_full_res: int = 0,
        inpaint_full_res_padding: int = 0,
        inpaint_dilation: int = 0,
        output_mask: bool = False,
        output_clipped: bool = False,
    ):
        if not enabled or getattr(self, "current_mask", None) is None:
            return

        mask = self.current_mask

        if output_mask:
            processed.images.append(mask.convert("RGB"))

        if output_clipped and p.init_images:
            init_img = p.init_images[0].convert("RGBA")
            if mask.size != init_img.size:
                mask = mask.resize(init_img.size, Image.Resampling.LANCZOS)

            clipped_img = init_img.copy()
            clipped_img.putalpha(mask)
            processed.images.append(clipped_img)