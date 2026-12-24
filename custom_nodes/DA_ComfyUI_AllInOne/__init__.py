from .da_flux2_all_in_one import Flux2AllInOneNode
from .da_sdxl_all_in_one import SDXLAllInOneNode
NODE_CLASS_MAPPINGS = {
    "DAFlux2AllInOneNode": Flux2AllInOneNode,
    "DASDXLAllInOneNode": SDXLAllInOneNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
     "DAFlux2AllInOneNode": "FLUX.2 All-In-One with model clip and vae selection",
     "DASDXLAllInOneNode": "SDXL All-In-One with model clip and vae selection",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]




WEB_DIRECTORY = "./web"
