"""TYLE: Tiled Inference Layout Encoding. CPU-native single-file model format."""

from . import constants
from .amx import (
    amx_q8_0_view, amx_quants, amx_view, make_amx_q8_0_tensor, make_amx_tensor, pack_amx, pack_amx_q8_0,
    quantize_q8_0,
)
from .arm import make_q4_0_interleaved_tensor, pack_q4_0_interleaved, q4_0_interleaved_view, q4_0_tile_bytes
from .kleidiai import (
    KLEIDIAI_VERSION, kleidiai_packed_size, kleidiai_recipe, make_q4_0_kleidiai_tensor, pack_q4_0_kleidiai,
    q4_0_kleidiai_view,
)
from .lut import LutParams, lut_params, lut_view, make_lut_tensors, pack_lut_weights
from .reader import TyleFormatError, load
from .types import NumaShard, ScheduleEntry, Tensor, TyleFile, Typed
from .writer import write

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "amx_q8_0_view", "make_amx_q8_0_tensor", "pack_amx_q8_0", "quantize_q8_0",
    "amx_quants", "amx_view", "make_amx_tensor", "pack_amx",
    "make_q4_0_interleaved_tensor", "pack_q4_0_interleaved", "q4_0_interleaved_view", "q4_0_tile_bytes",
    "KLEIDIAI_VERSION", "kleidiai_packed_size", "kleidiai_recipe", "make_q4_0_kleidiai_tensor",
    "pack_q4_0_kleidiai", "q4_0_kleidiai_view",
    "LutParams", "lut_params", "lut_view", "make_lut_tensors", "pack_lut_weights",
    "constants", "load", "write", "TyleFormatError",
    "NumaShard", "ScheduleEntry", "Tensor", "TyleFile", "Typed",
]
