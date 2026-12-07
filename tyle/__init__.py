"""TYLE: Tiled Inference Layout Encoding. CPU-native single-file model format."""

from . import constants
from .amx import (
    amx_q8_0_view, amx_quants, amx_view, make_amx_q8_0_tensor, make_amx_tensor, pack_amx, pack_amx_q8_0,
    quantize_q8_0,
)
from .arm import make_q4_0_interleaved_tensor, pack_q4_0_interleaved, q4_0_interleaved_view, q4_0_tile_bytes
from .kleidiai import (
    KLEIDIAI_VERSION, kleidiai_packed_size, kleidiai_recipe, kleidiai_sme2_packed_size, make_q4_0_kleidiai_sme2_tensor,
    make_q4_0_kleidiai_tensor, pack_q4_0_kleidiai, pack_q4_0_kleidiai_sme2, q4_0_kleidiai_sme2_view,
    q4_0_kleidiai_view, sme2_nr,
)
from .kleidiai_q8 import (
    dequantize_q6_K, make_q6_K_kleidiai_tensor, make_q8_0_kleidiai_tensor, pack_q6_K_kleidiai, pack_q8_0_kleidiai,
    pack_qsi8cx, q6_K_kleidiai_view, q8_0_kleidiai_view, q8_packed_size, q8_recipe, requantize_q6_K_per_channel,
    requantize_q8_0_per_channel,
)
from .kleidiai_q4k import make_q4_K_kleidiai_tensor, pack_q4_K_kleidiai, q4_K_kleidiai_view, q4_K_packed_size
from .layout import check_layout, field_view, layout_fields
from .prefetch import Prefetcher, evict_page_cache, exec_order_steps, resident_fraction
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
    "kleidiai_sme2_packed_size", "make_q4_0_kleidiai_sme2_tensor", "pack_q4_0_kleidiai_sme2",
    "q4_0_kleidiai_sme2_view", "sme2_nr",
    "make_q8_0_kleidiai_tensor", "pack_q8_0_kleidiai", "pack_qsi8cx", "q8_0_kleidiai_view", "q8_packed_size",
    "q8_recipe", "requantize_q8_0_per_channel",
    "make_q4_K_kleidiai_tensor", "pack_q4_K_kleidiai", "q4_K_kleidiai_view", "q4_K_packed_size",
    "dequantize_q6_K", "make_q6_K_kleidiai_tensor", "pack_q6_K_kleidiai", "q6_K_kleidiai_view",
    "requantize_q6_K_per_channel",
    "check_layout", "field_view", "layout_fields",
    "Prefetcher", "evict_page_cache", "exec_order_steps", "resident_fraction",
    "LutParams", "lut_params", "lut_view", "make_lut_tensors", "pack_lut_weights",
    "constants", "load", "write", "TyleFormatError",
    "NumaShard", "ScheduleEntry", "Tensor", "TyleFile", "Typed",
]
