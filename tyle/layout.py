"""Layout descriptors (requirements A2): where every field sits inside a packed tile or panel.

A packed tensor is a sequence of equal-size units (a block, a tile, a panel or a sub-block panel, depending on
the layout). Every value a kernel needs, including scales, offsets, sums and compensation, lives inside its unit,
so a loader never has to write to tensor memory: no fix-up pass, no CPU_REPACK buffer. The packers record this
in three per-tensor keys:

    layout.unit         what one unit is, e.g. "panel"
    layout.unit_bytes   bytes per unit
    layout.fields       ["name:offset:size", ...], byte ranges inside one unit, in order

`check_layout` proves that the fields cover each unit exactly, without gaps or overlaps, and that the payload is
a whole number of units.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .types import Tensor

Field = Tuple[str, int, int]  # (name, offset, size) in bytes inside one unit


def layout_extras(unit: str, fields: Sequence[Tuple[str, int]]) -> Dict[str, object]:
    """Build the layout.* keys from a unit name and an ordered list of (field name, size)."""
    entries, offset = [], 0
    for name, size in fields:
        if size <= 0:
            raise ValueError(f"field {name!r} has size {size}")
        if ":" in name:
            raise ValueError(f"field name {name!r} must not contain ':'")
        entries.append(f"{name}:{offset}:{size}")
        offset += size
    return {"layout.unit": unit, "layout.unit_bytes": offset, "layout.fields": entries}


def layout_fields(t: Tensor) -> List[Field]:
    """Return the (name, offset, size) fields of one unit of `t`."""
    raw = t.extras.get("layout.fields")
    if raw is None:
        raise ValueError(f"tensor {t.name!r} has no layout descriptor (layout.fields)")
    fields = []
    for entry in raw:
        parts = str(entry).split(":")
        if len(parts) != 3:
            raise ValueError(f"tensor {t.name!r} has a malformed layout field {entry!r}")
        name, offset, size = parts[0], int(parts[1]), int(parts[2])
        fields.append((name, offset, size))
    return fields


def check_layout(t: Tensor) -> List[Field]:
    """Check that the fields tile one unit exactly and the payload is a whole number of units.

    Returns the fields. Raises ValueError naming the first problem.
    """
    fields = layout_fields(t)
    unit_bytes = t.extras.get("layout.unit_bytes")
    if not isinstance(unit_bytes, int) or unit_bytes <= 0:
        raise ValueError(f"tensor {t.name!r} has an invalid layout.unit_bytes {unit_bytes!r}")
    cursor = 0
    for name, offset, size in fields:
        if offset != cursor:
            kind = "gap" if offset > cursor else "overlap"
            raise ValueError(f"tensor {t.name!r}: {kind} before field {name!r} at offset {offset} (expected {cursor})")
        if size <= 0:
            raise ValueError(f"tensor {t.name!r}: field {name!r} has size {size}")
        cursor = offset + size
    if cursor != unit_bytes:
        raise ValueError(f"tensor {t.name!r}: fields cover {cursor} bytes, layout.unit_bytes is {unit_bytes}")
    payload = np.asarray(t.data).nbytes if not isinstance(t.data, (bytes, bytearray, memoryview)) else len(t.data)
    if payload % unit_bytes:
        raise ValueError(f"tensor {t.name!r}: payload of {payload} bytes is not a whole number of {unit_bytes}-byte units")
    return fields


def field_view(t: Tensor, name: str) -> np.ndarray:
    """Zero-copy view of one field across all units: uint8 (units, field size)."""
    fields = {n: (o, s) for n, o, s in check_layout(t)}
    if name not in fields:
        raise ValueError(f"tensor {t.name!r} has no layout field {name!r}; fields are {sorted(fields)}")
    offset, size = fields[name]
    unit_bytes = t.extras["layout.unit_bytes"]
    units = np.asarray(t.data).reshape(-1).view(np.uint8).reshape(-1, unit_bytes)
    return units[:, offset : offset + size]
