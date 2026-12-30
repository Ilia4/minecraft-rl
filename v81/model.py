"""V8.1 model: the architecture is intentionally unchanged from V8.

Re-exported from ``v8.model`` so weight compatibility is guaranteed by
construction (same classes, same ``transfer()`` loader for V7.3/V8 weights).
"""
from v8.model import ParkourNetV8, transfer  # noqa: F401

__all__ = ["ParkourNetV8", "transfer"]