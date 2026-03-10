from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RuntimeDevice:
    torch_device: str
    label: str
    torch_dtype_name: str


def detect_runtime_device() -> RuntimeDevice:
    try:
        import torch
    except ImportError:
        LOGGER.warning("PyTorch is unavailable. Falling back to CPU mode.")
        return RuntimeDevice(torch_device="cpu", label="CPU", torch_dtype_name="float32")

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        return RuntimeDevice(
            torch_device="cuda",
            label=f"GPU (CUDA: {device_name})",
            torch_dtype_name="float16",
        )

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return RuntimeDevice(
            torch_device="mps",
            label="GPU (Apple Metal)",
            torch_dtype_name="float32",
        )

    return RuntimeDevice(torch_device="cpu", label="CPU", torch_dtype_name="float32")


def get_torch_dtype(device: RuntimeDevice) -> Any:
    import torch

    return getattr(torch, device.torch_dtype_name)
