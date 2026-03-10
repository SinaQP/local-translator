from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RuntimeDevice:
    requested_device: str
    torch_device: str
    ctranslate2_device: str
    label: str
    torch_dtype_name: str


def detect_runtime_device(device_preference: str = "auto") -> RuntimeDevice:
    try:
        import torch
    except ImportError:
        LOGGER.warning("PyTorch is unavailable. Falling back to CPU mode.")
        if device_preference == "cuda":
            raise RuntimeError(
                "APP_DEVICE is set to 'cuda' but PyTorch CUDA support is unavailable."
            )
        return RuntimeDevice(
            requested_device=device_preference,
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        )

    if device_preference == "cpu":
        return RuntimeDevice(
            requested_device=device_preference,
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        )

    if device_preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("APP_DEVICE is set to 'cuda' but CUDA is not available.")
        device_name = torch.cuda.get_device_name(0)
        return RuntimeDevice(
            requested_device=device_preference,
            torch_device="cuda",
            ctranslate2_device="cuda",
            label=f"GPU (CUDA: {device_name})",
            torch_dtype_name="float16",
        )

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        return RuntimeDevice(
            requested_device=device_preference,
            torch_device="cuda",
            ctranslate2_device="cuda",
            label=f"GPU (CUDA: {device_name})",
            torch_dtype_name="float16",
        )

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return RuntimeDevice(
            requested_device=device_preference,
            torch_device="mps",
            ctranslate2_device="cpu",
            label="GPU (Apple Metal)",
            torch_dtype_name="float32",
        )

    return RuntimeDevice(
        requested_device=device_preference,
        torch_device="cpu",
        ctranslate2_device="cpu",
        label="CPU",
        torch_dtype_name="float32",
    )


def get_torch_dtype(device: RuntimeDevice, compute_type: str = "auto") -> Any:
    import torch

    if compute_type == "auto":
        return getattr(torch, device.torch_dtype_name)
    if compute_type == "float16":
        if device.torch_device == "cpu":
            raise ValueError("compute_type=float16 is not supported on the CPU Transformers path.")
        return torch.float16
    if compute_type == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch compute_type '{compute_type}'.")
