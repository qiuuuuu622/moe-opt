"""JIT compilation helper for the Hopper SM90a W4A16 Single-Kernel MegaMoE C++ extension."""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import torch

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SOURCES = (
    _CSRC_DIR / "monomoe_binding.cu",
    _CSRC_DIR / "src" / "tma_desc.cu",
)
_HEADERS = (
    _CSRC_DIR / "src" / "align.cuh",
    _CSRC_DIR / "src" / "config.h",
    _CSRC_DIR / "src" / "megamoe_kernel.cuh",
    _CSRC_DIR / "src" / "pipeline.cuh",
    _CSRC_DIR / "src" / "ptx_utils.h",
    _CSRC_DIR / "src" / "schedule.cuh",
    _CSRC_DIR / "src" / "tma_desc.h",
    _CSRC_DIR / "src" / "workspace.h",
)

_MODULE_LOCK = threading.Lock()
_CACHED_MODULE: Any = None


def _source_fingerprint() -> str:
    h = hashlib.sha256()
    for path in (*_SOURCES, *_HEADERS):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _check_nvcc_available() -> bool:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file():
        return True
    return shutil.which("nvcc") is not None


def has_monomoe(device: int | torch.device | None = None) -> bool:
    """Return True if the current environment can compile and run W4A16 MegaMoE (SM90a)."""
    if not torch.cuda.is_available():
        return False
    dev = torch.cuda.current_device() if device is None else device
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) != (9, 0):
        return False
    if _CACHED_MODULE is not None:
        return True
    return _check_nvcc_available()


def get_monomoe_module(verbose: bool = False) -> Any:
    """JIT-compile (if needed) and return the W4A16 MegaMoE PyTorch C++ extension."""
    global _CACHED_MODULE
    if _CACHED_MODULE is not None:
        return _CACHED_MODULE

    with _MODULE_LOCK:
        if _CACHED_MODULE is not None:
            return _CACHED_MODULE

        if not torch.cuda.is_available():
            raise RuntimeError("monomoe_backend requires a Hopper SM90a CUDA GPU")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) != (9, 0):
            raise RuntimeError(
                f"monomoe_backend requires Hopper SM90a (compute capability 9.0), "
                f"got sm_{major}{minor}"
            )

        from torch.utils.cpp_extension import load

        tag = _source_fingerprint()
        ext_name = f"moe_opt_monomoe_w4a16_{tag}"
        build_root = Path(
            os.environ.get(
                "MOE_OPT_BUILD_DIR",
                Path.home() / ".cache" / "moe_opt" / "monomoe_w4a16",
            )
        )
        build_dir = build_root / tag
        build_dir.mkdir(parents=True, exist_ok=True)

        extra_cuda_cflags = [
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            f"-I{_CSRC_DIR}",
            f"-I{_CSRC_DIR / 'src'}",
        ]
        extra_cflags = [
            "-O3",
            "-std=c++17",
            f"-I{_CSRC_DIR}",
            f"-I{_CSRC_DIR / 'src'}",
        ]
        extra_ldflags = ["-lcuda"]

        _CACHED_MODULE = load(
            name=ext_name,
            sources=[str(p) for p in _SOURCES],
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(build_dir),
            verbose=verbose or os.environ.get("MOE_OPT_JIT_VERBOSE", "0") == "1",
        )
        return _CACHED_MODULE
