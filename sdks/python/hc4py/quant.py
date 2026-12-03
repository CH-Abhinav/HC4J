# Copyright 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
# SPDX-License-Identifier: Apache-2.0

"""Block-quantized GPU tensor types (Q4_0, Q8_0, Q4_K, Q6_K) and dequantization."""

from __future__ import annotations

import ctypes
import math
from enum import Enum
from typing import Any, Sequence

from ._ffi import Hc4xError, InvalidParamError, OutOfMemoryError, check_status, get_library
from .dtype import DType
from .engine import ensure_initialized
from .tensor import Tensor, _VramHandle


class QuantType(Enum):
    """GGML block-quantization formats matching ``hc4x.h`` ``HC4X_QUANT_*`` codes."""

    Q4_0 = 0
    Q8_0 = 1
    Q4_K = 2
    Q6_K = 3

    @property
    def block_size(self) -> int:
        return 32 if self in (QuantType.Q4_0, QuantType.Q8_0) else 256

    @property
    def block_bytes(self) -> int:
        return {
            QuantType.Q4_0: 18,
            QuantType.Q8_0: 34,
            QuantType.Q4_K: 144,
            QuantType.Q6_K: 210,
        }[self]

    def byte_size_for_elements(self, num_elements: int) -> int:
        bs = self.block_size
        if num_elements <= 0 or num_elements % bs != 0:
            raise InvalidParamError(
                f"{self.name} requires positive element count divisible by {bs}, got {num_elements}"
            )
        return (num_elements // bs) * self.block_bytes


def _validate_quant_shape(qtype: QuantType, shape: Sequence[int]) -> tuple[tuple[int, ...], int, int]:
    norm_shape = tuple(int(d) for d in shape)
    if not norm_shape or any(d <= 0 for d in norm_shape):
        raise InvalidParamError(f"QuantizedTensor shape must be non-empty with positive dims, got {norm_shape}")
    if norm_shape[-1] % qtype.block_size != 0:
        raise InvalidParamError(
            f"Innermost dimension ({norm_shape[-1]}) must be divisible by {qtype.name} block_size ({qtype.block_size})"
        )
    numel = math.prod(norm_shape)
    byte_size = qtype.byte_size_for_elements(numel)
    return norm_shape, numel, byte_size


class QuantizedTensor:
    """Ref-counted GPU-resident block-quantized tensor (Q4_0, Q8_0, Q4_K, Q6_K)."""

    def __init__(
        self,
        handle: _VramHandle,
        qtype: QuantType,
        shape: tuple[int, ...],
        numel: int,
        byte_size: int,
    ) -> None:
        self._handle = handle
        self._quant_type = qtype
        self._shape = shape
        self._size = numel
        self._byte_size = byte_size
        self._closed = False

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        qtype: QuantType,
        shape: Sequence[int],
    ) -> QuantizedTensor:
        """Uploads raw GGML quantized block bytes into GPU memory."""
        if not isinstance(qtype, QuantType):
            raise InvalidParamError(f"Expected QuantType, got {type(qtype).__name__}")
        norm_shape, numel, expected_bytes = _validate_quant_shape(qtype, shape)
        view = memoryview(data).cast("B")
        if view.nbytes != expected_bytes:
            raise InvalidParamError(
                f"Quantized byte length mismatch: expected {expected_bytes} bytes for {norm_shape} ({qtype.name}), got {view.nbytes}"
            )

        ensure_initialized()
        lib = get_library()
        vram_id = lib.hc4j_gpu_alloc_bytes(expected_bytes, 0)
        if vram_id == 0:
            raise OutOfMemoryError(f"Failed to allocate {expected_bytes} bytes for QuantizedTensor")
        try:
            buf = (ctypes.c_ubyte * expected_bytes).from_buffer_copy(view)
            status = lib.hc4j_gpu_write_bytes(vram_id, ctypes.cast(buf, ctypes.c_void_p), expected_bytes)
            check_status(status, "QuantizedTensor.from_bytes", lib)
        except Exception:
            lib.hc4j_gpu_free(vram_id)
            raise
        return cls(_VramHandle(vram_id, lib), qtype, norm_shape, numel, expected_bytes)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return self._size

    @property
    def quant_type(self) -> QuantType:
        return self._quant_type

    @property
    def byte_size(self) -> int:
        return self._byte_size

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def vram_id(self) -> int:
        self.ensure_open()
        return self._handle.vram_id

    @property
    def residency(self) -> int:
        self.ensure_open()
        lib = get_library()
        return check_status(lib.hc4j_mem_residency(self._handle.vram_id), "QuantizedTensor.residency", lib)

    def ensure_open(self) -> None:
        if self._closed or self._handle.vram_id == 0:
            raise Hc4xError("QuantizedTensor has already been closed")

    def dequantize(self) -> Tensor:
        """Dequantizes all quantized blocks on the GPU into an ``f32`` :class:`Tensor`."""
        self.ensure_open()
        out = Tensor.empty(self._shape, dtype=DType.f32)
        try:
            lib = get_library()
            status = lib.dispatch_dequantize_f32(
                self._handle.vram_id, out.vram_id, self._size, self._quant_type.value
            )
            check_status(status, "dispatch_dequantize_f32", lib)
            return out
        except Exception:
            out.close()
            raise

    def close(self) -> None:
        """Releases this handle's reference to the underlying GPU allocation idempotently."""
        if not self._closed:
            self._closed = True
            self._handle.release()

    def __enter__(self) -> QuantizedTensor:
        self.ensure_open()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"QuantizedTensor(quant_type={self._quant_type.name}, "
            f"shape={self._shape}, byte_size={self._byte_size})"
        )
