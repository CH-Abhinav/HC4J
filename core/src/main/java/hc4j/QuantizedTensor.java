/*
 * Copyright © 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package hc4j;

import hc4j.engine.Residency;
import hc4j.internal.ffi.NativeBindings;
import hc4j.internal.ffi.NativeCleaner;
import hc4j.internal.ffi.NativeEngine;
import hc4j.internal.ffi.QuantizedTensorAccess;
import hc4j.internal.ffi.TensorAccess;
import hc4j.internal.ffi.VramHandle;
import hc4j.internal.layout.ValidUtil;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Cleaner;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * A VRAM-resident block-quantized tensor ({@link QuantType#Q4_0}, {@link QuantType#Q8_0},
 * {@link QuantType#Q4_K}, or {@link QuantType#Q6_K}) backed by reference-counted native storage.
 */
public final class QuantizedTensor implements AutoCloseable {

    static {
        QuantizedTensorAccess.setInstance(new QuantizedTensorAccess() {
            @Override
            public long getVramId(QuantizedTensor t) {
                return t.handle.vramId();
            }

            @Override
            public int[] getShapeUnsafe(QuantizedTensor t) {
                return t.shape;
            }

            @Override
            public void ensureOpen(QuantizedTensor t) {
                t.ensureOpen();
            }
        });
    }

    private static final class ReleaseAction implements Runnable {
        private final VramHandle handle;
        private final AtomicBoolean closed;

        ReleaseAction(VramHandle handle, AtomicBoolean closed) {
            this.handle = handle;
            this.closed = closed;
        }

        @Override
        public void run() {
            if (closed.compareAndSet(false, true) && handle != null) {
                handle.release();
            }
        }
    }

    private final QuantType quantType;
    private final int[] shape;
    private final long size;
    private final long byteSize;
    private final VramHandle handle;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final Cleaner.Cleanable cleanable;

    private QuantizedTensor(QuantType quantType, int[] shape, long size, long byteSize, VramHandle handle) {
        this.quantType = quantType;
        this.shape = Arrays.copyOf(shape, shape.length);
        this.size = size;
        this.byteSize = byteSize;
        this.handle = handle;
        this.cleanable = NativeCleaner.register(this, new ReleaseAction(handle, this.closed));
    }

    private static long validateShapeAndBytes(QuantType quantType, int[] shape, long providedBytes) {
        Objects.requireNonNull(quantType, "quantType");
        ValidUtil.requireValidShape(shape);
        int lastDim = shape[shape.length - 1];
        if (lastDim % quantType.blockSize() != 0) {
            throw new IllegalArgumentException(
                    "Innermost dimension (" + lastDim + ") must be divisible by "
                            + quantType.name() + " blockSize (" + quantType.blockSize() + ")");
        }
        long totalElements = 1L;
        for (int d : shape) {
            totalElements = Math.multiplyExact(totalElements, (long) d);
        }
        long expectedBytes = quantType.byteSizeForElements(totalElements);
        if (providedBytes != expectedBytes) {
            throw new IllegalArgumentException(
                    "Quantized byte size mismatch: expected " + expectedBytes + " bytes for shape "
                            + Arrays.toString(shape) + " (" + quantType + "), got " + providedBytes);
        }
        return totalElements;
    }

    /**
     * Uploads raw GGML block-quantized bytes into GPU memory.
     *
     * @param bytes raw quantized byte payload matching {@code shape} and {@code quantType}
     * @param quantType quantization block format
     * @param shape logical row-major dimensions (innermost dimension divisible by {@link QuantType#blockSize()})
     * @return newly allocated {@link QuantizedTensor}
     */
    public static QuantizedTensor fromBytes(byte[] bytes, QuantType quantType, int... shape) {
        Objects.requireNonNull(bytes, "bytes");
        long totalElements = validateShapeAndBytes(quantType, shape, bytes.length);
        long expectedBytes = bytes.length;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(ValueLayout.JAVA_BYTE, expectedBytes);
            MemorySegment.copy(bytes, 0, seg, ValueLayout.JAVA_BYTE, 0, bytes.length);
            long vramId = NativeEngine.allocVramBytes(expectedBytes, false);
            try {
                NativeEngine.writeVramBytesSegment(vramId, seg, expectedBytes);
            } catch (RuntimeException | Error e) {
                try {
                    NativeEngine.freeVram(vramId);
                } catch (Throwable ignored) {
                }
                throw e;
            }
            return new QuantizedTensor(quantType, shape, totalElements, expectedBytes, new VramHandle(vramId));
        }
    }

    /**
     * Uploads raw GGML block-quantized bytes from a Panama {@link MemorySegment} into GPU memory.
     *
     * @param segment off-heap or heap memory segment containing the quantized payload
     * @param quantType quantization block format
     * @param shape logical row-major dimensions (innermost dimension divisible by {@link QuantType#blockSize()})
     * @return newly allocated {@link QuantizedTensor}
     */
    public static QuantizedTensor fromSegment(MemorySegment segment, QuantType quantType, int... shape) {
        Objects.requireNonNull(segment, "segment");
        long segBytes = segment.byteSize();
        long totalElements = validateShapeAndBytes(quantType, shape, segBytes);
        long vramId = NativeEngine.allocVramBytes(segBytes, false);
        try {
            NativeEngine.writeVramBytesSegment(vramId, segment, segBytes);
        } catch (RuntimeException | Error e) {
            try {
                NativeEngine.freeVram(vramId);
            } catch (Throwable ignored) {
            }
            throw e;
        }
        return new QuantizedTensor(quantType, shape, totalElements, segBytes, new VramHandle(vramId));
    }

    /**
     * Dequantizes all quantized blocks on the GPU into a new {@link DType#f32} {@link Tensor}.
     *
     * @return dequantized {@code f32} tensor with identical shape
     */
    public Tensor dequantize() {
        ensureOpen();
        TensorAccess access = TensorAccess.getInstance();
        Tensor out = Tensor.empty(DType.f32, shape);
        try {
            int status = NativeBindings.dispatchDequantizeF32(
                    handle.vramId(), access.getVramId(out), size, quantType.code());
            NativeEngine.checkStatus(status, "QuantizedTensor.dequantize");
            return out;
        } catch (RuntimeException | Error e) {
            out.close();
            throw e;
        } catch (Throwable t) {
            out.close();
            throw new RuntimeException("HC4J GPU Error: dequantize failed", t);
        }
    }

    /**
     * Returns a defensive copy of the logical tensor shape.
     *
     * @return shape array
     */
    public int[] getShape() {
        return shape.clone();
    }

    /**
     * Returns the total number of logical scalar elements.
     *
     * @return element count
     */
    public long getSize() {
        return size;
    }

    /**
     * Returns the number of logical dimensions (rank).
     *
     * @return tensor rank
     */
    public int dim() {
        return shape.length;
    }

    /**
     * Returns the quantization block format.
     *
     * @return {@link QuantType}
     */
    public QuantType getQuantType() {
        return quantType;
    }

    /**
     * Returns the raw encoded quantized byte length.
     *
     * @return quantized payload size in bytes
     */
    public long getByteSize() {
        return byteSize;
    }

    /**
     * Returns the current tiered memory residency of the underlying VRAM allocation.
     *
     * @return residency tier
     */
    public Residency getResidency() {
        ensureOpen();
        return NativeEngine.residency(handle.vramId());
    }

    /**
     * Returns {@code true} if this tensor has been closed.
     *
     * @return {@code true} when closed
     */
    public boolean isClosed() {
        return closed.get();
    }

    /**
     * Ensures this quantized tensor is still open.
     *
     * @throws IllegalStateException if already closed
     */
    public void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("QuantizedTensor has already been closed");
        }
    }

    /**
     * Releases this quantized tensor reference and frees native VRAM when unreferenced.
     */
    @Override
    public void close() {
        cleanable.clean();
    }

    @Override
    public String toString() {
        return "QuantizedTensor(vramId=" + handle.vramId()
                + ", quantType=" + quantType
                + ", shape=" + Arrays.toString(shape)
                + ", byteSize=" + byteSize + ")";
    }
}
