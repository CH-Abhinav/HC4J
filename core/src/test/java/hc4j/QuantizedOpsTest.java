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

import hc4j.engine.Engine;
import hc4j.linalg.Linalg;
import hc4j.nn.Nn;
import hc4j.testutil.GpuTestSupport;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

@DisplayName("Block-Quantized Tensor & Q4_0 / Q8_0 / Q4_K / Q6_K GPU Kernels Test")
class QuantizedOpsTest {

    private static short floatToHalf(float fval) {
        int fbits = Float.floatToIntBits(fval);
        int sign = (fbits >>> 16) & 0x8000;
        int val = (fbits & 0x7fffffff) + 0x1000;
        if (val >= 0x47800000) {
            if ((fbits & 0x7fffffff) >= 0x47800000) {
                if (val < 0x7f800000) return (short) (sign | 0x7c00);
                return (short) (sign | 0x7c00 | ((fbits & 0x007fffff) >>> 13));
            }
            return (short) (sign | 0x7bff);
        }
        if (val >= 0x38800000) return (short) (sign | ((val - 0x38000000) >>> 13));
        if (val < 0x33000000) return (short) sign;
        val = (fbits & 0x7fffffff) >>> 23;
        return (short) (sign | ((((fbits & 0x7fffff) | 0x800000) + (0x800000 >>> (val - 102))) >>> (126 - val)));
    }

    private static float halfToFloat(short hbits) {
        int h = hbits & 0xffff;
        int s = (h & 0x8000) << 16;
        int e = (h & 0x7c00) >> 10;
        int m = h & 0x03ff;
        if (e == 0) {
            if (m == 0) return Float.intBitsToFloat(s);
            while ((m & 0x0400) == 0) {
                m <<= 1;
                e--;
            }
            e++;
            m &= ~0x0400;
        } else if (e == 31) {
            return Float.intBitsToFloat(s | 0x7f800000 | (m << 13));
        }
        e = e + (127 - 15);
        m = m << 13;
        return Float.intBitsToFloat(s | (e << 23) | m);
    }

    private static void putLe16(byte[] dst, int off, short v) {
        dst[off] = (byte) (v & 0xFF);
        dst[off + 1] = (byte) ((v >>> 8) & 0xFF);
    }

    private static short getLe16(byte[] src, int off) {
        return (short) ((src[off] & 0xFF) | ((src[off + 1] & 0xFF) << 8));
    }

    private static byte[] quantizeCpu(QuantType qt, float[] src) {
        int bs = qt.blockSize();
        int bb = qt.blockBytes();
        int blocks = src.length / bs;
        byte[] out = new byte[blocks * bb];

        switch (qt) {
            case Q4_0 -> {
                for (int b = 0; b < blocks; b++) {
                    int sOff = b * 32;
                    int oOff = b * 18;
                    float amax = 0f;
                    float maxVal = 0f;
                    for (int i = 0; i < 32; i++) {
                        float v = src[sOff + i];
                        if (Math.abs(v) > amax) {
                            amax = Math.abs(v);
                            maxVal = v;
                        }
                    }
                    short dBits = floatToHalf(maxVal / -8.0f);
                    float d = halfToFloat(dBits);
                    float id = d != 0f ? 1.0f / d : 0f;
                    putLe16(out, oOff, dBits);
                    for (int j = 0; j < 16; j++) {
                        int q0 = Math.max(0, Math.min(15, (int) Math.floor(src[sOff + j] * id + 8.5f)));
                        int q1 = Math.max(0, Math.min(15, (int) Math.floor(src[sOff + j + 16] * id + 8.5f)));
                        out[oOff + 2 + j] = (byte) (q0 | (q1 << 4));
                    }
                }
            }
            case Q8_0 -> {
                for (int b = 0; b < blocks; b++) {
                    int sOff = b * 32;
                    int oOff = b * 34;
                    float amax = 0f;
                    for (int i = 0; i < 32; i++) {
                        amax = Math.max(amax, Math.abs(src[sOff + i]));
                    }
                    short dBits = floatToHalf(amax / 127.0f);
                    float d = halfToFloat(dBits);
                    float id = d != 0f ? 1.0f / d : 0f;
                    putLe16(out, oOff, dBits);
                    for (int j = 0; j < 32; j++) {
                        int q = Math.max(-127, Math.min(127, Math.round(src[sOff + j] * id)));
                        out[oOff + 2 + j] = (byte) q;
                    }
                }
            }
            case Q4_K -> {
                for (int b = 0; b < blocks; b++) {
                    int sOff = b * 256;
                    int oOff = b * 144;
                    float[] subScales = new float[8];
                    float[] subMins = new float[8];
                    float maxScale = 0f;
                    float maxMin = 0f;
                    for (int j = 0; j < 8; j++) {
                        float vmin = 0f;
                        float vmax = src[sOff + j * 32];
                        for (int l = 0; l < 32; l++) {
                            float v = src[sOff + j * 32 + l];
                            if (v < vmin) vmin = v;
                            if (v > vmax) vmax = v;
                        }
                        subScales[j] = Math.max(0f, (vmax - vmin) / 15.0f);
                        subMins[j] = -vmin;
                        maxScale = Math.max(maxScale, subScales[j]);
                        maxMin = Math.max(maxMin, subMins[j]);
                    }
                    short dBits = floatToHalf(maxScale / 63.0f);
                    short dminBits = floatToHalf(maxMin / 63.0f);
                    float d = halfToFloat(dBits);
                    float dmin = halfToFloat(dminBits);
                    putLe16(out, oOff, dBits);
                    putLe16(out, oOff + 2, dminBits);
                    int[] scQ = new int[8];
                    int[] mnQ = new int[8];
                    for (int j = 0; j < 8; j++) {
                        scQ[j] = d > 0f ? Math.max(0, Math.min(63, Math.round(subScales[j] / d))) : 0;
                        mnQ[j] = dmin > 0f ? Math.max(0, Math.min(63, Math.round(subMins[j] / dmin))) : 0;
                    }
                    for (int j = 0; j < 4; j++) {
                        out[oOff + 4 + j] = (byte) (scQ[j] | ((scQ[j + 4] >>> 4) << 6));
                        out[oOff + 8 + j] = (byte) (mnQ[j] | ((mnQ[j + 4] >>> 4) << 6));
                        out[oOff + 12 + j] = (byte) ((scQ[j + 4] & 0xF) | ((mnQ[j + 4] & 0xF) << 4));
                    }
                    for (int c = 0; c < 4; c++) {
                        float effD0 = d * scQ[2 * c];
                        float effM0 = dmin * mnQ[2 * c];
                        float effD1 = d * scQ[2 * c + 1];
                        float effM1 = dmin * mnQ[2 * c + 1];
                        float inv0 = effD0 > 0f ? 1.0f / effD0 : 0f;
                        float inv1 = effD1 > 0f ? 1.0f / effD1 : 0f;
                        for (int l = 0; l < 32; l++) {
                            int q0 = Math.max(0, Math.min(15, Math.round((src[sOff + c * 64 + l] + effM0) * inv0)));
                            int q1 = Math.max(0, Math.min(15, Math.round((src[sOff + c * 64 + 32 + l] + effM1) * inv1)));
                            out[oOff + 16 + c * 32 + l] = (byte) (q0 | (q1 << 4));
                        }
                    }
                }
            }
            case Q6_K -> {
                for (int b = 0; b < blocks; b++) {
                    int sOff = b * 256;
                    int oOff = b * 210;
                    float[] sbScales = new float[16];
                    float maxSb = 0f;
                    for (int sb = 0; sb < 16; sb++) {
                        float amax = 0f;
                        float smax = 0f;
                        for (int j = 0; j < 16; j++) {
                            float v = src[sOff + sb * 16 + j];
                            if (Math.abs(v) > amax) {
                                amax = Math.abs(v);
                                smax = v;
                            }
                        }
                        sbScales[sb] = smax / -32.0f;
                        maxSb = Math.max(maxSb, Math.abs(sbScales[sb]));
                    }
                    short dBits = floatToHalf(maxSb / 127.0f);
                    float d = halfToFloat(dBits);
                    putLe16(out, oOff + 208, dBits);
                    int[] qu6 = new int[256];
                    for (int sb = 0; sb < 16; sb++) {
                        int sc = d != 0f ? Math.max(-127, Math.min(127, Math.round(sbScales[sb] / d))) : 0;
                        out[oOff + 192 + sb] = (byte) sc;
                        float eff = d * sc;
                        float inv = eff != 0f ? 1.0f / eff : 0f;
                        for (int j = 0; j < 16; j++) {
                            int q = Math.max(-32, Math.min(31, Math.round(src[sOff + sb * 16 + j] * inv)));
                            qu6[sb * 16 + j] = q + 32;
                        }
                    }
                    for (int half = 0; half < 2; half++) {
                        int n = half * 128;
                        int qlOff = oOff + half * 64;
                        int qhOff = oOff + 128 + half * 32;
                        for (int l = 0; l < 32; l++) {
                            int q1 = qu6[n + l];
                            int q2 = qu6[n + l + 32];
                            int q3 = qu6[n + l + 64];
                            int q4 = qu6[n + l + 96];
                            out[qlOff + l] = (byte) ((q1 & 0xF) | ((q3 & 0xF) << 4));
                            out[qlOff + l + 32] = (byte) ((q2 & 0xF) | ((q4 & 0xF) << 4));
                            out[qhOff + l] = (byte) (((q1 >>> 4) & 3)
                                    | (((q2 >>> 4) & 3) << 2)
                                    | (((q3 >>> 4) & 3) << 4)
                                    | (((q4 >>> 4) & 3) << 6));
                        }
                    }
                }
            }
        }
        return out;
    }

    private static float[] dequantizeCpu(QuantType qt, byte[] bytes, int numElems) {
        float[] out = new float[numElems];
        int bs = qt.blockSize();
        int bb = qt.blockBytes();
        int blocks = numElems / bs;

        switch (qt) {
            case Q4_0 -> {
                for (int b = 0; b < blocks; b++) {
                    int off = b * 18;
                    float d = halfToFloat(getLe16(bytes, off));
                    for (int j = 0; j < 16; j++) {
                        int u = bytes[off + 2 + j] & 0xFF;
                        out[b * 32 + j] = ((u & 0xF) - 8) * d;
                        out[b * 32 + j + 16] = ((u >>> 4) - 8) * d;
                    }
                }
            }
            case Q8_0 -> {
                for (int b = 0; b < blocks; b++) {
                    int off = b * 34;
                    float d = halfToFloat(getLe16(bytes, off));
                    for (int j = 0; j < 32; j++) {
                        out[b * 32 + j] = bytes[off + 2 + j] * d;
                    }
                }
            }
            case Q4_K -> {
                for (int b = 0; b < blocks; b++) {
                    int off = b * 144;
                    float d = halfToFloat(getLe16(bytes, off));
                    float dmin = halfToFloat(getLe16(bytes, off + 2));
                    for (int c = 0; c < 4; c++) {
                        int j0 = 2 * c;
                        int j1 = 2 * c + 1;
                        int sc0 = j0 < 4
                                ? (bytes[off + 4 + j0] & 63)
                                : ((bytes[off + 8 + j0] & 0xF) | (((bytes[off + j0] & 0xFF) >>> 6) << 4));
                        int mn0 = j0 < 4
                                ? (bytes[off + 8 + j0] & 63)
                                : (((bytes[off + 8 + j0] & 0xFF) >>> 4) | (((bytes[off + 4 + j0] & 0xFF) >>> 6) << 4));
                        int sc1 = j1 < 4
                                ? (bytes[off + 4 + j1] & 63)
                                : ((bytes[off + 8 + j1] & 0xF) | (((bytes[off + j1] & 0xFF) >>> 6) << 4));
                        int mn1 = j1 < 4
                                ? (bytes[off + 8 + j1] & 63)
                                : (((bytes[off + 8 + j1] & 0xFF) >>> 4) | (((bytes[off + 4 + j1] & 0xFF) >>> 6) << 4));
                        for (int l = 0; l < 32; l++) {
                            int u = bytes[off + 16 + c * 32 + l] & 0xFF;
                            out[b * 256 + c * 64 + l] = d * sc0 * (u & 0xF) - dmin * mn0;
                            out[b * 256 + c * 64 + 32 + l] = d * sc1 * (u >>> 4) - dmin * mn1;
                        }
                    }
                }
            }
            case Q6_K -> {
                for (int b = 0; b < blocks; b++) {
                    int off = b * 210;
                    float d = halfToFloat(getLe16(bytes, off + 208));
                    for (int half = 0; half < 2; half++) {
                        int n = b * 256 + half * 128;
                        int qlOff = off + half * 64;
                        int qhOff = off + 128 + half * 32;
                        int scOff = off + 192 + half * 8;
                        for (int l = 0; l < 32; l++) {
                            int is = l / 16;
                            int qlLo = bytes[qlOff + l] & 0xFF;
                            int qlHi = bytes[qlOff + l + 32] & 0xFF;
                            int qh = bytes[qhOff + l] & 0xFF;
                            int q1 = ((qlLo & 0xF) | ((qh & 3) << 4)) - 32;
                            int q2 = ((qlHi & 0xF) | (((qh >>> 2) & 3) << 4)) - 32;
                            int q3 = ((qlLo >>> 4) | (((qh >>> 4) & 3) << 4)) - 32;
                            int q4 = ((qlHi >>> 4) | (((qh >>> 6) & 3) << 4)) - 32;
                            out[n + l] = d * bytes[scOff + is] * q1;
                            out[n + l + 32] = d * bytes[scOff + is + 2] * q2;
                            out[n + l + 64] = d * bytes[scOff + is + 4] * q3;
                            out[n + l + 96] = d * bytes[scOff + is + 6] * q4;
                        }
                    }
                }
            }
        }
        return out;
    }

    @Test
    @DisplayName("QuantType metadata and QuantizedTensor lifecycle / UAF guards")
    void testQuantTypeAndLifecycle() {
        assertEquals(0, QuantType.Q4_0.code());
        assertEquals(1, QuantType.Q8_0.code());
        assertEquals(2, QuantType.Q4_K.code());
        assertEquals(3, QuantType.Q6_K.code());
        assertEquals(QuantType.Q6_K, QuantType.fromCode(3));
        assertThrows(IllegalArgumentException.class, () -> QuantType.fromCode(99));
        assertThrows(IllegalArgumentException.class, () -> QuantType.Q4_K.byteSizeForElements(128));

        GpuTestSupport.assumeGpuAvailable();
        try (Tensor warmup = Tensor.fromArray(new float[] {1f, 2f, 3f, 4f}, 4)) {
            assertNotNull(warmup);
        }
        var beforeStats = Engine.memoryStats();
        long beforeBytes = beforeStats.vramUsed();
        long beforeTensors = beforeStats.tensorsDevice();

        float[] raw = new float[256];
        for (int i = 0; i < raw.length; i++) raw[i] = (i - 128) * 0.05f;
        byte[] qBytes = quantizeCpu(QuantType.Q4_K, raw);

        QuantizedTensor qt = QuantizedTensor.fromBytes(qBytes, QuantType.Q4_K, 1, 256);
        assertFalse(qt.isClosed());
        assertArrayEquals(new int[] {1, 256}, qt.getShape());
        assertEquals(256, qt.getSize());
        assertEquals(144, qt.getByteSize());
        assertEquals(QuantType.Q4_K, qt.getQuantType());
        assertNotNull(qt.getResidency());

        qt.close();
        qt.close(); // idempotent double close
        assertTrue(qt.isClosed());
        assertThrows(IllegalStateException.class, qt::ensureOpen);
        assertThrows(IllegalStateException.class, qt::dequantize);

        // fromSegment test
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(ValueLayout.JAVA_BYTE, qBytes.length);
            MemorySegment.copy(qBytes, 0, seg, ValueLayout.JAVA_BYTE, 0, qBytes.length);
            try (QuantizedTensor qtSeg = QuantizedTensor.fromSegment(seg, QuantType.Q4_K, 1, 256);
                 Tensor deq = qtSeg.dequantize()) {
                assertArrayEquals(new int[] {1, 256}, deq.getShape());
            }
        }

        var afterStats = Engine.memoryStats();
        assertEquals(beforeTensors, afterStats.tensorsDevice(), "QuantizedTensor must not leak live device tensors");
        assertEquals(beforeBytes, afterStats.vramUsed(), "QuantizedTensor must not leak VRAM after close");
    }

    @Test
    @DisplayName("All 4 quant formats: GPU dequantize, Decode GEMV, Prefill GEMM, 3-D batched & Embedding")
    void testAllFourQuantFormatsGpuParity() {
        GpuTestSupport.assumeGpuAvailable();
        try (Tensor warmup = Tensor.fromArray(new float[] {1f, 2f, 3f, 4f}, 4)) {
            assertNotNull(warmup);
        }
        var beforeStats = Engine.memoryStats();
        long beforeBytes = beforeStats.vramUsed();
        long beforeTensors = beforeStats.tensorsDevice();

        for (QuantType qt : QuantType.values()) {
            int nRows = 35;
            int kCols = 256;
            float[] bSrc = new float[nRows * kCols];
            for (int i = 0; i < bSrc.length; i++) {
                bSrc[i] = (float) Math.sin(i * 0.13) * 1.4f;
            }
            byte[] bBytes = quantizeCpu(qt, bSrc);
            float[] bRef = dequantizeCpu(qt, bBytes, nRows * kCols);

            // Decode M=1 [1, K] and 3-D Batched [2, 3, K]
            float[] aDec = new float[kCols];
            for (int i = 0; i < kCols; i++) aDec[i] = (float) Math.cos(i * 0.07) * 0.8f;

            float[] aBatch = new float[6 * kCols];
            for (int i = 0; i < aBatch.length; i++) aBatch[i] = ((i % 37) - 18) * 0.04f;

            // Embedding table [8, 256]
            int vocab = 8;
            float[] embSrc = new float[vocab * kCols];
            for (int i = 0; i < embSrc.length; i++) embSrc[i] = (float) Math.sin(i * 0.05) * 1.1f;
            byte[] embBytes = quantizeCpu(qt, embSrc);
            float[] embRef = dequantizeCpu(qt, embBytes, vocab * kCols);

            try (QuantizedTensor bQuant = QuantizedTensor.fromBytes(bBytes, qt, nRows, kCols);
                 Tensor bDeq = bQuant.dequantize();
                 Tensor aDecT = Tensor.fromArray(aDec, 1, kCols);
                 Tensor outDec = Linalg.matmulQuantized(aDecT, bQuant);
                 Tensor aBatchT = Tensor.fromArray(aBatch, 2, 3, kCols);
                 Tensor outBatch = Linalg.matmulQuantized(aBatchT, bQuant);
                 QuantizedTensor embTable = QuantizedTensor.fromBytes(embBytes, qt, vocab, kCols);
                 Tensor tokIds = Tensor.fromArray(new int[] {0, 5, -1, 8}, 2, 2);
                 Tensor outEmb = Nn.embeddingQuantized(embTable, tokIds)) {

                float[] gotDeq = bDeq.toFloatArray();
                for (int i = 0; i < bRef.length; i++) {
                    assertEquals(bRef[i], gotDeq[i], 1e-5f, qt + " dequant mismatch at " + i);
                }

                float[] gotDec = outDec.toFloatArray();
                assertArrayEquals(new int[] {1, nRows}, outDec.getShape());
                for (int r = 0; r < nRows; r++) {
                    double ref = 0.0;
                    for (int k = 0; k < kCols; k++) ref += (double) aDec[k] * bRef[r * kCols + k];
                    assertEquals(ref, gotDec[r], 1e-3, qt + " decode GEMV mismatch at " + r);
                }

                float[] gotBatch = outBatch.toFloatArray();
                assertArrayEquals(new int[] {2, 3, nRows}, outBatch.getShape());
                for (int m = 0; m < 6; m++) {
                    for (int r = 0; r < nRows; r++) {
                        double ref = 0.0;
                        for (int k = 0; k < kCols; k++) ref += (double) aBatch[m * kCols + k] * bRef[r * kCols + k];
                        assertEquals(ref, gotBatch[m * nRows + r], 1e-3, qt + " 3-D GEMM mismatch");
                    }
                }

                float[] gotEmb = outEmb.toFloatArray();
                assertArrayEquals(new int[] {2, 2, kCols}, outEmb.getShape());
                int[] toks = {0, 5, -1, 8};
                for (int ti = 0; ti < toks.length; ti++) {
                    int tok = toks[ti];
                    for (int c = 0; c < kCols; c++) {
                        float val = gotEmb[ti * kCols + c];
                        if (tok < 0 || tok >= vocab) {
                            assertTrue(Float.isNaN(val), qt + " OOB embedding must be NaN");
                        } else {
                            assertEquals(embRef[tok * kCols + c], val, 1e-5f, qt + " embedding mismatch");
                        }
                    }
                }
            }
        }

        var afterStats = Engine.memoryStats();
        assertEquals(beforeTensors, afterStats.tensorsDevice(), "No live device tensor leak after quantized ops");
        assertEquals(beforeBytes, afterStats.vramUsed(), "No VRAM leak after all quantized ops");
    }
}
