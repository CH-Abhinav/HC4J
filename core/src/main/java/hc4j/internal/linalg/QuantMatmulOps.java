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

package hc4j.internal.linalg;

import hc4j.DType;
import hc4j.QuantizedTensor;
import hc4j.Tensor;
import hc4j.internal.ffi.NativeBindings;
import hc4j.internal.ffi.NativeEngine;
import hc4j.internal.ffi.QuantizedTensorAccess;
import hc4j.internal.ffi.TensorAccess;
import hc4j.internal.layout.ValidUtil;
import java.util.Arrays;
import java.util.Objects;

/**
 * Dispatcher for fused quantized matrix multiplication {@code A[M, K] @ dequant(B_quant[N, K])^T}
 * supporting {@code Q4_0}, {@code Q8_0}, {@code Q4_K}, and {@code Q6_K}.
 */
public final class QuantMatmulOps {

    private QuantMatmulOps() {
        throw new AssertionError("No instances of QuantMatmulOps");
    }

    /**
     * Computes the output shape for {@code a @ bTransposed^T}.
     *
     * @param a left {@code f32} activation tensor ({@code [K]} or {@code [..., M, K]})
     * @param bTransposed 2-D quantized weight matrix {@code [N, K]}
     * @return expected output shape
     */
    public static int[] quantizedOutputShape(Tensor a, QuantizedTensor bTransposed) {
        TensorAccess tAccess = TensorAccess.getInstance();
        QuantizedTensorAccess qAccess = QuantizedTensorAccess.getInstance();
        tAccess.ensureOpen(a);
        qAccess.ensureOpen(bTransposed);
        int[] sa = tAccess.getShapeUnsafe(a);
        int[] sb = qAccess.getShapeUnsafe(bTransposed);
        if (sb.length != 2) {
            throw new IllegalArgumentException(
                    "matmulQuantized requires a 2-D quantized right operand [N, K], got " + Arrays.toString(sb));
        }
        int n = sb[0];
        int k = sb[1];
        if (sa.length == 1) {
            if (sa[0] != k) {
                throw new IllegalArgumentException("Inner dimension mismatch: " + sa[0] + " vs " + k);
            }
            return new int[] {n};
        }
        int ka = sa[sa.length - 1];
        if (ka != k) {
            throw new IllegalArgumentException("Inner dimension mismatch: " + ka + " vs " + k);
        }
        int[] outShape = new int[sa.length];
        System.arraycopy(sa, 0, outShape, 0, sa.length - 1);
        outShape[sa.length - 1] = n;
        return outShape;
    }

    /**
     * Executes {@code res = a @ dequant(bTransposed)^T}.
     *
     * @param a left {@code f32} activation tensor ({@code [K]} or {@code [..., M, K]})
     * @param bTransposed right quantized weight matrix {@code [N, K]}
     * @param res destination {@code f32} tensor
     * @return {@code res}
     */
    public static Tensor matmulQuantized(Tensor a, QuantizedTensor bTransposed, Tensor res) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(bTransposed, "bTransposed");
        Objects.requireNonNull(res, "res");

        TensorAccess tAccess = TensorAccess.getInstance();
        QuantizedTensorAccess qAccess = QuantizedTensorAccess.getInstance();
        tAccess.ensureOpen(a);
        qAccess.ensureOpen(bTransposed);
        tAccess.ensureOpen(res);

        ValidUtil.requireOperandF32("matmulQuantized input", a.getDType());
        ValidUtil.requireResultDType(DType.f32, res.getDType());
        ValidUtil.requireContiguousZeroOffsetOutput(res);

        try (ValidUtil.SafeOperand safeA = ValidUtil.prepareContiguousZeroOffset(a)) {
            Tensor ea = safeA.tensor();
            int[] sa = tAccess.getShapeUnsafe(ea);
            int[] sb = qAccess.getShapeUnsafe(bTransposed);
            if (sb.length != 2) {
                throw new IllegalArgumentException(
                        "matmulQuantized requires a 2-D quantized right operand [N, K], got " + Arrays.toString(sb));
            }
            int n = sb[0];
            int k = sb[1];
            int m;
            if (sa.length == 1) {
                if (sa[0] != k) {
                    throw new IllegalArgumentException("Inner dimension mismatch: " + sa[0] + " vs " + k);
                }
                m = 1;
            } else {
                int ka = sa[sa.length - 1];
                if (ka != k) {
                    throw new IllegalArgumentException("Inner dimension mismatch: " + ka + " vs " + k);
                }
                long mLong = 1;
                for (int i = 0; i < sa.length - 1; i++) {
                    mLong = Math.multiplyExact(mLong, sa[i]);
                }
                if (mLong > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("Total leading dimension exceeds Integer.MAX_VALUE: " + mLong);
                }
                m = (int) mLong;
            }

            int[] expectedOutShape = quantizedOutputShape(ea, bTransposed);
            ValidUtil.requireResultShape(expectedOutShape, tAccess.getShapeUnsafe(res));

            long idA = tAccess.getVramId(ea);
            long idB = qAccess.getVramId(bTransposed);
            long idRes = tAccess.getVramId(res);
            ValidUtil.requireNoAlias(idRes, idA, "matmulQuantized result must not alias an operand");
            ValidUtil.requireNoAlias(idRes, idB, "matmulQuantized result must not alias an operand");

            int status = NativeBindings.dispatchMatmulF32Quant(
                    idA, idB, idRes, m, n, k, bTransposed.getQuantType().code());
            NativeEngine.checkStatus(status, "QuantMatmulOps.matmulQuantized");
            return res;
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("HC4J native matmulQuantized failed", t);
        }
    }
}
