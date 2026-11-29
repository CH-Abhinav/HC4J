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

package hc4j.internal.nn;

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
 * Dispatcher for fused quantized token embedding lookup ({@code Q4_0}, {@code Q8_0},
 * {@code Q4_K}, {@code Q6_K}).
 */
public final class QuantEmbeddingOps {

    private QuantEmbeddingOps() {
        throw new AssertionError("No instances of QuantEmbeddingOps");
    }

    /**
     * Gathers and dequantizes rows from 2-D quantized {@code table [vocabSize, hiddenDim]} for {@code i32 tokenIds}.
     *
     * @param table 2-D quantized embedding table {@code [vocabSize, hiddenDim]}
     * @param tokenIds {@code i32} token index tensor
     * @param res destination {@code f32} tensor {@code [..., hiddenDim]}
     * @return {@code res}
     */
    public static Tensor embeddingQuantized(QuantizedTensor table, Tensor tokenIds, Tensor res) {
        Objects.requireNonNull(table, "table");
        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(res, "res");

        TensorAccess tAccess = TensorAccess.getInstance();
        QuantizedTensorAccess qAccess = QuantizedTensorAccess.getInstance();
        qAccess.ensureOpen(table);
        tAccess.ensureOpen(tokenIds);
        tAccess.ensureOpen(res);

        if (tokenIds.getDType() != DType.i32) {
            throw new IllegalArgumentException("tokenIds must be i32, got " + tokenIds.getDType());
        }
        ValidUtil.requireResultDType(DType.f32, res.getDType());
        ValidUtil.requireContiguousZeroOffsetOutput(res);

        try (ValidUtil.SafeOperand safeTokens = ValidUtil.prepareContiguousZeroOffset(tokenIds)) {
            Tensor ek = safeTokens.tensor();
            int[] tableShape = qAccess.getShapeUnsafe(table);
            if (tableShape.length != 2) {
                throw new IllegalArgumentException(
                        "Quantized embedding table must be 2-D [vocabSize, hiddenDim], got "
                                + Arrays.toString(tableShape));
            }
            int vocabSize = tableShape[0];
            int hiddenDim = tableShape[1];

            int[] tokenShape = tAccess.getShapeUnsafe(ek);
            int[] expectedOutShape = new int[tokenShape.length + 1];
            System.arraycopy(tokenShape, 0, expectedOutShape, 0, tokenShape.length);
            expectedOutShape[tokenShape.length] = hiddenDim;
            ValidUtil.requireResultShape(expectedOutShape, tAccess.getShapeUnsafe(res));

            long idTable = qAccess.getVramId(table);
            long idTokens = tAccess.getVramId(ek);
            long idRes = tAccess.getVramId(res);
            ValidUtil.requireNoAlias(idRes, idTable, "embeddingQuantized result must not alias table");
            ValidUtil.requireNoAlias(idRes, idTokens, "embeddingQuantized result must not alias tokenIds");

            long numTokensLong = ek.getSize();
            if (numTokensLong > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Total token count exceeds Integer.MAX_VALUE: " + numTokensLong);
            }
            int numTokens = (int) numTokensLong;

            int status = NativeBindings.dispatchEmbeddingQuant(
                    idTable, idTokens, idRes, vocabSize, hiddenDim, numTokens, table.getQuantType().code());
            NativeEngine.checkStatus(status, "QuantEmbeddingOps.embeddingQuantized");
            return res;
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("HC4J GPU Error: embeddingQuantized failed", t);
        }
    }
}
