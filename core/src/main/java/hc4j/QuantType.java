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

/**
 * GGML block-quantization formats supported by {@link QuantizedTensor} and
 * HC4J's native GPU kernels ({@code Q4_0}, {@code Q8_0}, {@code Q4_K}, {@code Q6_K}).
 */
public enum QuantType {
    /** 4-bit symmetric block quantization: 32 weights per 18-byte block. */
    Q4_0(0, 32, 18),
    /** 8-bit symmetric block quantization: 32 weights per 34-byte block. */
    Q8_0(1, 32, 34),
    /** 4-bit K-quant super-block: 256 weights per 144-byte block. */
    Q4_K(2, 256, 144),
    /** 6-bit K-quant super-block: 256 weights per 210-byte block. */
    Q6_K(3, 256, 210);

    private final int code;
    private final int blockSize;
    private final int blockBytes;

    QuantType(int code, int blockSize, int blockBytes) {
        this.code = code;
        this.blockSize = blockSize;
        this.blockBytes = blockBytes;
    }

    /**
     * Returns the native C-ABI wire code ({@code HC4X_QUANT_*}) for this format.
     *
     * @return native wire code
     */
    public int code() {
        return code;
    }

    /**
     * Returns the number of scalar weights encoded in one quantized block ({@code 32} or {@code 256}).
     *
     * @return elements per block
     */
    public int blockSize() {
        return blockSize;
    }

    /**
     * Returns the encoded byte length of a single quantized block ({@code 18}, {@code 34}, {@code 144}, or {@code 210}).
     *
     * @return bytes per block
     */
    public int blockBytes() {
        return blockBytes;
    }

    /**
     * Computes the exact encoded byte length for {@code numElements} logical weights.
     *
     * @param numElements total number of elements (must be positive and divisible by {@link #blockSize()})
     * @return encoded byte count
     * @throws IllegalArgumentException if {@code numElements <= 0} or is not divisible by {@link #blockSize()}
     */
    public long byteSizeForElements(long numElements) {
        if (numElements <= 0 || numElements % blockSize != 0) {
            throw new IllegalArgumentException(
                    name() + " requires positive element count divisible by " + blockSize + ", got " + numElements);
        }
        return Math.multiplyExact(numElements / blockSize, (long) blockBytes);
    }

    /**
     * Resolves a {@link QuantType} from its native C-ABI wire code.
     *
     * @param code native {@code HC4X_QUANT_*} code
     * @return matching {@link QuantType}
     * @throws IllegalArgumentException if {@code code} is unknown
     */
    public static QuantType fromCode(int code) {
        for (QuantType qt : values()) {
            if (qt.code == code) {
                return qt;
            }
        }
        throw new IllegalArgumentException("Unknown QuantType code: " + code);
    }
}
