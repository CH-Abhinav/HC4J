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

package hc4j.internal.ffi;

import hc4j.QuantizedTensor;

/**
 * SharedSecrets bridge allowing {@code hc4j.internal.*} dispatchers to read
 * {@link QuantizedTensor} native handles without exposing them publicly.
 */
public abstract class QuantizedTensorAccess {

    private static volatile QuantizedTensorAccess instance;

    public static void setInstance(QuantizedTensorAccess access) {
        instance = access;
    }

    public static QuantizedTensorAccess getInstance() {
        QuantizedTensorAccess a = instance;
        if (a == null) {
            try {
                Class.forName(QuantizedTensor.class.getName(), true, QuantizedTensor.class.getClassLoader());
            } catch (ClassNotFoundException e) {
                throw new AssertionError("Failed to load QuantizedTensor class", e);
            }
            a = instance;
        }
        return a;
    }

    public abstract long getVramId(QuantizedTensor t);

    public abstract int[] getShapeUnsafe(QuantizedTensor t);

    public abstract void ensureOpen(QuantizedTensor t);
}
