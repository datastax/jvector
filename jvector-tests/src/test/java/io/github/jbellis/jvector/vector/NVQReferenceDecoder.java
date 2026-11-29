/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.vector;

/**
 * Decodes 8-bit NVQ codes one dimension at a time with the scalar reference functions, so tests can
 * rebuild a quantized vector as plain floats without going through any SIMD kernel.
 */
public final class NVQReferenceDecoder {
    private NVQReferenceDecoder() {
    }

    public static float decode8bit(int code, float growthRate, float midpoint, float minValue, float maxValue) {
        float delta = maxValue - minValue;
        float scaledGrowthRate = growthRate / delta;
        float scaledMidpoint = midpoint * delta;
        float logisticBias = DefaultVectorUtilSupport.logisticFunctionNQT(minValue, scaledGrowthRate, scaledMidpoint);
        float logisticScale = (DefaultVectorUtilSupport.logisticFunctionNQT(maxValue, scaledGrowthRate, scaledMidpoint) - logisticBias) / 255;
        return DefaultVectorUtilSupport.scaledLogitFunctionNQT(code, 1 / scaledGrowthRate, scaledMidpoint, logisticScale, logisticBias);
    }
}
