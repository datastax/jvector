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
        var p = Params.of(growthRate, midpoint, minValue, maxValue);
        return DefaultVectorUtilSupport.logitNQT(Math.fma(code, p.logisticScale, p.logisticBias), p.inverseScaledGrowthRate, p.scaledMidpoint);
    }

    /**
     * Bounds how far another provider's decoding of the same code may legitimately differ from
     * {@link #decode8bit}. Kernels without fused multiply-add round {@code code * scale + bias} once more,
     * moving the logit input by up to one ulp; the logit is steep near its ends, so that is propagated
     * through the decoder. Two ulps of the result cover differently rounded setup constants.
     */
    public static float decodeSlack8bit(int code, float growthRate, float midpoint, float minValue, float maxValue) {
        var p = Params.of(growthRate, midpoint, minValue, maxValue);
        float input = Math.fma(code, p.logisticScale, p.logisticBias);
        float decoded = DefaultVectorUtilSupport.logitNQT(input, p.inverseScaledGrowthRate, p.scaledMidpoint);
        float up = DefaultVectorUtilSupport.logitNQT(Math.nextUp(input), p.inverseScaledGrowthRate, p.scaledMidpoint);
        float down = DefaultVectorUtilSupport.logitNQT(Math.nextDown(input), p.inverseScaledGrowthRate, p.scaledMidpoint);
        return Math.max(Math.abs(up - decoded), Math.abs(down - decoded)) + 2 * Math.ulp(decoded);
    }

    private static final class Params {
        final float inverseScaledGrowthRate;
        final float scaledMidpoint;
        final float logisticScale;
        final float logisticBias;

        private Params(float inverseScaledGrowthRate, float scaledMidpoint, float logisticScale, float logisticBias) {
            this.inverseScaledGrowthRate = inverseScaledGrowthRate;
            this.scaledMidpoint = scaledMidpoint;
            this.logisticScale = logisticScale;
            this.logisticBias = logisticBias;
        }

        static Params of(float growthRate, float midpoint, float minValue, float maxValue) {
            float delta = maxValue - minValue;
            float scaledGrowthRate = growthRate / delta;
            float scaledMidpoint = midpoint * delta;
            float logisticBias = DefaultVectorUtilSupport.logisticFunctionNQT(minValue, scaledGrowthRate, scaledMidpoint);
            float logisticScale = (DefaultVectorUtilSupport.logisticFunctionNQT(maxValue, scaledGrowthRate, scaledMidpoint) - logisticBias) / 255;
            return new Params(1 / scaledGrowthRate, scaledMidpoint, logisticScale, logisticBias);
        }
    }
}
