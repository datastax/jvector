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

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

/** PQ decoding into aligned off-heap rows (JDK 22+) matches decoding into heap rows (JDK 20), for every width. */
class Panama22DecodeTest {
    @Test
    void panamaProviderUsesTheJdk22Support() {
        // This module is compiled for JDK 22, so the Panama provider must find its support here.
        assertInstanceOf(Panama22VectorUtilSupport.class, new PanamaVectorizationProvider().getVectorUtilSupport());
    }

    @Test
    void segmentRowsMatchHeapRows() {
        var heap = new PanamaVectorUtilSupport();
        var segment = new Panama22VectorUtilSupport();
        var random = new Random(22);
        int k = 256;
        for (int width : new int[] {4, 6, 8, 12}) {
            for (int subspaces : new int[] {1, 7, 16, 33}) {
                var codebooks = new ArrayVectorFloat(k * width * subspaces);
                for (int i = 0; i < codebooks.length(); i++) codebooks.set(i, (float) random.nextGaussian());
                byte[] bytes = new byte[3 * subspaces];
                random.nextBytes(bytes);
                var codes = new ArrayByteSequence(bytes);
                int row = (subspaces * width + 63) & ~63;
                Object heapRows = heap.pqDecodeScratch(2 * row), segmentRows = segment.pqDecodeScratch(2 * row);
                String what = "width " + width + " subspaces " + subspaces;
                assertEquals(heap.pqDecode(codebooks, k, width, subspaces, codes, subspaces, heapRows, row),
                             segment.pqDecode(codebooks, k, width, subspaces, codes, subspaces, segmentRows, row), 1e-3f, what);
                float[] heapResult = new float[2], segmentResult = new float[2];
                assertEquals(heap.pqDecodeAndCompare(codebooks, k, width, subspaces, codes, 2 * subspaces, heapRows, 0, row, heapResult),
                             segment.pqDecodeAndCompare(codebooks, k, width, subspaces, codes, 2 * subspaces, segmentRows, 0, row, segmentResult),
                             1e-3f, what);
                assertEquals(heapResult[0], segmentResult[0], 1e-3f, what);
                assertEquals(heapResult[1], segmentResult[1], 1e-3f, what);
                assertEquals(heap.pqScratchDot(heapRows, 0, row, row), segment.pqScratchDot(segmentRows, 0, row, row), 1e-3f, what);
                assertEquals(heap.pqScratchSquareDistance(heapRows, 0, row, row),
                             segment.pqScratchSquareDistance(segmentRows, 0, row, row), 1e-3f, what);
            }
        }
    }
}
