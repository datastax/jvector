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

package io.github.jbellis.jvector.graph.disk.feature;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.NVQuantization;
import org.junit.Test;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;

/** One NVQ rerank vector per thread serves every index of the same shape and is replaced for another shape. */
public class TestNVQScratch extends RandomizedTest {
    private static NVQuantization nvq(int dimension, int subvectors) {
        var vectors = createRandomVectors(200, dimension);
        return NVQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), subvectors);
    }

    @Test
    public void testSharedAcrossIndexesOfOneShape() {
        var a = nvq(64, 2);
        var b = nvq(64, 2);
        var c = nvq(96, 2);
        var forA = NVQScratch.forShape(a);
        assertSame(forA, NVQScratch.forShape(b));
        var forC = NVQScratch.forShape(c);
        assertNotSame(forA, forC);
        assertEquals(c.subvectorSizesAndOffsets.length, forC.subVectors.length);
        assertSame(forC, NVQScratch.forShape(c));
    }
}
