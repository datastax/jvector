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
package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.util.NumericUtils;
import org.junit.Test;

import java.util.Arrays;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

/** The cell walk's per-node top-k heaps keep the k best scores, negative ones included (DOT_PRODUCT of non-unit vectors). */
public class TestExactJoin {
    @Test
    public void heapsKeepTheBestScoresWhateverTheirSign() {
        // one node (ordinal 0) of source 0, one larger target (source 1), top 3
        var join = new ExactJoin(0, 0, 1, 3, 2, new int[] {0, 1}, false);
        int slot = join.slot(1, 0);
        float[] offered = {-0.9f, 0.2f, -0.1f, 0.5f, -0.5f, -0.05f, 0.0f};
        for (int i = 0; i < offered.length; i++) join.offer(slot, 100 + i, offered[i]);
        assertEquals(3, join.sizes[slot]);
        float[] kept = new float[3];
        for (int j = 0; j < 3; j++) kept[j] = NumericUtils.sortableIntToFloat((int) (join.heaps[slot * 3 + j] >>> 32));
        Arrays.sort(kept);
        assertArrayEquals(new float[] {0.0f, 0.2f, 0.5f}, kept, 0f);
        assertEquals("the threshold is the k-th best", 0.0f, join.thresholds[slot], 0f);
        // the ordinal rides in the low bits
        int worstOrdinal = (int) join.heaps[slot * 3];
        assertEquals(106, worstOrdinal);
    }
}
