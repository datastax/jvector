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

import org.junit.Test;

import static org.junit.Assert.assertEquals;

/** One of several sources' mapper over a shared new-ordinal space. */
public class TestArrayOrdinalMapper {
    @Test
    public void mapsEachSourceAndOmitsTheOthers() {
        // two sources of three nodes each, interleaved in the new space; source 1's node 1 is absent (-1)
        int[] newToOld = {0, 0, 1, 2, 2, -1};
        int[] newToSource = {0, 1, 0, 0, 1, -1};
        int[] oldToNew0 = {0, 2, 3};
        int[] oldToNew1 = {1, OrdinalMapper.OMITTED, 4};
        var m0 = new OrdinalMapper.ArrayMapper(0, oldToNew0, newToOld, newToSource, 5);
        var m1 = new OrdinalMapper.ArrayMapper(1, oldToNew1, newToOld, newToSource, 5);
        assertEquals(5, m0.maxOrdinal());
        for (int old = 0; old < 3; old++) {
            assertEquals(old, m0.newToOld(m0.oldToNew(old)));
            if (oldToNew1[old] != OrdinalMapper.OMITTED) assertEquals(old, m1.newToOld(m1.oldToNew(old)));
        }
        assertEquals("an old ordinal past the source", OrdinalMapper.OMITTED, m0.oldToNew(oldToNew0.length));
        assertEquals("a negative old ordinal", OrdinalMapper.OMITTED, m0.oldToNew(-1));
        assertEquals("a new ordinal past the output", OrdinalMapper.OMITTED, m0.newToOld(newToOld.length));
        {
        }
        // a new ordinal of the other source, of no source, or out of range maps back to nothing
        assertEquals(OrdinalMapper.OMITTED, m0.newToOld(1));
        assertEquals(OrdinalMapper.OMITTED, m1.newToOld(0));
        assertEquals(OrdinalMapper.OMITTED, m0.newToOld(5));
        assertEquals(OrdinalMapper.OMITTED, m0.newToOld(6));
        assertEquals(OrdinalMapper.OMITTED, m0.newToOld(-1));
    }
}
