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

package io.github.jbellis.jvector.vector.cnative;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class LibraryLoaderTest {
    private static final String ASH = "jvector_ash_fp16";

    @Test
    void linuxNamesAreUnchanged() {
        for (String arch : new String[]{"amd64", "x86_64"}) {
            assertEquals("/libjvector-x86_64.so", LibraryLoader.resourceNameFor("jvector", "Linux", arch));
            assertEquals("/libjvector_ash_fp16-x86_64.so", LibraryLoader.resourceNameFor(ASH, "Linux", arch));
        }
        for (String arch : new String[]{"aarch64", "arm64"}) {
            assertEquals("/libjvector-aarch64.so", LibraryLoader.resourceNameFor("jvector", "Linux", arch));
            assertEquals("/libjvector_ash_fp16-aarch64.so", LibraryLoader.resourceNameFor(ASH, "Linux", arch));
        }
    }

    @Test
    void windowsX86_64() {
        assertEquals("/jvector-windows-x86_64.dll", LibraryLoader.resourceNameFor("jvector", "Windows 11", "amd64"));
        assertEquals("/jvector-windows-x86_64.dll", LibraryLoader.resourceNameFor("jvector", "Windows Server 2022", "x86_64"));
    }

    @Test
    void unsupportedPlatforms() {
        for (String library : new String[]{"jvector", ASH}) {
            assertNull(LibraryLoader.resourceNameFor(library, "Windows 11", "aarch64"));
            assertNull(LibraryLoader.resourceNameFor(library, "Linux", "riscv64"));
            assertNull(LibraryLoader.resourceNameFor(library, "Linux", "unsupported"));
            assertNull(LibraryLoader.resourceNameFor(library, "FreeBSD", "amd64"));
        }
    }
}
