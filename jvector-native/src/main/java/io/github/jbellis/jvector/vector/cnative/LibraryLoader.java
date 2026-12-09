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

import java.io.File;
import java.nio.file.Files;
import java.util.Locale;

/**
 * This class is used to load supporting native libraries. First, it tries to load the library from the system path.
 * If that fails, it tries to load the library from the classpath (using the usual copying to a tmp directory route).
 * <p>
 * One resource per supported platform may be bundled in the jar:
 * <ul>
 *   <li>{@code /libjvector-x86_64.so}  — Linux x86_64</li>
 *   <li>{@code /libjvector-aarch64.so} — Linux aarch64</li>
 *   <li>{@code /jvector-windows-x86_64.dll} — Windows x86_64</li>
 * </ul>
 * At runtime the correct file is chosen based on {@code os.name} and {@code os.arch}. Release jars
 * contain all of them; a development build contains only the library built on the current machine.
 */
public class LibraryLoader {
    private LibraryLoader() {}

    /**
     * Returns the classpath resource name for the native library appropriate for the
     * current operating system and CPU architecture, or {@code null} when the platform is not supported.
     */
    static String resourceNameForPlatform() {
        return resourceNameForPlatform("jvector");
    }

    static String resourceNameForPlatform(String library) {
        return resourceNameFor(library, System.getProperty("os.name", ""), System.getProperty("os.arch", ""));
    }

    /// Maps a library name and `os.name` / `os.arch` values to the bundled resource name, or `null`
    /// if the platform is unsupported. The Linux names predate multi-platform support and are kept
    /// for compatibility.
    static String resourceNameFor(String library, String osName, String archName) {
        String os = osName.toLowerCase(Locale.ROOT);
        boolean aarch64 = archName.equals("aarch64") || archName.equals("arm64");
        boolean x86_64 = archName.equals("amd64") || archName.equals("x86_64");
        if (os.contains("linux")) {
            if (aarch64) return "/lib" + library + "-aarch64.so";
            if (x86_64) return "/lib" + library + "-x86_64.so";
        } else if (os.contains("windows")) {
            if (x86_64) return "/" + library + "-windows-x86_64.dll";
        }
        return null;
    }

    /// Load the jvector native library, from `java.library.path` first and then from the bundled
    /// classpath resource.
    ///
    /// Returns `false` when the library is unavailable, native access is denied to this module
    /// (`IllegalCallerException`, e.g. with `--illegal-native-access=deny`), or a security policy
    /// blocks loading (`SecurityException`). The bundled copy isn't retried after access denial.
    public static boolean loadJvector() { return loadLibrary("jvector"); }

    /** Loads the optional oneDNN add-on for FP32 base batches and FP16/INT8 queries; Highway stays independent. */
    public static boolean loadAshFp16() { return loadLibrary("jvector_ash_fp16"); }

    private static boolean loadLibrary(String library) {
        try {
            System.loadLibrary(library);
            return true;
        } catch (UnsatisfiedLinkError e) {
            // ignore
        } catch (IllegalCallerException | SecurityException e) {
            return false; // native access or library loading denied
        }
        try {
            // reinventing the wheel instead of picking up deps, so we'll just use the classloader to load the library
            // as a resource and then copy it to a tmp directory and load it from there
            String resourceName = resourceNameForPlatform(library);
            if (resourceName == null) {
                return false; // unsupported platform
            }
            String baseName = resourceName.substring(1, resourceName.lastIndexOf('.'));   // e.g. "libjvector-aarch64"
            String ext      = resourceName.substring(resourceName.lastIndexOf('.'));      // e.g. ".so"
            try (var in = LibraryLoader.class.getResourceAsStream(resourceName)) {
                if (in == null) {
                    return false; // couldn't find library
                }
                File tmpLibFile = File.createTempFile(baseName, ext);
                // Keep the file until JVM exit instead of deleting it right after loading: profilers
                // (perf, async-profiler) resolve native symbols from the mapped file, which shows up as
                // "(deleted)" and can't be read if it is unlinked while the library is mapped.
                tmpLibFile.deleteOnExit();
                try (var out = Files.newOutputStream(tmpLibFile.toPath())) {
                    in.transferTo(out);
                }
                System.load(tmpLibFile.getAbsolutePath());
                return true;
            }
        } catch (Exception | UnsatisfiedLinkError e) {
            // ignore
        }
        return false;
    }

}
