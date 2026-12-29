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

package io.github.jbellis.jvector.util;

import java.io.IOException;

public class ExceptionUtils {
    public static void throwIoException(Throwable t) throws IOException {
        if (t instanceof RuntimeException) {
            throw (RuntimeException) t;
        } else if (t instanceof Error) {
            throw (Error) t;
        } else if (t instanceof IOException) {
            throw (IOException) t;
        } else {
            throw new RuntimeException(t);
        }
    }

    /**
     * Closes each of {@code resources} that is {@link AutoCloseable}, in order, attempting every one; the others are
     * skipped. When {@code primary}, the failure of the operation the resources served, is not null, each close
     * failure is added to it as suppressed and nothing is thrown, so the original failure is kept. Otherwise the
     * first close failure is thrown, or the first {@link Error} if one occurs, with the others suppressed; a checked
     * exception is wrapped in a RuntimeException.
     */
    public static void closeAll(Throwable primary, Object... resources) {
        Throwable failure = null;
        for (Object resource : resources) {
            if (!(resource instanceof AutoCloseable)) {
                continue;
            }
            try {
                ((AutoCloseable) resource).close();
            } catch (Exception | Error e) {
                if (primary != null) {
                    if (primary != e) {
                        primary.addSuppressed(e);
                    }
                } else if (failure == null) {
                    failure = e;
                } else if (e instanceof Error && !(failure instanceof Error)) {
                    e.addSuppressed(failure);
                    failure = e;
                } else if (failure != e) {
                    failure.addSuppressed(e);
                }
            }
        }
        if (failure instanceof Error) {
            throw (Error) failure;
        }
        if (failure instanceof RuntimeException) {
            throw (RuntimeException) failure;
        }
        if (failure != null) {
            throw new RuntimeException(failure);
        }
    }
}
