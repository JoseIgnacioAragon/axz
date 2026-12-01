#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 José Ignacio Aragón
#
# One-command POSIX build, test, and interop runner for AXZ (C + Odin).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CMD="${1:-all}"
CC="${CC:-cc}"

build_c() {
    mkdir -p build
    echo "[build] C library + CLI ($CC)"
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include -Ic/src -c c/src/axz_simd.c -o build/axz_simd.o
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include -Ic/src -c c/src/axz_transforms.c -o build/axz_transforms.o
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include -Ic/src -c c/src/axz_codec.c -o build/axz_codec.o
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include -Ic/src -c c/src/axz_archive.c -o build/axz_archive.o
    ar rcs build/libaxz.a build/axz_simd.o build/axz_transforms.o build/axz_codec.o build/axz_archive.o
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include c/cli/main.c build/libaxz.a -pthread -o build/axz
    $CC -std=c11 -O3 -Wall -Wextra -Wpedantic -Wshadow -Werror \
        -Ic/include tests/test_axz.c build/libaxz.a -pthread -o build/test_axz
}

case "$CMD" in
    all)
        build_c
        ./build/test_axz
        if command -v odin >/dev/null 2>&1; then
            echo "[test] Odin package"
            odin test odin/axz -o:speed -out:build/test_axz_odin
            echo "[test] C <-> Odin wire interop"
            bash tests/test_interop.sh
        fi
        ;;
    c)
        build_c
        ;;
    test)
        build_c
        ./build/test_axz
        ;;
    san)
        mkdir -p build
        $CC -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
            -Wall -Wextra -Wpedantic -Wshadow -Werror -Ic/include -Ic/src \
            c/src/axz_simd.c c/src/axz_transforms.c c/src/axz_codec.c c/src/axz_archive.c \
            tests/test_axz.c -pthread -o build/test_axz_san
        ./build/test_axz_san
        ;;
    clean)
        rm -rf build
        ;;
    *)
        echo "usage: $0 [all|c|test|san|clean]" >&2
        exit 1
        ;;
esac
