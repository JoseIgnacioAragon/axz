#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 José Ignacio Aragón
#
# Bi-directional C <-> Odin wire-compatibility verification.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p build
if [ ! -x build/test_axz ]; then
    bash build.sh c
fi

odin build tests/interop_odin.odin -file -o:speed -out:build/interop_odin

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

./build/test_axz --interop-dump "$TMPDIR"
./build/interop_odin verify-c "$TMPDIR"
./build/interop_odin dump-odin "$TMPDIR"
./build/test_axz --interop-verify "$TMPDIR"
echo "C <-> Odin bi-directional wire interop: PASSED"
