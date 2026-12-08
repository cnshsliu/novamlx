#!/usr/bin/env bash
# Build and run tests in Release only (no Debug build).
#
#   Scripts/test-release.sh [swift test args, e.g. --filter Qwen4DFlashTests]
#
# Same metallib handling as `./build.sh test`: mlx.metallib is copied into each
# Release .xctest for the run and removed on exit, because an unsigned file left
# in Contents/MacOS breaks the next codesign of that bundle.
set -euo pipefail
cd "$(dirname "$0")/.."

PRODUCTS=".build/out/Products/Release"
METALLIB="dist/NovaMLX.app/Contents/MacOS/mlx.metallib"
[ -f "$METALLIB" ] || { echo "missing $METALLIB (run ./build.sh -c release first)" >&2; exit 1; }

cleanup() {
	for bundle in "$PRODUCTS"/*.xctest; do
		[ -d "$bundle" ] && rm -f "$bundle/Contents/MacOS/mlx.metallib"
	done
}
trap cleanup EXIT

swift build -c release --build-tests -Xswiftc -enable-testing
for bundle in "$PRODUCTS"/*.xctest; do
	[ -d "$bundle/Contents/MacOS" ] && cp "$METALLIB" "$bundle/Contents/MacOS/"
done
set +e
swift test -c release --skip-build "$@"
