#!/usr/bin/env bash
# Builds the AnuVikar C++ shared library.
# Run this once after cloning the repository, and again after any C++ source change.
#
# Usage:
#   bash build_anuvikar.sh            # auto-detect platform
#   bash build_anuvikar.sh --debug    # debug build (slower, more verbose)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ANUVIKAR_DIR="$SCRIPT_DIR/anuvikar"

BUILD_TYPE="Release"
if [[ "$1" == "--debug" ]]; then
    BUILD_TYPE="Debug"
fi

# Choose build directory based on OS
if [[ "$(uname)" == "Darwin" ]]; then
    BUILD_DIR="$ANUVIKAR_DIR/_build_mac"
    echo "Platform: macOS"
else
    BUILD_DIR="$ANUVIKAR_DIR/_build"
    echo "Platform: Linux"
fi

echo "Build directory: $BUILD_DIR"
echo "Build type: $BUILD_TYPE"
echo ""

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Re-run cmake if cache is missing or stale
if [[ ! -f "CMakeCache.txt" ]]; then
    cmake "$ANUVIKAR_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
else
    # Check if cache points to wrong source (e.g. after moving the directory)
    CACHED_SOURCE=$(grep "^CMAKE_HOME_DIRECTORY" CMakeCache.txt 2>/dev/null | cut -d= -f2 || true)
    if [[ "$CACHED_SOURCE" != "$ANUVIKAR_DIR" ]]; then
        echo "Stale CMake cache detected — clearing and reconfiguring..."
        rm -f CMakeCache.txt
        cmake "$ANUVIKAR_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
    fi
fi

# Build only the shared library (skip executables and tests)
make anuvikar_shared -j"$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

echo ""
echo "Build complete."
ls -lh "$BUILD_DIR"/libanuvikar_shared.*
