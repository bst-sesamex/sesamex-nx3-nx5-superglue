#!/bin/bash
set -e

BUILD_DIR=build
TARGET_SUFFIX=${1:-c1200}
if [ "$TARGET_SUFFIX" != "a1000" ] && [ "$TARGET_SUFFIX" != "c1200" ]; then
    echo "Usage: $0 [c1200|a1000]" >&2
    exit 1
fi

TARGET_NAME="superglue-${TARGET_SUFFIX}"
rm -rf "${BUILD_DIR}"
cmake -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DSUPERGLUE_TARGET_SUFFIX="${TARGET_SUFFIX}"
cmake --build "${BUILD_DIR}" --target "${TARGET_NAME}" -j"$(nproc)"
echo "Build done: ${BUILD_DIR}/${TARGET_NAME} -> ../prebuild/${TARGET_NAME}"
