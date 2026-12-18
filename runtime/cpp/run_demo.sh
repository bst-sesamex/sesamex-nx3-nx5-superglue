#!/bin/sh
set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

VARIANT="outdoor"
PLATFORM=""
_sys_info=""
for _f in /proc/device-tree/compatible /proc/device-tree/model /etc/os-release; do
    [ -r "$_f" ] && _sys_info="$_sys_info $(tr '\000' ' ' < "$_f" 2>/dev/null || true)"
done
_sys_info="$_sys_info $(uname -a 2>/dev/null || true)"
case "$(printf '%s' "$_sys_info" | tr '[:upper:]' '[:lower:]')" in
    *a1000*) PLATFORM="a1000" ;;
    *)       PLATFORM="c1200" ;;
esac

while [ "$#" -gt 0 ]; do
    case "$1" in
        c1200|-C1200|-c1200) PLATFORM="c1200"; shift ;;
        a1000|-A1000|-a1000) PLATFORM="a1000"; shift ;;
        outdoor|superglue_outdoor) VARIANT="outdoor"; shift ;;
        indoor|superglue_indoor)   VARIANT="indoor"; shift ;;
        --) shift; break ;;
        *) break ;;
    esac
done

TARGET=""
for cand in \
    "$SCRIPT_DIR/superglue-$PLATFORM" \
    "$SCRIPT_DIR/../prebuild/superglue-$PLATFORM" \
    "$SCRIPT_DIR/build/superglue-$PLATFORM"; do
    if [ -x "$cand" ]; then TARGET="$cand"; break; fi
done
if [ -z "$TARGET" ]; then
    echo "superglue-$PLATFORM not found in $SCRIPT_DIR, ../prebuild, or ./build" >&2
    exit 1
fi

MODEL1="$SCRIPT_DIR/../../model/$PLATFORM/superglue_${VARIANT}-part1-$PLATFORM/superglue_${VARIANT}-part1.meta"
MODEL2="$SCRIPT_DIR/../../model/$PLATFORM/superglue_${VARIANT}-part2-$PLATFORM/superglue_${VARIANT}-part2.meta"
if [ ! -f "$MODEL1" ] || [ ! -f "$MODEL2" ]; then
    MODEL1="$SCRIPT_DIR/superglue_${VARIANT}-part1-$PLATFORM/superglue_${VARIANT}-part1.meta"
    MODEL2="$SCRIPT_DIR/superglue_${VARIANT}-part2-$PLATFORM/superglue_${VARIANT}-part2.meta"
fi
if [ ! -f "$MODEL1" ] || [ ! -f "$MODEL2" ]; then
    echo "Model meta files not found: $MODEL1 / $MODEL2" >&2
    exit 1
fi

BIN_SCORE="4.41237974"
if [ "$VARIANT" = "indoor" ]; then
    BIN_SCORE="2.34571481"
fi

DATA_DIR="$SCRIPT_DIR/../../test_data"
if [ ! -f "$DATA_DIR/feat0.bin" ]; then
    DATA_DIR="$SCRIPT_DIR/features"
fi

exec "$TARGET" \
    --model "$MODEL1" \
    --model2 "$MODEL2" \
    --feat0 "$DATA_DIR/feat0.bin" \
    --feat1 "$DATA_DIR/feat1.bin" \
    --img0 "$DATA_DIR/image0_prepared.png" \
    --img1 "$DATA_DIR/image1_prepared.png" \
    --bin-score "$BIN_SCORE" \
    --output "superglue_${VARIANT}_inferresult.jpg" \
    --result-dir "result-$PLATFORM" \
    "$@"
