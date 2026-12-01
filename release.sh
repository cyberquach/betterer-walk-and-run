#!/usr/bin/env bash
# Builds the mod and writes dist/ImmersiveWalk-<version>.zip, ready to install
# in Mod Organizer 2 ("Install a new mod from an archive").
#
#   ./release.sh            build everything and package
#   ./release.sh --test     also run the core tests first (needs build/linux)
#
# MOTIONBRICKS  NVIDIA's motionbricks checkout, for the model (default ../motionbricks-release)
# IW_DEPS       CommonLib, MSVC and DirectML packages (see tools/build_plugin.py)
# IW_PUBLIC     set to leave targets.bin out (it is baked from NVIDIA's evaluation-only sample clips)
# IW_BUILD      build number, the fourth part of the version (default 1)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

python=python3
[ -x .venv/bin/python ] && python=.venv/bin/python

if [ "${1:-}" = "--test" ]; then
    cmake --build build/linux -j"$(nproc)"
    build/linux/core_test
fi

model=models/motionbricks_soma.onnx
if [ ! -f "$model" ]; then
    source="${MOTIONBRICKS:-../motionbricks-release}/motionbricks/assets/onnx/soma/mmm_v6_soma_fp16.onnx"
    if [ ! -f "$source" ]; then
        echo "The model was not found at $source" >&2
        echo "Set MOTIONBRICKS to a checkout of https://github.com/NVlabs/motionbricks" >&2
        exit 1
    fi
    echo "Patching the model for DirectML..."
    "$python" tools/patch_onnx_dml.py "$source" "$model" --verify
fi

# The poses the demo steers with, from its sample clips. Without them the mod
# still works, steering the hips only.
if [ ! -f models/targets.bin ] && [ -d "${MOTIONBRICKS:-../motionbricks-release}/assets/motions/soma" ]; then
    echo "Baking the target poses..."
    "$python" tools/make_targets.py "${MOTIONBRICKS:-../motionbricks-release}" models/targets.bin >/dev/null
fi

echo "Building and packaging..."
JOBS="${JOBS:-$(nproc)}" python3 tools/build_plugin.py package | grep -v '\.cc$' || true
archive=$(ls -t dist/ImmersiveWalk-*.zip | head -1)
echo
echo "Done: $(readlink -f "$archive") ($(du -h "$archive" | cut -f1))"
echo "In Mod Organizer 2: Install a new mod from an archive, pick that file."
