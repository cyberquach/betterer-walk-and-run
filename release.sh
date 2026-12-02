#!/usr/bin/env bash
# Builds the mod and writes dist/ImmersiveWalk-<version>.zip, ready to install
# in Mod Organizer 2 ("Install a new mod from an archive").
#
#   ./release.sh            build everything and package
#   ./release.sh --test     also run the core tests first (needs build/linux)
#
# IW_DEPS          CommonLib, MSVC and DirectML packages (see tools/build_plugin.py)
# IW_TEXT_ENCODER  set to put the text encoder (gigabytes) in the archive
# IW_BUILD      build number, the fourth part of the version (default 1)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

python=python3
[ -x .venv/bin/python ] && python=.venv/bin/python

if [ "${1:-}" = "--test" ]; then
    cmake --build build/linux -j"$(nproc)"
    build/linux/core_test
fi

for file in ardy_history.onnx ardy_step.onnx ardy_decode.onnx ardy_contract.bin; do
    if [ ! -f "models/$file" ]; then
        echo "models/$file is missing: export NVIDIA's ARDY-Core-RP-20FPS-Horizon40 to ONNX first" >&2
        exit 1
    fi
done
if [ ! -f models/text_encoder/llm2vec.onnx ]; then
    echo "Note: models/text_encoder/llm2vec.onnx is not built (tools/export_text_encoder.py);"
    echo "      the mod then uses only the sentences already baked in models/prompts."
fi

echo "Building and packaging..."
JOBS="${JOBS:-$(nproc)}" python3 tools/build_plugin.py package | grep -v '\.cc$' || true
archive=$(ls -t dist/ImmersiveWalk-*.zip | head -1)
echo
echo "Done: $(readlink -f "$archive") ($(du -h "$archive" | cut -f1))"
echo "In Mod Organizer 2: Install a new mod from an archive, pick that file."
