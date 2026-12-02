#!/usr/bin/env bash
# Builds the mod and writes dist/BettererWalkAndRun-<version>.zip, ready to install
# in Mod Organizer 2 ("Install a new mod from an archive"), and the optional
# text encoder as dist/BettererWalkAndRun-TextEncoder.zip, installed the same way.
#
#   ./release.sh            build everything and package
#   ./release.sh --test     also run the core tests first (needs build/linux)
#
# IW_DEPS          CommonLib, MSVC and DirectML packages (see tools/build_plugin.py)
# IW_TEXT_ENCODER  the text encoder (9 GB; lets sentences be changed in game) is an
#                  optional archive of its own, dist/BettererWalkAndRun-TextEncoder.zip,
#                  written when it is missing or out of date; 0 leaves it alone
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
if [ "${IW_TEXT_ENCODER:-1}" = 0 ]; then
    echo "Note: the text encoder's archive is left alone (IW_TEXT_ENCODER=0)."
elif [ -f models/text_encoder/llm2vec.onnx ] && [ -f models/text_encoder/llm2vec.onnx.data ]; then
    echo "The text encoder goes in an archive of its own (about 9 GB; some minutes when it has to be written)."
else
    echo "Note: models/text_encoder/llm2vec.onnx is not built (tools/export_text_encoder.py):"
    echo "      no text encoder archive is written."
fi

echo "Building and packaging..."
JOBS="${JOBS:-$(nproc)}" python3 tools/build_plugin.py package | grep -v '\.cc$' || true
archive="dist/BettererWalkAndRun-$(tr -d '[:space:]' < VERSION).${IW_BUILD:-1}.zip"
encoder=dist/BettererWalkAndRun-TextEncoder.zip
echo
echo "Done: $(readlink -f "$archive") ($(du -h "$archive" | cut -f1))"
echo "In Mod Organizer 2: Install a new mod from an archive, pick that file."
if [ -f "$encoder" ]; then
    echo
    echo "Optional, for changing the sentences in game: $(readlink -f "$encoder") ($(du -h "$encoder" | cut -f1))"
    echo "Installed the same way, as a mod of its own next to the first."
fi
