// Loads ARDY as the plugin does and generates a few times, to try the
// graphics device on a real card without the game. Windows only; built by
// `tools/build_plugin.py check`, and run next to the mod's files:
//
//   device_check.exe DIRECTORY [own|shared] [ADAPTER]
//
// DIRECTORY is the mod's SKSE/Plugins/BettererWalkAndRun: the graphs,
// onnxruntime.dll, DirectML.dll and Agility/. Exits 0 when every generation
// came back, and prints which device they ran on.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "iw/ardy.h"
#include "iw/runtime.h"

int main(int argc, char** argv) {
    if (argc < 2) return std::printf("usage: device_check DIRECTORY [own|shared] [ADAPTER]\n"), 2;
    const std::filesystem::path directory = argv[1];
    const bool own = argc < 3 || std::strcmp(argv[2], "shared") != 0;
    const int adapter = argc > 3 ? std::atoi(argv[3]) : 0;
    iw::ArdyRuntime runtime;
    const bool loaded = runtime.load(directory, directory / "onnxruntime.dll", true, adapter, false, 4, own);
    std::printf("asked for %s device on adapter %d: %s\n", own ? "its own" : "the shared", adapter, runtime.status().c_str());
    if (!loaded) return 1;
    iw::ArdyInput input;
    input.history.assign(static_cast<size_t>(iw::kHistory) * iw::kFeatures, 0.0f);
    input.text.assign(iw::kTextWidth, 0.0f);
    input.noise.assign(iw::kNoiseValues, 0.1f);
    input.constraints.assign(static_cast<size_t>(iw::kWindow) * iw::kFeatures, 0.0f);
    input.observed = input.constraints;
    std::vector<float> features;
    for (int run = 0; run < 5; ++run) {
        const auto start = std::chrono::steady_clock::now();
        if (!runtime.generate(input, &features)) return std::printf("run %d: %s\n", run, runtime.status().c_str()), 1;
        std::printf("run %d: %zu values in %.0f ms\n", run, features.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    return 0;
}
