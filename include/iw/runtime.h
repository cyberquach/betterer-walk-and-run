// ARDY's three exported graphs, and the text encoder, behind ONNX Runtime:
// DirectML on Windows, CPU anywhere.
//
// On DirectML the model can have a graphics device of its own (Direct3D 12's
// Independent Devices) rather than the one device of the adapter that
// everything in the process shares, graphics mods among them.
#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace iw {

// One generation's inputs.
struct ArdyInput {
    std::vector<float> history;      // [40][330]
    std::vector<float> text;         // [4096]
    std::vector<float> noise;        // [10][148]
    float heading = 0;
    std::vector<float> constraints;  // [80][330]
    std::vector<float> observed;     // [80][330]
    float textGuidance = 3.5f, constraintGuidance = 1.5f;
};

class ArdyRuntime {
public:
    ArdyRuntime();
    ~ArdyRuntime();
    // `library` is the onnxruntime shared library; the graphs are in `directory`.
    // `ownDevice`: on a device of the model's own, and where that cannot be
    // made (an old Windows, a driver without it), on the shared one after all.
    bool load(const std::filesystem::path& directory, const std::filesystem::path& library, bool gpu, int adapter,
              bool allowCpuFallback, int cpuThreads, bool ownDevice = false);
    // Writes [80][330] normalised features.
    bool generate(const ArdyInput& input, std::vector<float>* features);
    const std::string& status() const;
    bool usesGpu() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The sentence encoder (LLM2Vec on Llama 3, quantised), always on the CPU.
// It is several gigabytes: loaded when there is a sentence to encode and
// let go of afterwards.
class TextEncoder {
public:
    TextEncoder();
    ~TextEncoder();
    bool load(const std::filesystem::path& model, const std::filesystem::path& library, int cpuThreads);
    void unload();
    bool loaded() const;
    // `ids` and `pool` have one entry per token; writes 4096 values.
    bool encode(const std::vector<std::int64_t>& ids, const std::vector<float>& pool, std::vector<float>* embedding);
    const std::string& status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace iw
