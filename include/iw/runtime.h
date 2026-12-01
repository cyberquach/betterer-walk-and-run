// The model behind ONNX Runtime: DirectML on Windows, CPU anywhere.
#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "iw/model.h"

namespace iw {

class Runtime {
public:
    Runtime();
    ~Runtime();
    // `library` is the onnxruntime shared library, `model` the ONNX file.
    bool load(const std::filesystem::path& model, const std::filesystem::path& library, bool gpu, int adapter,
              bool allowCpuFallback, int cpuThreads);
    // Writes [64][366] values and the number of tokens generated.
    bool generate(const Tensors& tensors, std::vector<float>* motions, int* tokens);
    const std::string& status() const;
    bool usesGpu() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace iw
