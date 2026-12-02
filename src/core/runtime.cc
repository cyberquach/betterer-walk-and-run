#include "iw/runtime.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <mutex>
#include <stdexcept>

#include "iw/ardy.h"
#include "onnxruntime_c_api.h"

namespace iw {
namespace {
constexpr int kTokens = 20, kTokenFeatures = 148, kSteps = 5;
struct DmlApi {
    OrtStatus*(ORT_API_CALL* append)(OrtSessionOptions*, int);
};
struct Tensor {
    const char* name;
    void* data;
    std::vector<int64_t> shape;
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
};
bool valid(const std::vector<float>& values, size_t size) {
    return values.size() == size && std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

// One ONNX Runtime for the process: the library is loaded once and kept.
struct Ort {
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* memory = nullptr;
    std::mutex mutex;

    void check(OrtStatus* error) const {
        if (!error) return;
        std::string message = api->GetErrorMessage(error);
        api->ReleaseStatus(error);
        throw std::runtime_error(message);
    }
    void initialize(const std::filesystem::path& library) {
        std::lock_guard lock(mutex);
        if (api) return;
#ifdef _WIN32
        // A private copy: other mods ship their own onnxruntime.dll builds.
        auto handle = LoadLibraryExW(library.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!handle) throw std::runtime_error("cannot load the private onnxruntime.dll");
        auto get = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(GetProcAddress(handle, "OrtGetApiBase"));
#else
        auto handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        auto get = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(dlsym(handle, "OrtGetApiBase"));
#endif
        const OrtApi* found = get ? get()->GetApi(ORT_API_VERSION) : nullptr;
        if (!found) throw std::runtime_error("the ONNX Runtime library is older than this plugin was built for");
        OrtEnv* made = nullptr;
        if (OrtStatus* error = found->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "BettererWalkAndRun", &made)) {
            std::string message = found->GetErrorMessage(error);
            found->ReleaseStatus(error);
            throw std::runtime_error(message);
        }
        env = made;
        api = found;
        check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    }
    OrtSession* session(const std::filesystem::path& model, bool gpu, int adapter, int threads, [[maybe_unused]] const std::filesystem::path& library) {
#ifdef _WIN32
        if (gpu && !LoadLibraryExW((library.parent_path() / L"DirectML.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS))
            throw std::runtime_error("cannot load the private DirectML.dll");
#else
        if (gpu) throw std::runtime_error("DirectML requires Windows");
#endif
        OrtSessionOptions* options = nullptr;
        check(api->CreateSessionOptions(&options));
        struct Release {
            const OrtApi* api;
            OrtSessionOptions* options;
            ~Release() { api->ReleaseSessionOptions(options); }
        } release{api, options};
        check(api->SetSessionExecutionMode(options, ORT_SEQUENTIAL));
        check(api->SetIntraOpNumThreads(options, std::clamp(threads, 1, 64)));
        check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
        if (gpu) {
            check(api->DisableMemPattern(options));
            const DmlApi* dml = nullptr;
            check(api->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml)));
            if (!dml) throw std::runtime_error("this ONNX Runtime has no DirectML");
            check(dml->append(options, adapter));
        }
        OrtSession* made = nullptr;
        check(api->CreateSession(env, model.c_str(), options, &made));
        return made;
    }
    std::vector<float> run(OrtSession* session, const std::vector<Tensor>& tensors, const char* outputName, size_t expected) const {
        std::vector<const char*> names;
        std::vector<OrtValue*> inputs;
        OrtValue* output = nullptr;
        auto cleanup = [&] {
            for (auto* value : inputs) api->ReleaseValue(value);
            if (output) api->ReleaseValue(output);
        };
        try {
            for (const auto& tensor : tensors) {
                size_t elements = 1;
                for (auto dimension : tensor.shape) elements *= static_cast<size_t>(dimension);
                const size_t bytes = elements * (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? 8 : 4);
                OrtValue* value = nullptr;
                check(api->CreateTensorWithDataAsOrtValue(memory, tensor.data, bytes, tensor.shape.data(), tensor.shape.size(), tensor.type, &value));
                inputs.push_back(value);
                names.push_back(tensor.name);
            }
            check(api->Run(session, nullptr, names.data(), inputs.data(), inputs.size(), &outputName, 1, &output));
            OrtTensorTypeAndShapeInfo* info = nullptr;
            check(api->GetTensorTypeAndShape(output, &info));
            size_t count = 0;
            ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            OrtStatus* a = api->GetTensorShapeElementCount(info, &count);
            OrtStatus* b = api->GetTensorElementType(info, &type);
            api->ReleaseTensorTypeAndShapeInfo(info);
            check(a);
            check(b);
            if (count != expected || type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("the model's output is not the shape expected");
            float* data = nullptr;
            check(api->GetTensorMutableData(output, reinterpret_cast<void**>(&data)));
            std::vector<float> result(data, data + count);
            if (!valid(result, expected)) throw std::runtime_error("the model returned values that are not numbers");
            cleanup();
            return result;
        } catch (...) {
            cleanup();
            throw;
        }
    }
};
Ort& ort() {
    static Ort instance;
    return instance;
}
}  // namespace

struct ArdyRuntime::Impl {
    std::array<OrtSession*, 3> sessions{};
    std::string status = "ARDY not loaded";
    bool gpu = false;

    ~Impl() { close(); }
    void close() {
        for (auto& session : sessions) {
            if (session) ort().api->ReleaseSession(session);
            session = nullptr;
        }
        gpu = false;
    }
    void create(const std::filesystem::path& directory, const std::filesystem::path& library, bool useGpu, int adapter, int threads) {
        close();
        constexpr const char* files[] = {"ardy_history.onnx", "ardy_step.onnx", "ardy_decode.onnx"};
        for (size_t i = 0; i < sessions.size(); ++i) sessions[i] = ort().session(directory / files[i], useGpu, adapter, threads, library);
        gpu = useGpu;
        status = useGpu ? "DirectML" : "CPU";
    }
};

ArdyRuntime::ArdyRuntime() : impl_(std::make_unique<Impl>()) {}
ArdyRuntime::~ArdyRuntime() = default;
const std::string& ArdyRuntime::status() const { return impl_->status; }
bool ArdyRuntime::usesGpu() const { return impl_->gpu; }

bool ArdyRuntime::load(const std::filesystem::path& directory, const std::filesystem::path& library, bool gpu, int adapter,
                       bool allowCpuFallback, int cpuThreads) {
    try {
        std::ifstream contract(directory / "ardy_contract.bin", std::ios::binary);
        std::array<char, 8> magic{};
        std::array<uint32_t, 8> dimensions{};
        contract.read(magic.data(), magic.size());
        contract.read(reinterpret_cast<char*>(dimensions.data()), sizeof(dimensions));
        if (!contract || std::string(magic.data(), magic.size()) != "ARDYRT01" ||
            dimensions != std::array<uint32_t, 8>{1, 20, 40, 40, 330, 148, 4096, 5})
            throw std::runtime_error("ardy_contract.bin is missing or of another model");
        ort().initialize(library);
        impl_->create(directory, library, gpu, adapter, cpuThreads);
        return true;
    } catch (const std::exception& error) {
        const std::string cause = error.what();
        if (ort().api) impl_->close();
        if (gpu && allowCpuFallback && ort().api) {
            try {
                impl_->create(directory, library, false, adapter, cpuThreads);
                impl_->status += " (DirectML failed: " + cause + ")";
                return true;
            } catch (const std::exception& fallback) {
                impl_->close();
                impl_->status = "ARDY could not be loaded on the CPU: " + std::string(fallback.what()) + "; on DirectML: " + cause;
                return false;
            }
        }
        impl_->status = "ARDY could not be loaded: " + cause;
        return false;
    }
}

bool ArdyRuntime::generate(const ArdyInput& in, std::vector<float>* features) {
    features->clear();
    if (!impl_->sessions[2] || !valid(in.history, static_cast<size_t>(kHistory) * kFeatures) || !valid(in.text, kTextWidth) ||
        !valid(in.noise, kNoiseValues) || !std::isfinite(in.heading) || !valid(in.constraints, static_cast<size_t>(kWindow) * kFeatures) ||
        !valid(in.observed, static_cast<size_t>(kWindow) * kFeatures)) {
        impl_->status = "generation was asked for with unusable inputs, or before the model was loaded";
        return false;
    }
    auto data = [](const std::vector<float>& v) { return const_cast<float*>(v.data()); };
    try {
        const Ort& o = ort();
        auto history = o.run(impl_->sessions[0], {{"history", data(in.history), {1, kHistory, kFeatures}}}, "output", 10 * kTokenFeatures);
        std::vector<float> x(kTokens * kTokenFeatures);
        std::copy_n(history.begin(), 10 * kTokenFeatures, x.begin());
        std::copy_n(in.noise.begin(), 10 * kTokenFeatures, x.begin() + 10 * kTokenFeatures);
        float heading = in.heading;
        float guidance[2] = {in.textGuidance, in.constraintGuidance};
        for (int64_t step = kSteps - 1; step >= 0; --step) {
            x = o.run(impl_->sessions[1],
                      {{"x", x.data(), {1, kTokens, kTokenFeatures}},
                       {"text", data(in.text), {1, 1, kTextWidth}},
                       {"heading", &heading, {1}},
                       {"constraints", data(in.constraints), {1, kWindow, kFeatures}},
                       {"observed", data(in.observed), {1, kWindow, kFeatures}},
                       {"step", &step, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
                       {"guidance", guidance, {1, 2}}},
                      "output", kTokens * kTokenFeatures);
        }
        *features = o.run(impl_->sessions[2], {{"hybrid", x.data(), {1, kTokens, kTokenFeatures}}}, "output", static_cast<size_t>(kWindow) * kFeatures);
        return true;
    } catch (const std::exception& error) {
        impl_->status = "generation failed: " + std::string(error.what());
        return false;
    }
}

struct TextEncoder::Impl {
    OrtSession* session = nullptr;
    std::string status = "not loaded";
};

TextEncoder::TextEncoder() : impl_(std::make_unique<Impl>()) {}
TextEncoder::~TextEncoder() { unload(); }
bool TextEncoder::loaded() const { return impl_->session != nullptr; }
const std::string& TextEncoder::status() const { return impl_->status; }

void TextEncoder::unload() {
    if (impl_->session) ort().api->ReleaseSession(impl_->session);
    impl_->session = nullptr;
}

bool TextEncoder::load(const std::filesystem::path& model, const std::filesystem::path& library, int cpuThreads) {
    if (impl_->session) return true;
    try {
        ort().initialize(library);
        impl_->session = ort().session(model, false, 0, cpuThreads, library);
        impl_->status = "loaded";
        return true;
    } catch (const std::exception& error) {
        impl_->status = "the text encoder could not be loaded: " + std::string(error.what());
        return false;
    }
}

bool TextEncoder::encode(const std::vector<std::int64_t>& ids, const std::vector<float>& pool, std::vector<float>* embedding) {
    embedding->clear();
    if (!impl_->session || ids.empty() || ids.size() != pool.size()) return false;
    try {
        const int64_t length = static_cast<int64_t>(ids.size());
        *embedding = ort().run(impl_->session,
                               {{"input_ids", const_cast<std::int64_t*>(ids.data()), {1, length}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
                                {"pool_mask", const_cast<float*>(pool.data()), {1, length}}},
                               "embedding", kTextWidth);
        return true;
    } catch (const std::exception& error) {
        impl_->status = "encoding failed: " + std::string(error.what());
        return false;
    }
}

}  // namespace iw
