#include "iw/runtime.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "onnxruntime_c_api.h"

namespace iw {
namespace {
struct DmlApi {
    OrtStatus*(ORT_API_CALL* append)(OrtSessionOptions*, int);
};
}  // namespace

struct Runtime::Impl {
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* memory = nullptr;
    OrtSession* session = nullptr;
    std::string status = "model not loaded";
    bool gpu = false;

    ~Impl() {
        close();
        if (memory) api->ReleaseMemoryInfo(memory);
        if (env) api->ReleaseEnv(env);
    }
    void close() {
        if (session) api->ReleaseSession(session);
        session = nullptr;
        gpu = false;
    }
    void check(OrtStatus* error) {
        if (!error) return;
        std::string message = api->GetErrorMessage(error);
        api->ReleaseStatus(error);
        throw std::runtime_error(message);
    }
    void initialize(const std::filesystem::path& library) {
        if (api) return;
#ifdef _WIN32
        // A private copy: other mods ship their own onnxruntime.dll builds.
        auto handle = LoadLibraryExW(library.c_str(), nullptr,
                                     LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!handle) throw std::runtime_error("cannot load the private onnxruntime.dll");
        auto get = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(GetProcAddress(handle, "OrtGetApiBase"));
#else
        auto handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        auto get = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(dlsym(handle, "OrtGetApiBase"));
#endif
        if (!get) throw std::runtime_error("the ONNX Runtime library has no OrtGetApiBase");
        // Accept an older library than the header: nothing recent is used.
        for (int version = ORT_API_VERSION; version >= 16 && !api; --version) api = get()->GetApi(version);
        if (!api) throw std::runtime_error("the ONNX Runtime library is too old");
        check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ImmersiveWalk", &env));
        check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    }
    void create(const std::filesystem::path& model, const std::filesystem::path& library, bool useGpu, int adapter,
                int cpuThreads) {
        close();
#ifdef _WIN32
        if (useGpu && !LoadLibraryExW((library.parent_path() / L"DirectML.dll").c_str(), nullptr,
                                      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS))
            throw std::runtime_error("cannot load the private DirectML.dll");
#else
        (void)library;
        if (useGpu) throw std::runtime_error("DirectML requires Windows");
#endif
        OrtSessionOptions* options = nullptr;
        check(api->CreateSessionOptions(&options));
        struct Release {
            const OrtApi* api;
            OrtSessionOptions* options;
            ~Release() { api->ReleaseSessionOptions(options); }
        } release{api, options};
        check(api->SetSessionExecutionMode(options, ORT_SEQUENTIAL));
        // One level short of everything: the layout rewrites of the highest
        // level gain nothing here and crash ONNX Runtime 1.32 on the
        // half-precision model.
        check(api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_EXTENDED));
        check(api->SetIntraOpNumThreads(options, std::max(1, cpuThreads)));
        check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
        if (useGpu) {
            check(api->DisableMemPattern(options));
            const DmlApi* dml = nullptr;
            check(api->GetExecutionProviderApi("DML", 16, reinterpret_cast<const void**>(&dml)));
            if (!dml) throw std::runtime_error("this ONNX Runtime has no DirectML");
            check(dml->append(options, adapter));
        }
        check(api->CreateSession(env, model.c_str(), options, &session));
        gpu = useGpu;
        status = useGpu ? "DirectML" : "CPU";
    }
};

Runtime::Runtime() : impl_(std::make_unique<Impl>()) {}
Runtime::~Runtime() = default;
const std::string& Runtime::status() const { return impl_->status; }
bool Runtime::usesGpu() const { return impl_->gpu; }

bool Runtime::load(const std::filesystem::path& model, const std::filesystem::path& library, bool gpu, int adapter,
                   bool allowCpuFallback, int cpuThreads) {
    try {
        if (!std::filesystem::exists(model)) throw std::runtime_error("model file not found: " + model.string());
        impl_->initialize(library);
        impl_->create(model, library, gpu, adapter, cpuThreads);
        return true;
    } catch (const std::exception& error) {
        const std::string cause = error.what();
        if (impl_->api) impl_->close();
        if (gpu && allowCpuFallback && impl_->api) {
            try {
                impl_->create(model, library, false, adapter, cpuThreads);
                impl_->status += "; DirectML failed: " + cause;
                return true;
            } catch (const std::exception& fallback) {
                impl_->close();
                impl_->status = "CPU fallback failed: " + std::string(fallback.what()) + "; DirectML: " + cause;
                return false;
            }
        }
        impl_->status = "load failed: " + cause;
        return false;
    }
}

bool Runtime::generate(const Tensors& t, std::vector<float>* motions, int* tokens) {
    auto& m = *impl_;
    if (!m.session) return false;
    struct Input {
        const char* name;
        const void* data;
        size_t bytes;
        std::vector<int64_t> shape;
        ONNXTensorElementDataType type;
    };
    const auto F = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const auto I = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    const Input inputs[] = {
        {"global_root_values", t.globalRoot.data(), sizeof(t.globalRoot), {1, kSlots, 5}, F},
        {"has_global_root_values", t.hasGlobalRoot.data(), sizeof(t.hasGlobalRoot), {1, kSlots}, I},
        {"local_root_values", t.localRoot.data(), sizeof(t.localRoot), {1, kSlots, 4}, F},
        {"has_local_root_values", t.hasLocalRoot.data(), sizeof(t.hasLocalRoot), {1, kSlots}, I},
        {"local_poses", t.poses.data(), sizeof(t.poses), {1, kSlots, kPoseValues}, F},
        {"has_local_poses", t.hasPoses.data(), sizeof(t.hasPoses), {1, kSlots}, I},
        {"allowed_pred_num_tokens", t.allowedTokens.data(), sizeof(t.allowedTokens), {1, kMaxTokens - kMinTokens + 1}, I},
    };
    constexpr size_t count = std::size(inputs);
    const char* names[count];
    OrtValue* values[count] = {};
    OrtValue* outputs[2] = {};
    auto cleanup = [&] {
        for (auto* value : values)
            if (value) m.api->ReleaseValue(value);
        for (auto* value : outputs)
            if (value) m.api->ReleaseValue(value);
    };
    try {
        for (size_t i = 0; i < count; ++i) {
            names[i] = inputs[i].name;
            m.check(m.api->CreateTensorWithDataAsOrtValue(m.memory, const_cast<void*>(inputs[i].data), inputs[i].bytes,
                                                          inputs[i].shape.data(), inputs[i].shape.size(),
                                                          inputs[i].type, &values[i]));
        }
        const char* outputNames[] = {"pred_global_motions", "pred_num_tokens"};
        m.check(m.api->Run(m.session, nullptr, names, values, count, outputNames, 2, outputs));
        OrtTensorTypeAndShapeInfo* info = nullptr;
        m.check(m.api->GetTensorTypeAndShape(outputs[0], &info));
        size_t elements = 0;
        OrtStatus* error = m.api->GetTensorShapeElementCount(info, &elements);
        m.api->ReleaseTensorTypeAndShapeInfo(info);
        m.check(error);
        if (elements != static_cast<size_t>(kMotionFrames) * kMotionValues)
            throw std::runtime_error("the model's output is not [1][64][366]");
        float* data = nullptr;
        std::int32_t* number = nullptr;
        m.check(m.api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&data)));
        m.check(m.api->GetTensorMutableData(outputs[1], reinterpret_cast<void**>(&number)));
        motions->assign(data, data + elements);
        *tokens = *number;
        cleanup();
        return true;
    } catch (const std::exception& error) {
        cleanup();
        m.status = "generation failed: " + std::string(error.what());
        return false;
    }
}

}  // namespace iw
