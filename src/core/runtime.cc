#include "iw/runtime.h"

#ifdef _WIN32
#include <windows.h>
#include <d3d12.h>
#include <dxgi.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>

#include "iw/ardy.h"
#include "iw/device_factory.h"
#include "onnxruntime_c_api.h"

namespace iw {
namespace {
constexpr int kTokens = 20, kTokenFeatures = 148, kSteps = 5;
// The head of ONNX Runtime's OrtDmlApi (dml_provider_factory.h, which needs DirectML.h).
struct DmlApi {
    // On the adapter's device, as Direct3D hands it to everyone in the process.
    OrtStatus*(ORT_API_CALL* append)(OrtSessionOptions*, int);
    // On a DirectML device and a command queue that are given (IDMLDevice, ID3D12CommandQueue).
    OrtStatus*(ORT_API_CALL* appendDevice)(OrtSessionOptions*, void*, void*);
};
// The model's own device could not be had: the shared one is used instead.
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#ifdef _WIN32
// A graphics device of the mod's own (Direct3D 12's Independent Devices),
// with DirectML's device on it and a compute queue.
//
// D3D12CreateDevice gives every caller in the process the one device of an
// adapter. ReShade, Community Shaders and their like hook that call and work
// on that device, and what one of them does wrong there, or a wrapper handed
// out in the device's place, loses the device for the model as well. A device
// from the device factory is nobody else's. It is still the same graphics
// card and the same driver.
//
// Made once for an adapter and kept until the process ends, and so is a
// failure: a device that could not be made is not tried for again, and one
// that was lost is not made again. Never destroyed, even at exit: taking a
// device down can hold up the game's renderer.
struct OwnDevice {
    ID3D12Device* device = nullptr;
    IUnknown* dml = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    const char* from = "";  // which Direct3D 12 made it
    std::string failure;
    bool tried = false;
};
OwnDevice& ownDevice(int adapter) {
    static auto& all = *new std::map<int, OwnDevice>;
    return all[adapter];
}

std::string code(HRESULT hr) {
    char text[16];
    std::snprintf(text, sizeof text, "%08lX", static_cast<unsigned long>(hr));
    return text;
}
// Throws unless `hr` is a success that also produced `object`. The call that
// gives `hr` is a statement of its own, before this one: as an argument here
// it could be evaluated after the pointer it fills is read.
void made(HRESULT hr, const void* object, const char* stage) {
    if (SUCCEEDED(hr) && object) return;
    throw Unavailable(std::string(stage) + " failed (" + code(SUCCEEDED(hr) ? E_NOINTERFACE : hr) + ")");
}

// Why the device is gone, if it is: " [device removed: XXXXXXXX]".
std::string removedReason(const OwnDevice& own) {
    std::string out;
    if (const HRESULT hr = own.device ? own.device->GetDeviceRemovedReason() : S_OK; hr != S_OK) out += " [device removed: " + code(hr) + "]";
    if (own.dml) {
        // IDMLDevice::GetDeviceRemovedReason: the sixteenth entry, after
        // IUnknown's three and IDMLObject's four (DirectML.h is not included).
        using Reason = HRESULT(STDMETHODCALLTYPE*)(IUnknown*);
        if (const HRESULT hr = (*reinterpret_cast<Reason**>(own.dml))[15](own.dml); hr != S_OK) out += " [DirectML stopped: " + code(hr) + "]";
    }
    return out;
}

// The factory devices are made by: Windows' own, and where that has none
// (before the updates of August 2023), the Direct3D 12 the mod comes with,
// in `directory`/Agility. Only this factory is changed, never the Direct3D
// the process has chosen for itself.
independent::Factory* deviceFactory(independent::GetInterface get, const std::filesystem::path& directory, const char** from) {
    independent::Factory* factory = nullptr;
    HRESULT hr = get(independent::kFactoryClass, independent::kFactoryInterface, reinterpret_cast<void**>(&factory));
    if (SUCCEEDED(hr) && factory) return *from = "the system's Direct3D 12", factory;
    const std::string first = "Windows has no device factory (" + code(FAILED(hr) ? hr : E_NOINTERFACE) + ")";
    independent::Configuration* configuration = nullptr;
    hr = get(independent::kConfigurationClass, independent::kConfigurationInterface, reinterpret_cast<void**>(&configuration));
    if (FAILED(hr) || !configuration) throw Unavailable(first + ", nor a way to use the mod's own Direct3D 12 (" + code(FAILED(hr) ? hr : E_NOINTERFACE) + ")");
    // An absolute path in UTF-8 that ends in a separator.
    std::error_code ignored;
    const std::u8string wide = (std::filesystem::absolute(directory / L"Agility", ignored) / L"").u8string();
    const std::string path(wide.begin(), wide.end());
    factory = nullptr;
    hr = configuration->CreateDeviceFactory(independent::kAgilityVersion, path.c_str(), independent::kFactoryInterface, reinterpret_cast<void**>(&factory));
    configuration->Release();
    if (FAILED(hr) || !factory) throw Unavailable(first + ", and the mod's own Direct3D 12 in " + path + " gave none (" + code(FAILED(hr) ? hr : E_NOINTERFACE) + ")");
    return *from = "the Direct3D 12 the mod comes with", factory;
}

// `get` is d3d12.dll's D3D12GetInterface and `createDml` DirectML.dll's
// DMLCreateDevice. Throws Unavailable, the first time and every time after.
OwnDevice& makeOwnDevice(int index, const std::filesystem::path& directory, independent::GetInterface get, independent::CreateDml createDml) {
    OwnDevice& own = ownDevice(index);
    if (own.tried) {
        if (!own.failure.empty()) throw Unavailable(own.failure);
        return own;
    }
    own.tried = true;
    try {
        if (!get) throw Unavailable("this Direct3D 12 has no D3D12GetInterface");
        if (!createDml) throw Unavailable("DirectML.dll has no DMLCreateDevice");
        independent::Factory* factory = deviceFactory(get, directory, &own.from);
        struct Release {
            IUnknown* object;
            ~Release() { if (object) object->Release(); }
        } releaseFactory{factory}, releaseAdapter{nullptr};
        HRESULT hr = factory->SetFlags(independent::kStrictFlags);
        made(hr, factory, "setting the device apart");
        // The adapter is looked up, in the order DirectML counts them in, and
        // one that is not there is never replaced by another.
        IDXGIAdapter1* adapter = nullptr;
        {
            IDXGIFactory1* dxgi = nullptr;
            hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&dxgi));
            made(hr, dxgi, "listing the adapters");
            hr = index < 0 ? E_INVALIDARG : dxgi->EnumAdapters1(static_cast<UINT>(index), &adapter);
            dxgi->Release();
            releaseAdapter.object = adapter;
            made(hr, adapter, "finding the adapter");
            DXGI_ADAPTER_DESC1 description{};
            if (FAILED(adapter->GetDesc1(&description)) || (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) throw Unavailable("the adapter is not a graphics card");
        }
        hr = factory->CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&own.device));
        made(hr, own.device, "creating the device");
        hr = createDml(own.device, 0, independent::kDmlDevice, reinterpret_cast<void**>(&own.dml));
        made(hr, own.dml, "creating DirectML's device");
        // An ordinary compute queue: the driver's timeout stays as it is.
        D3D12_COMMAND_QUEUE_DESC description{};
        description.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        description.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        hr = own.device->CreateCommandQueue(&description, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&own.queue));
        made(hr, own.queue, "creating the command queue");
    } catch (const Unavailable& error) {
        // What was made before the failure is kept as it is.
        own.failure = error.what();
        throw;
    }
    return own;
}
#endif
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
    // `own`: on a graphics device of the mod's own rather than the one the
    // process shares. Throws Unavailable when there is no such device to be had.
    OrtSession* session(const std::filesystem::path& model, bool gpu, int adapter, int threads, [[maybe_unused]] const std::filesystem::path& library,
                        [[maybe_unused]] bool own = false) {
#ifdef _WIN32
        HMODULE directml = nullptr;
        if (gpu && !(directml = LoadLibraryExW((library.parent_path() / L"DirectML.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)))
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
#ifdef _WIN32
            if (own) {
                if (!dml->appendDevice) throw Unavailable("this ONNX Runtime cannot be given a device");
                static const HMODULE d3d12 = LoadLibraryW(L"d3d12.dll");
                const OwnDevice& device = makeOwnDevice(
                    adapter, library.parent_path(),
                    reinterpret_cast<independent::GetInterface>(reinterpret_cast<void*>(d3d12 ? GetProcAddress(d3d12, "D3D12GetInterface") : nullptr)),
                    reinterpret_cast<independent::CreateDml>(reinterpret_cast<void*>(GetProcAddress(directml, "DMLCreateDevice"))));
                // ONNX Runtime keeps the two as well: letting go of a session
                // frees its model and buffers, not the device.
                check(dml->appendDevice(options, device.dml, device.queue));
            } else
#endif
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
    int own = -1;  // the adapter the model has a device of its own on, or -1

    ~Impl() { close(); }
    void close() {
        for (auto& session : sessions) {
            if (session) ort().api->ReleaseSession(session);
            session = nullptr;
        }
        gpu = false;
        own = -1;
    }
    // Why the model's own device is gone, if it has one and it is.
    std::string lost() const {
#ifdef _WIN32
        if (own >= 0) return removedReason(ownDevice(own));
#endif
        return {};
    }
    void create(const std::filesystem::path& directory, const std::filesystem::path& library, bool useGpu, int adapter, int threads, bool ownDevice) {
        close();
        constexpr const char* files[] = {"ardy_history.onnx", "ardy_step.onnx", "ardy_decode.onnx"};
        std::string shared;  // why the device is not the model's own, when it was asked to be
        if (useGpu && ownDevice) {
            try {
                // The device is made with the first graph; one that cannot be
                // made fails here, before anything is on it.
                own = adapter;
                for (size_t i = 0; i < sessions.size(); ++i) sessions[i] = ort().session(directory / files[i], true, adapter, threads, library, true);
                gpu = true;
                status = "DirectML on a device of its own";
#ifdef _WIN32
                status += std::string(", from ") + iw::ownDevice(adapter).from;
#endif
                return;
            } catch (const Unavailable& error) {
                close();
                shared = error.what();
            } catch (const std::exception& error) {
                // The device was made and a graph would not go on it: the
                // shared device is not tried in its place.
                const std::string reason = lost();
                close();
                throw std::runtime_error(std::string(error.what()) + reason + " (on the model's own device)");
            }
        }
        for (size_t i = 0; i < sessions.size(); ++i) sessions[i] = ort().session(directory / files[i], useGpu, adapter, threads, library);
        gpu = useGpu;
        status = !useGpu ? "CPU" : ownDevice ? "DirectML on the shared device (none of its own: " + shared + ")" : "DirectML on the shared device";
    }
};

ArdyRuntime::ArdyRuntime() : impl_(std::make_unique<Impl>()) {}
ArdyRuntime::~ArdyRuntime() = default;
const std::string& ArdyRuntime::status() const { return impl_->status; }
bool ArdyRuntime::usesGpu() const { return impl_->gpu; }

bool ArdyRuntime::load(const std::filesystem::path& directory, const std::filesystem::path& library, bool gpu, int adapter,
                       bool allowCpuFallback, int cpuThreads, bool ownDevice) {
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
        impl_->create(directory, library, gpu, adapter, cpuThreads, ownDevice);
        return true;
    } catch (const std::exception& error) {
        const std::string cause = error.what();
        if (ort().api) impl_->close();
        if (gpu && allowCpuFallback && ort().api) {
            try {
                impl_->create(directory, library, false, adapter, cpuThreads, false);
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
        impl_->status = "generation failed: " + std::string(error.what()) + impl_->lost();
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
