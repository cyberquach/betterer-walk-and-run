// Inference thread: loads the model off the game's threads and answers one
// request at a time. A request that arrives while another is waiting replaces it.
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

#include "iw/controller.h"
#include "iw/runtime.h"

namespace iw {

class Worker {
public:
    struct Options {
        std::filesystem::path directory, library;  // the ARDY graphs; the onnxruntime library
        bool gpu = true, allowCpu = true;
        int adapter = 0, cpuThreads = 4;
    };
    // Runs on the worker thread; `features` ([80][330]) is null when generation failed.
    using Done = std::function<void(const Request&, const float* features)>;
    using Log = std::function<void(const std::string&)>;
    // `bank` gives each request the embedding of its kind's sentence; it outlives the worker.
    Worker(Options options, const PromptBank* bank, Done done, Log log);
    ~Worker();
    void submit(const Request& request);
    bool ready() const { return ready_; }
    bool failed() const { return failed_; }
    bool usesGpu() const { return gpu_; }
    std::uint64_t generated() const { return generated_; }
    std::uint64_t failures() const { return failures_; }
    float lastMs() const { return lastMs_; }
    float averageMs() const { return averageMs_; }
    float warmupMs() const { return warmupMs_; }
    float loadSeconds() const { return loadSeconds_; }
    // What loading ended with; empty until ready() or failed().
    std::string loadStatus() const { return ready_ || failed_ ? loadStatus_ : std::string(); }

private:
    void run();
    bool generate(const Request& request, std::vector<float>* features);
    Options options_;
    const PromptBank* bank_;
    Done done_;
    Log log_;
    ArdyRuntime runtime_;
    ArdyInput input_;
    std::string loadStatus_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::optional<Request> waiting_;
    std::atomic<bool> ready_{false}, failed_{false}, gpu_{false}, stop_{false};
    std::atomic<std::uint64_t> generated_{0}, failures_{0};
    std::atomic<float> lastMs_{0}, averageMs_{0}, warmupMs_{0}, loadSeconds_{0};
    std::thread thread_;
};

}  // namespace iw
