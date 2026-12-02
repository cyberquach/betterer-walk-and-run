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
        bool ownDevice = true;  // on the GPU, a graphics device of the model's own (iw/runtime.h)
        int adapter = 0, cpuThreads = 4;
        // Each kind's clip (iw/anchors.h) is generated here while nothing
        // else is asked, into `anchors`, and kept in `anchorCache`.
        AnchorBank* anchors = nullptr;
        std::filesystem::path anchorCache;
        // Clips are made only while keepBaking() is being called, and with a
        // breath between generations: the graphics card is the game's first.
        bool bakeWhenTold = false;
    };
    // Runs on the worker thread; `features` ([80][330]) is null when generation failed.
    using Done = std::function<void(const Request&, const float* features)>;
    using Log = std::function<void(const std::string&)>;
    // `bank` gives each request the embedding of its kind's sentence; it outlives the worker.
    Worker(Options options, const PromptBank* bank, Done done, Log log);
    ~Worker();
    void submit(const Request& request);
    // The speeds the clips are generated at; a clip made at another is made again.
    void setGaits(const Tuning& walking, float runSpeed, float sneakSpeed, float sneakRunSpeed);
    // Says the game is playing steadily and has the time to spare for a clip
    // to be made. Good for half a second; see Options::bakeWhenTold.
    void keepBaking();
    // Clips made or read so far, and the kind being made now, if any.
    int anchorsMade() const { return anchorsMade_; }
    int anchorBaking() const { return anchorBaking_; }
    // The clips being made: how many were wanted when the making began, how
    // many of those are still to come (the one under way among them), and
    // how far through that one is, 0..1.
    int anchorBatch() const { return anchorBatch_; }
    int anchorsLeft() const { return anchorsLeft_; }
    float anchorProgress() const { return anchorProgress_; }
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
    bool serve(std::vector<float>* features);
    bool bakeNext(std::vector<float>* features);
    bool mayBake() const;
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
    Tuning walking_;
    float runSpeed_ = 3.0f, sneakSpeed_ = 1.3f, sneakRunSpeed_ = 2.6f;
    bool gaits_ = false;
    std::array<std::string, kKinds> anchorFiles_;  // what each kind's clip was made for, or failed for
    std::array<float, kKinds> anchorSpeeds_{};
    int consecutiveFailures_ = 0;
    std::atomic<int> anchorsMade_{0}, anchorBaking_{-1}, anchorBatch_{0}, anchorsLeft_{0};
    std::atomic<float> anchorProgress_{0};
    std::atomic<std::int64_t> bakeTold_{-1000000};  // milliseconds on the steady clock
    std::atomic<bool> ready_{false}, failed_{false}, gpu_{false}, stop_{false};
    std::atomic<std::uint64_t> generated_{0}, failures_{0};
    std::atomic<float> lastMs_{0}, averageMs_{0}, warmupMs_{0}, loadSeconds_{0};
    std::thread thread_;
};

}  // namespace iw
