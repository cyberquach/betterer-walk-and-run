#include "iw/worker.h"

#include <chrono>
#include <format>

namespace iw {
namespace {
float since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace

Worker::Worker(Options options, Done done, Log log)
    : options_(std::move(options)), done_(std::move(done)), log_(std::move(log)), thread_([this] { run(); }) {}

Worker::~Worker() {
    stop_ = true;
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void Worker::submit(const Request& request) {
    {
        // An unanswered older request is stale: its walker has moved on.
        std::lock_guard lock(mutex_);
        waiting_ = request;
    }
    wake_.notify_one();
}

void Worker::run() {
    std::vector<float> motions;
    int tokens = 0;
    const auto loading = std::chrono::steady_clock::now();
    if (!runtime_.load(options_.model, options_.library, options_.gpu, options_.adapter, options_.allowCpu,
                       options_.cpuThreads)) {
        log_(loadStatus_ = runtime_.status());
        failed_ = true;
    } else {
        // The first run pays for memory and, on a GPU, for compiling the
        // graph; do it now on a standing pose rather than on the first step.
        Tensors tensors;
        Alignment alignment;
        const std::array<Pose, 4> stand{standPose(), standPose(), standPose(), standPose()};
        encode(stand.data(), stand.data(), 4, false, 8, 14, &tensors, &alignment);
        auto start = std::chrono::steady_clock::now();
        const bool first = runtime_.generate(tensors, &motions, &tokens);
        warmupMs_ = since(start);
        start = std::chrono::steady_clock::now();
        if (first && runtime_.generate(tensors, &motions, &tokens)) {
            lastMs_ = averageMs_ = since(start);
            gpu_ = runtime_.usesGpu();
            loadSeconds_ = since(loading) / 1000.0f;
            loadStatus_ = runtime_.status();
            log_(std::format("model ready on {} after {:.1f} s; first run {:.0f} ms, then {:.1f} ms", loadStatus_,
                             loadSeconds_.load(), warmupMs_.load(), lastMs_.load()));
            ready_ = true;
        } else {
            log_(loadStatus_ = runtime_.status());
            failed_ = true;
        }
    }
    int consecutiveFailures = 0;
    for (;;) {
        std::optional<Request> request;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [this] { return stop_ || waiting_; });
            if (stop_) return;
            request = std::move(waiting_);
            waiting_.reset();
        }
        if (!ready_) {
            done_(*request, nullptr, 0);
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        const bool ok = runtime_.generate(request->tensors, &motions, &tokens);
        lastMs_ = since(start);
        averageMs_ = averageMs_ + (lastMs_ - averageMs_) * 0.1f;
        if (ok) {
            consecutiveFailures = 0;
            ++generated_;
        } else {
            ++failures_;
            if (consecutiveFailures++ == 0) log_(runtime_.status());  // only the first of a run
        }
        done_(*request, ok ? motions.data() : nullptr, tokens);
    }
}

}  // namespace iw
