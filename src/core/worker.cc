#include "iw/worker.h"

#include <chrono>
#include <format>
#include <random>

namespace iw {
namespace {
std::int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
float since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace

Worker::Worker(Options options, const PromptBank* bank, Done done, Log log)
    : options_(std::move(options)), bank_(bank), done_(std::move(done)), log_(std::move(log)), thread_([this] { run(); }) {}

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

void Worker::setGaits(const Tuning& walking, float runSpeed, float sneakSpeed, float sneakRunSpeed) {
    std::lock_guard lock(mutex_);
    walking_ = walking;
    runSpeed_ = runSpeed;
    sneakSpeed_ = sneakSpeed;
    sneakRunSpeed_ = sneakRunSpeed;
    gaits_ = true;
}

void Worker::keepBaking() { bakeTold_ = nowMs(); }

bool Worker::mayBake() const { return !options_.bakeWhenTold || nowMs() - bakeTold_ < 500; }

// Answers the request that is waiting, if one is.
bool Worker::serve(std::vector<float>* features) {
    std::optional<Request> request;
    {
        std::lock_guard lock(mutex_);
        request = std::move(waiting_);
        waiting_.reset();
    }
    if (!request) return false;
    if (!ready_) {
        done_(*request, nullptr);
        return true;
    }
    const auto start = std::chrono::steady_clock::now();
    const bool ok = generate(*request, features);
    lastMs_ = since(start);
    averageMs_ = averageMs_ + (lastMs_ - averageMs_) * 0.1f;
    if (ok) {
        consecutiveFailures_ = 0;
        ++generated_;
    } else {
        ++failures_;
        if (consecutiveFailures_++ == 0) log_(runtime_.status());  // only the first of a run
    }
    done_(*request, ok ? features->data() : nullptr);
    return true;
}

// Makes one clip that is missing, or made for another sentence or speed.
// The walk, the stand and the run first. False when there is nothing to make.
bool Worker::bakeNext(std::vector<float>* features) {
    if (!options_.anchors || !bank_ || !mayBake()) return false;
    Tuning walking;
    Gaits gaits;
    {
        std::lock_guard lock(mutex_);
        if (!gaits_) return false;
        walking = walking_;
        gaits = {&walking, runSpeed_, sneakSpeed_, sneakRunSpeed_};
    }
    static constexpr Kind kFirst[] = {Kind::Walk, Kind::Stand, Kind::Run};
    // How many there are to make, for whoever is watching.
    int left = 0;
    for (int k = 0; k < kKinds; ++k) {
        const Kind kind = static_cast<Kind>(k);
        if (!anchored(kind) || bank_->state(kind) != PromptBank::State::Ready) continue;
        const float speed = anchorSpeed(kind, gaits);
        const size_t i = static_cast<size_t>(k);
        left += !(anchorFiles_[i] == anchorFile(kind, bank_->text(kind)) && std::fabs(anchorSpeeds_[i] - speed) <= 0.1f * std::max(speed, 0.5f));
    }
    anchorsLeft_ = left;
    anchorBatch_ = left ? std::max(anchorBatch_.load(), left) : 0;
    for (int i = 0; i < kKinds + 3; ++i) {
        const Kind kind = i < 3 ? kFirst[i] : static_cast<Kind>(i - 3);
        const size_t k = static_cast<size_t>(kind);
        // Only under the kind's own sentence: one still to be encoded waits.
        if (!anchored(kind) || bank_->state(kind) != PromptBank::State::Ready) continue;
        const std::string file = anchorFile(kind, bank_->text(kind));
        const float speed = anchorSpeed(kind, gaits);
        auto near = [&](float other) { return std::fabs(other - speed) <= 0.1f * std::max(speed, 0.5f); };
        if (anchorFiles_[k] == file && near(anchorSpeeds_[k])) continue;
        anchorFiles_[k] = file;
        anchorSpeeds_[k] = speed;
        Anchor anchor;
        const std::filesystem::path path = options_.anchorCache.empty() ? std::filesystem::path() : options_.anchorCache / file;
        if (!path.empty() && anchor.load(path) && near(anchor.speed)) {
            options_.anchors->set(kind, std::move(anchor));
            ++anchorsMade_;
            return true;
        }
        anchorProgress_ = 0;
        anchorBaking_ = static_cast<int>(k);
        const auto start = std::chrono::steady_clock::now();
        // The game is answered first, between any two generations of the clip.
        const bool ok = bakeAnchor(kind, gaits, [&](const Request& request, std::vector<float>* out) {
            while (serve(features)) {}
            if (options_.bakeWhenTold) {
                // Never back to back, and not at all while the game is loading or paused.
                do {
                    std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    while (serve(features)) {}
                } while (!stop_ && !mayBake());
            }
            return !stop_ && generate(request, out);
        }, &anchor, [this](float done) { anchorProgress_ = done; });
        anchorBaking_ = -1;
        anchorProgress_ = 0;
        anchorsLeft_ = std::max(left - 1, 0);
        if (stop_) return false;
        if (!ok) {
            log_(std::format("no clip could be generated for {}: its movement is not held to one", kindInfo(kind).key));
            return true;
        }
        log_(std::format("clip for {} generated in {:.1f} s: {} poses at {:.2f} m/s", kindInfo(kind).key, since(start) / 1000.0f, anchor.poses.size(), anchor.speed));
        if (!path.empty()) anchor.save(path);
        options_.anchors->set(kind, std::move(anchor));
        ++anchorsMade_;
        return true;
    }
    return false;
}

bool Worker::generate(const Request& request, std::vector<float>* features) {
    static thread_local std::mt19937 random{std::random_device{}()};
    std::normal_distribution<float> normal;
    input_.history = request.history;
    input_.heading = request.heading;
    input_.constraints = request.constraints.mask;
    input_.observed = request.constraints.observed;
    input_.textGuidance = request.textGuidance;
    input_.constraintGuidance = request.constraintGuidance;
    input_.text.assign(kTextWidth, 0.0f);
    // Without any sentence at all the model is steered by the constraints alone.
    if (!bank_ || !bank_->embedding(request.kind, input_.text.data())) input_.textGuidance = 0;
    input_.noise.resize(kNoiseValues);
    for (float& value : input_.noise) value = normal(random);
    return runtime_.generate(input_, features);
}

void Worker::run() {
    std::vector<float> features;
    const auto loading = std::chrono::steady_clock::now();
    if (!runtime_.load(options_.directory, options_.library, options_.gpu, options_.adapter, options_.allowCpu, options_.cpuThreads, options_.ownDevice)) {
        log_(loadStatus_ = runtime_.status());
        failed_ = true;
    } else {
        // The first run pays for memory and, on a GPU, for compiling the
        // graphs; do it now on a standing pose rather than on the first step.
        Request warm;
        std::array<Pose, kHistory> stand;
        stand.fill(standPose());
        warm.history.resize(static_cast<size_t>(kHistory) * kFeatures);
        encodeHistory(stand.data(), {}, warm.history.data(), &warm.heading);
        warm.constraints.clear({});
        warm.textGuidance = 3.5f;
        warm.constraintGuidance = 1.5f;
        auto start = std::chrono::steady_clock::now();
        const bool first = generate(warm, &features);
        warmupMs_ = since(start);
        start = std::chrono::steady_clock::now();
        if (first && generate(warm, &features)) {
            lastMs_ = averageMs_ = since(start);
            gpu_ = runtime_.usesGpu();
            loadSeconds_ = since(loading) / 1000.0f;
            loadStatus_ = runtime_.status();
            log_(std::format("ARDY ready on {} after {:.1f} s; first run {:.0f} ms, then {:.0f} ms", loadStatus_, loadSeconds_.load(),
                             warmupMs_.load(), lastMs_.load()));
            ready_ = true;
        } else {
            log_(loadStatus_ = runtime_.status());
            failed_ = true;
        }
    }
    bool clips = true;  // something may be left to make
    for (;;) {
        {
            std::unique_lock lock(mutex_);
            // With clips to make the wait is short: sentences and speeds change.
            if (clips) wake_.wait_for(lock, std::chrono::milliseconds(20), [this] { return stop_ || waiting_; });
            else wake_.wait_for(lock, std::chrono::seconds(2), [this] { return stop_ || waiting_; });
            if (stop_) return;
        }
        if (serve(&features)) continue;
        clips = ready_ && bakeNext(&features);
        if (stop_) return;
    }
}

}  // namespace iw
