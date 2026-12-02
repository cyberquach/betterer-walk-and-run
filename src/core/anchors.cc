#include "iw/anchors.h"

#include <cstring>
#include <fstream>

#include "iw/controller.h"

namespace iw {
namespace {
struct Spec {
    Vec2 move;
    bool crouched = false, run = false;
};

bool specOf(Kind kind, Spec* spec) {
    switch (kind) {
    case Kind::Stand: *spec = {{0, 0}, false, false}; return true;
    case Kind::Walk: *spec = {{0, 1}, false, false}; return true;
    case Kind::WalkBack: *spec = {{0, -1}, false, false}; return true;
    case Kind::WalkLeft: *spec = {{-1, 0}, false, false}; return true;
    case Kind::WalkRight: *spec = {{1, 0}, false, false}; return true;
    case Kind::Run: *spec = {{0, 1}, false, true}; return true;
    case Kind::RunBack: *spec = {{0, -1}, false, true}; return true;
    case Kind::RunLeft: *spec = {{-1, 0}, false, true}; return true;
    case Kind::RunRight: *spec = {{1, 0}, false, true}; return true;
    case Kind::SneakStand: *spec = {{0, 0}, true, false}; return true;
    case Kind::Sneak: *spec = {{0, 1}, true, false}; return true;
    case Kind::SneakBack: *spec = {{0, -1}, true, false}; return true;
    case Kind::SneakLeft: *spec = {{-1, 0}, true, false}; return true;
    case Kind::SneakRight: *spec = {{1, 0}, true, false}; return true;
    default: return false;
    }
}
constexpr double kStandBefore = 2.4;   // seconds of standing the walker is started from
constexpr double kSettle = 3.5;        // seconds of the movement left out: getting into it
constexpr double kKept = 5.5;          // seconds kept
}  // namespace

bool Anchor::save(const std::filesystem::path& path) const {
    if (poses.empty()) return false;
    std::error_code ignored;
    std::filesystem::create_directories(path.parent_path(), ignored);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    const std::int32_t count = static_cast<std::int32_t>(poses.size());
    file.write("IWA1", 4).write(reinterpret_cast<const char*>(&count), 4).write(reinterpret_cast<const char*>(&speed), 4);
    for (const Pose& pose : poses) {
        float v[3 + kJoints * 4] = {pose.root.x, pose.root.y, pose.root.z};
        for (int j = 0; j < kJoints; ++j) {
            const Quat& q = pose.rot[j];
            v[3 + j * 4] = q.w, v[4 + j * 4] = q.x, v[5 + j * 4] = q.y, v[6 + j * 4] = q.z;
        }
        file.write(reinterpret_cast<const char*>(v), sizeof v);
    }
    return static_cast<bool>(file);
}

bool Anchor::load(const std::filesystem::path& path) {
    poses.clear();
    std::ifstream file(path, std::ios::binary);
    char magic[4] = {};
    std::int32_t count = 0;
    if (!file || !file.read(magic, 4).read(reinterpret_cast<char*>(&count), 4).read(reinterpret_cast<char*>(&speed), 4)) return false;
    if (std::memcmp(magic, "IWA1", 4) != 0 || count < 1 || count > 2000) return false;
    poses.resize(static_cast<size_t>(count));
    for (Pose& pose : poses) {
        float v[3 + kJoints * 4];
        if (!file.read(reinterpret_cast<char*>(v), sizeof v)) return poses.clear(), false;
        pose.root = {v[0], v[1], v[2]};
        for (int j = 0; j < kJoints; ++j) pose.rot[j] = Quat{v[3 + j * 4], v[4 + j * 4], v[5 + j * 4], v[6 + j * 4]}.normalized();
    }
    return true;
}

std::shared_ptr<const Anchor> AnchorBank::get(Kind kind) const {
    std::lock_guard lock(mutex_);
    return anchors_[static_cast<size_t>(kind)];
}

void AnchorBank::set(Kind kind, Anchor anchor) {
    auto shared = std::make_shared<const Anchor>(std::move(anchor));
    std::lock_guard lock(mutex_);
    anchors_[static_cast<size_t>(kind)] = std::move(shared);
}

void AnchorBank::drop(Kind kind) {
    std::lock_guard lock(mutex_);
    anchors_[static_cast<size_t>(kind)].reset();
}

int AnchorBank::count() const {
    std::lock_guard lock(mutex_);
    int n = 0;
    for (const auto& anchor : anchors_) n += anchor != nullptr;
    return n;
}

bool anchored(Kind kind) {
    Spec spec;
    return specOf(kind, &spec);
}

std::string anchorFile(Kind kind, const std::string& sentence) {
    return sha256(std::string(kindInfo(kind).key) + "|" + tidyPrompt(sentence)) + ".anchor";
}

Tuning runTuning(const Tuning& walking, float runSpeed) {
    Tuning tuning = walking;
    tuning.forwardSpeed = runSpeed;
    tuning.backSpeed = runSpeed * 0.6f;
    tuning.strafeSpeed = runSpeed * 0.75f;
    return tuning;
}

Tuning sneakTuning(const Tuning& walking, float sneakSpeed) {
    Tuning tuning = walking;
    const float share = sneakSpeed / std::max(walking.forwardSpeed, 0.1f);
    tuning.forwardSpeed = sneakSpeed;
    tuning.backSpeed *= share;
    tuning.strafeSpeed *= share;
    return tuning;
}

Tuning anchorTuning(Kind kind, const Gaits& gaits) {
    Spec spec;
    Tuning tuning = *gaits.walking;
    if (!specOf(kind, &spec)) return tuning;
    if (spec.crouched) return spec.run ? runTuning(tuning, gaits.sneakRunSpeed) : sneakTuning(tuning, gaits.sneakSpeed);
    if (spec.run) tuning = runTuning(tuning, gaits.runSpeed);
    return tuning;
}

float anchorSpeed(Kind kind, const Gaits& gaits) {
    Spec spec;
    if (!specOf(kind, &spec)) return 0;
    const Tuning tuning = anchorTuning(kind, gaits);
    return std::fabs(spec.move.x) * tuning.strafeSpeed + (spec.move.z > 0 ? tuning.forwardSpeed : spec.move.z < 0 ? tuning.backSpeed : 0.0f);
}

bool bakeAnchor(Kind kind, const Gaits& gaits, const Generate& generate, Anchor* out, const std::function<void(float)>& progress) {
    Spec spec;
    if (!specOf(kind, &spec)) return false;
    Walker walker;
    walker.tuning = anchorTuning(kind, gaits);
    Input input;
    input.move = spec.move;
    input.crouched = spec.crouched;
    input.fast = spec.run;
    input.active = input.always = true;
    const bool stand = spec.move.length() < 0.1f;
    const double length = stand ? 4.0 : kSettle + kKept;
    out->poses.clear();
    out->speed = anchorSpeed(kind, gaits);
    Request request;
    std::vector<float> features;
    double owned = -1;
    for (double now = 0; owned < 0 || now < owned + length; now += kDt) {
        if (now > kStandBefore + 10) return false;  // never taken over
        if (!walker.owning()) walker.observeNative(now, standPose());
        walker.setInput(now < kStandBefore ? Input{} : input);
        walker.update(now);
        if (walker.makeRequest(now, &request)) {
            // Until the walker has the body, where that will be is a guess.
            if (progress) progress(static_cast<float>(std::clamp(now / ((owned < 0 ? kStandBefore + 0.5 : owned) + length), 0.0, 1.0)));
            if (!generate(request, &features)) return false;
            walker.deliver(request, features.data(), now);
        }
        if (!walker.owning()) {
            if (owned >= 0) return false;  // an unusable generation
            continue;
        }
        if (owned < 0) owned = now;
        if (stand || now < owned + kSettle) continue;
        Pose pose = walker.sample(now);
        pose.root.x = pose.root.z = 0;
        out->poses.push_back(pose);
    }
    if (stand) {
        Pose pose = walker.sample(owned + length - kDt);
        pose.root.x = pose.root.z = 0;
        out->poses.assign(1, pose);
    }
    return !out->poses.empty();
}

}  // namespace iw
