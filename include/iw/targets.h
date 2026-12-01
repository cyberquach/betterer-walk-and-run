// The poses the model is steered toward.
//
// NVIDIA's Scene Preview never leaves the body to the model: for each gait it
// gives four whole poses, a tenth of a second out of one of its own clips,
// blended by the speed wanted, and only moves their hips to where the body
// should be. The model was trained on those clips, so it arrives walking the
// way they walk, arms included. This is the same thing: the poses are read
// from a file baked by tools/make_targets.py.
#pragma once
#include <filesystem>
#include <string>

#include "iw/model.h"

namespace iw {

struct TargetTuning {
    // The speeds at which the walk, jog and run poses are asked for whole;
    // between them, and below the walk down to standing, they are blended.
    // The demo walks at 2.3 m/s and so has its walk pose there; this walks at
    // the pace the walk clip itself was recorded at.
    float walkAt = 1.3f, jogAt = 2.6f, runAt = 4.5f;
    float aheadWithin = 0.6f;  // travel no further aside than this share of ahead counts as ahead
    float asideAt = 3.0f;      // the speed the sideways and backward poses are whole at
    float asideFrom = 1.8f;    // and the speed from which they are used at all
    float crouchAt = 1.4f;     // and the crouched ones: the pace they were recorded at
};

class TargetBank {
public:
    enum Id {
        kStand, kWalk, kJog, kRun, kIdle, kForward, kBackward, kLeft, kRight,
        kCrouch, kCrouchForward, kCrouchBackward, kCrouchLeft, kCrouchRight, kCount
    };
    using Four = std::array<Pose, kTargets>;

    bool load(const std::filesystem::path& path, std::string* error = nullptr);
    bool loaded() const { return loaded_; }
    // The four poses for moving at `velocity` (x to the body's left, z the way
    // it faces, metres per second), facing +Z with the first over the origin
    // and the rest as far on as that speed takes them. False where there is
    // no clip fit for that movement and the body is better left to the model.
    bool poses(Vec2 velocity, bool crouched, const TargetTuning& tuning, Four* out) const;

private:
    Four entries_[kCount];
    bool loaded_ = false;
};

// Turned to face `facing` and moved so the first pose stands on `ground`.
TargetBank::Four placedTargets(const TargetBank::Four& poses, float facing, Vec2 ground);

}  // namespace iw
