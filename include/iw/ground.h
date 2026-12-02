// Walking on ground that is not level. The model only knows a flat floor at
// height 0; this layer puts each foot on the ground actually under it.
#pragma once
#include <deque>

#include "iw/skeleton.h"

namespace iw {

// Ground height under each foot, in metres above the plane the character's
// capsule stands on. Index 0 left, 1 right.
struct FootHeights {
    float ankle[2] = {0, 0};
    float toe[2] = {0, 0};
};

// Where to measure: the ground points under the ankles and toes of `pose`.
struct FootPoints {
    Vec2 ankle[2], toe[2];
};
FootPoints footPoints(const Pose& pose);

class FootGround {
public:
    void reset() { *this = {}; }
    // Lifts or lowers each foot by the ground under it, tilts a planted foot
    // along the slope, lowers the hips so the lower leg still reaches, and
    // re-solves the legs. `strength` 0 leaves the pose alone.
    // `base` is the height of that capsule plane in the world, so a foot
    // stays on its ground while the capsule climbs or drops.
    Pose apply(const Pose& pose, const FootHeights& heights, float dt, float strength, float base = 0);

    float hipOffset() const { return hipsApplied_; }
    float footOffset(int side) const { return foot_[side] - base_; }
    float footPitch(int side) const { return pitch_[side]; }

private:
    bool started_ = false;
    float foot_[2] = {0, 0}, footRate_[2] = {0, 0};
    float pitch_[2] = {0, 0}, pitchRate_[2] = {0, 0};
    float base_ = 0;
    float hips_ = 0, hipsRate_ = 0, hipsApplied_ = 0;
};

// Estimates the slope of the ground from the heights the capsule passes
// over, for when the ground under each foot cannot be measured.
class GroundSlope {
public:
    void reset();
    // `at` and `height` in metres, every frame; `dt` since the last call.
    void add(Vec2 at, float height, float dt);
    // Rise per metre along x and z.
    Vec2 gradient() const { return gradient_; }
    FootHeights heights(const FootPoints& points, Vec2 capsule) const;

private:
    struct Sample {
        Vec2 at;
        float height;
    };
    std::deque<Sample> trail_;
    Vec2 target_, gradient_;
};

}  // namespace iw
