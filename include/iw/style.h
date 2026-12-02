// A feminine cast laid over the generated walk.
//
// The model walks like its training data: feet a hip-width apart, pelvis
// nearly level. This layer narrows the track the feet walk on, lets the
// pelvis sway and turn with each step while the chest stays quiet above it,
// and brings the arms in. It only reads the pose it is given and a little
// smoothed state, and what it changes is never fed back to the model.
#pragma once
#include "iw/skeleton.h"

namespace iw {

struct StyleTuning {
    float amount = 0.0f;       // 0 leaves the model's walk as it is
    float trackWalk = 0.045f;  // metres each foot moves toward the midline while walking
    float trackStand = 0.07f;  // and while standing
    float hipDrop = 2.5f;      // degrees the pelvis drops on the swinging side
    float hipTurn = 5.0f;      // degrees the pelvis turns into each step
    float hipShift = 0.012f;   // metres the pelvis moves over the standing foot
    float hipLower = 0.012f;   // metres the hips ride lower, so the standing leg is never stretched straight
    float chestCounter = 0.2f; // how much of the pelvis movement the chest undoes
    float armsIn = 4.0f;       // degrees the arms come toward the body
};

class Stylist {
public:
    void reset() { *this = {}; }
    // `velocity` is the hips' ground velocity; `dt` the time since the last call.
    Pose apply(const Pose& pose, Vec2 velocity, float dt, const StyleTuning& tuning);

    // What the last call did, for the status page.
    float lastDrop() const { return drop_; }
    float lastTurn() const { return turn_; }
    float ankleGap() const { return gap_; }

private:
    bool started_ = false;
    std::array<float, 2> inward_{};   // per foot, metres
    std::array<Vec3, 2> lastAnkle_{};
    float weight_ = 0, stride_ = 0, sideways_ = 0;
    float drop_ = 0, turn_ = 0, gap_ = 0;
};

}  // namespace iw
