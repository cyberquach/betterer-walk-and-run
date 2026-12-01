// How the body carries itself over the generated walk: a back that gives
// with each step, effort on slopes, a crouch for sneaking, and the pose to
// reach for something on the ground.
//
// Like the styling layer this only reads the pose it is given, and what it
// changes is never fed back to the model.
#pragma once
#include "iw/soma.h"

namespace iw {

struct PostureTuning {
    float lean = 0.0f;           // degrees the torso leans into a walk on level ground
    float shoulderTurn = 0.0f;   // degrees the shoulders turn against the pelvis with each step
    float shoulderTilt = 0.0f;   // degrees the shoulders dip toward the standing leg
    float slope = 1.0f;          // how strongly hills show: lean, bent knees, slower steps; 0 off
    float crouchDepth = 0.22f;   // metres the hips come down when sneaking
    float crouchLean = 26.0f;    // degrees the torso comes forward when sneaking
};

struct PostureInput {
    Vec2 velocity;      // of the hips over the ground
    float slope = 0;    // rise per metre along the way the body is moving: + uphill
    bool crouch = false;
};

// How much slower a step is taken on a slope, as a factor on walking speed.
float slopePace(float slope, float strength);

// Takes this share (0..1) of the forward and backward tip out of the pelvis
// and back, toward the plain upright of a stand: an arched or bowed back
// straightened. Feet stay where they are.
Pose straightened(const Pose& pose, float share);
// Brings the upper arms this share (0..1) of the way down to hanging by the sides.
Pose armsLowered(const Pose& pose, float share);

class Posture {
public:
    void reset() { *this = {}; }
    Pose apply(const Pose& pose, const PostureInput& input, float dt, const PostureTuning& tuning);
    // For the status page: degrees of lean applied, metres the hips were lowered, slope followed.
    float lastLean() const { return lean_; }
    float lastLower() const { return lower_; }
    float slope() const { return slope_; }
    float crouch() const { return crouch_; }

private:
    bool started_ = false;
    float slope_ = 0, crouch_ = 0, moving_ = 0, weight_ = 0, stride_ = 0;
    float lean_ = 0, lower_ = 0;
};

// Moves the hand of one arm to `hand` by turning upper arm and forearm; the
// elbow points down and back. side: 0 left, 1 right.
void solveArm(Pose* pose, int side, Vec3 hand);

// The pose of reaching for `object` from where `standing` stands: knees bent,
// torso down, one hand on it. `object` is in the same space as the pose, its
// height measured from the floor the feet are on. `hand` receives the side used.
Pose reachPose(const Pose& standing, Vec3 object, int* hand);

}  // namespace iw
