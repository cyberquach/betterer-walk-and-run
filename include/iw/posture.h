// How the body carries itself over the generated walk: a back that gives
// with each step, effort on slopes, and a crouch for sneaking. Also a pose
// bent down to the ground with one hand out, which the tests start a walk from.
//
// This only reads the pose it is given, and what it
// changes is never fed back to the model.
#pragma once
#include "iw/skeleton.h"

namespace iw {

struct PostureTuning {
    float lean = 0.0f;           // degrees the torso leans into a walk on level ground
    float shoulderTurn = 0.0f;   // degrees the shoulders turn against the pelvis with each step
    float shoulderTilt = 0.0f;  // degrees the shoulders dip toward the standing leg
    float slope = 0.0f;          // how strongly hills show: lean, bent knees, slower steps; 0 off
    float crouchDepth = 0.22f;   // metres the hips come down when sneaking
    float crouchLean = 26.0f;    // degrees the torso comes forward when sneaking
    // How bent the elbows are carried, as a share of the bend the model
    // gives them: 1 leaves its arms alone, 0 hangs them as straight as they
    // are in a stand. One for running, one for sneaking by the crouched clips.
    float runArms = 1.0f, sneakArms = 1.0f;
    // Metres each foot is carried out from the midline. The model's feet
    // pass close; on a body with any thigh to it the legs then pass through
    // each other.
    float legsApart = 0.0f;
};

struct PostureInput {
    Vec2 velocity;      // of the hips over the ground
    float slope = 0;    // rise per metre along the way the body is moving: + uphill
    bool crouch = false;
    bool crouched = false;  // generated crouched already: nothing to lower, but the arms are a sneak's
};

// How much slower a step is taken on a slope, as a factor on walking speed.
float slopePace(float slope, float strength);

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
    float lean_ = 0, lower_ = 0, arms_ = 1;
    std::array<float, 2> apart_{};
    std::array<Vec3, 2> lastAnkle_{};
};

// Scales how far each elbow is bent from where it is in a stand; the hand
// follows the forearm. 1 changes nothing.
void bendElbows(Pose* pose, float share);

// Moves the hand of one arm to `hand` by turning upper arm and forearm; the
// elbow points down and back. side: 0 left, 1 right.
void solveArm(Pose* pose, int side, Vec3 hand);

// The pose of reaching for `object` from where `standing` stands: knees bent,
// torso down, one hand on it. `object` is in the same space as the pose, its
// height measured from the floor the feet are on. `hand` receives the side used.
Pose reachPose(const Pose& standing, Vec3 object, int* hand);

}  // namespace iw
