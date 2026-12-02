// The ARDY Core skeleton the model works on: 27 joints, 20 Hz.
// Model space: metres, Y up, +Z forward at heading 0, +X to the character's left.
#pragma once
#include <array>

#include "iw/math.h"

namespace iw {

inline constexpr int kJoints = 27;
inline constexpr float kFps = 20.0f;
inline constexpr float kDt = 1.0f / kFps;

// In the model's order: the right arm and leg come before the left.
enum Joint : int {
    kHips, kSpine1, kSpine2, kSpine3, kChest, kNeck, kHead,
    kRightShoulder, kRightArm, kRightForeArm, kRightHand, kRightHandEnd, kRightThumb,
    kLeftShoulder, kLeftArm, kLeftForeArm, kLeftHand, kLeftHandEnd, kLeftThumb,
    kRightLeg, kRightShin, kRightFoot, kRightToe, kLeftLeg, kLeftShin, kLeftFoot, kLeftToe,
};

int parentOf(int joint);
Vec3 offsetOf(int joint);

// A pose is the hip position and every joint's global rotation. Positions
// follow from the skeleton's fixed offsets.
struct Pose {
    Vec3 root;
    std::array<Quat, kJoints> rot{};
    Vec2 rootXZ() const { return {root.x, root.z}; }
};
using Positions = std::array<Vec3, kJoints>;
using Contacts = std::array<float, 4>;  // left heel, left toe, right heel, right toe

Positions positionsOf(const Pose& pose);
// Heading of the hip line; 0 faces +Z.
float headingOf(const Positions& positions);
float headingOf(const Pose& pose);
// The standing pose, facing +Z over the origin.
const Pose& standPose();
// Height of a planted ankle joint above the floor.
inline constexpr float kPlantedAnkle = 0.0716f;

// Turned by `yaw` about the vertical through its own hips, hips moved over `ground`.
Pose placed(const Pose& pose, float yaw, Vec2 ground);
Pose translated(const Pose& pose, Vec2 by);
// Turned about the origin and then moved.
Pose turned(const Pose& pose, float yaw, Vec2 to);
Pose blend(const Pose& a, const Pose& b, float t);
// The pose `t` of the way from `a` to `b`, on the smooth curve through four
// evenly spaced poses: through `a` and `b` themselves, and as fast at each as
// the poses either side of it say, so that one stretch runs on into the next
// without the change of pace a straight blend makes at every pose. This is
// how twenty poses a second are shown at sixty and more.
Pose spline(const Pose& before, const Pose& a, const Pose& b, const Pose& after, float t);
bool finite(const Pose& pose);

// Moves the ankle of one leg to `ankle` by turning thigh and shin; the knee
// keeps bending the way it does now and the foot keeps its global rotation.
// side: 0 left, 1 right.
void solveLeg(Pose* pose, int side, Vec3 ankle);
// Degrees the line from hips to neck is off vertical: a few in a walk, more when bent over.
float torsoTilt(const Positions& positions);
// Interior knee angle in degrees, 180 for a straight leg.
float kneeAngle(const Positions& positions, int side);

}  // namespace iw
