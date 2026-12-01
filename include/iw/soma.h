// The SOMA skeleton the MotionBricks model works on: 30 joints, 30 Hz.
// Model space: metres, Y up, +Z forward at heading 0, +X to the character's left.
#pragma once
#include <array>

#include "iw/math.h"

namespace iw {

inline constexpr int kJoints = 30;
inline constexpr float kFps = 30.0f;
inline constexpr float kDt = 1.0f / kFps;

enum Joint : int {
    kHips, kSpine1, kSpine2, kChest, kNeck1, kNeck2, kHead, kJaw, kLeftEye, kRightEye,
    kLeftShoulder, kLeftArm, kLeftForeArm, kLeftHand, kLeftThumbEnd, kLeftMiddleEnd,
    kRightShoulder, kRightArm, kRightForeArm, kRightHand, kRightThumbEnd, kRightMiddleEnd,
    kLeftLeg, kLeftShin, kLeftFoot, kLeftToe, kRightLeg, kRightShin, kRightFoot, kRightToe,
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

Positions positionsOf(const Pose& pose);
// Heading of the hip line; 0 faces +Z.
float headingOf(const Positions& positions);
float headingOf(const Pose& pose);
// The generated standing pose, facing +Z over the origin.
const Pose& standPose();
// Height of a planted ankle joint above the floor.
inline constexpr float kPlantedAnkle = 0.065f;

// Turned by `yaw` about the vertical through its own hips, hips moved over `ground`.
Pose placed(const Pose& pose, float yaw, Vec2 ground);
Pose translated(const Pose& pose, Vec2 by);
Pose blend(const Pose& a, const Pose& b, float t);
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
