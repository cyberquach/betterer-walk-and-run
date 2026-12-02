#include "iw/style.h"

namespace iw {
namespace {
constexpr float kRadians = kPi / 180.0f;
}

Pose Stylist::apply(const Pose& input, Vec2 velocity, float dt, const StyleTuning& tuning) {
    const float amount = std::clamp(tuning.amount, 0.0f, 2.0f);
    if (amount <= 0) {
        started_ = false;
        return input;
    }
    Pose pose = input;
    const Positions before = positionsOf(input);
    const float heading = headingOf(before);
    const Vec3 forward{std::sin(heading), 0, std::cos(heading)};
    const Vec3 left{forward.z, 0, -forward.x};
    const Vec3 ankles[2] = {before[kLeftFoot], before[kRightFoot]};

    // Which leg carries the body, and which leads: both read off the feet, so
    // the sway follows whatever steps the model takes.
    const float weight = std::clamp((ankles[0].y - ankles[1].y) / 0.07f, -1.0f, 1.0f);  // +1: left foot in the air
    const float stride = std::clamp((ankles[0] - ankles[1]).dot(forward) / 0.5f, -1.0f, 1.0f);  // +1: left leads
    const float speed = velocity.length();
    const float sideways = speed > 0.05f ? std::fabs(velocity.dot({left.x, left.z})) / std::max(speed, 0.3f) : 0.0f;
    if (!started_) {
        weight_ = weight;
        stride_ = stride;
        sideways_ = sideways;
        lastAnkle_ = {ankles[0], ankles[1]};
        inward_ = {0, 0};
        started_ = true;
    }
    const float keep = decay(dt, 0.06f);
    weight_ = weight + (weight_ - weight) * keep;
    stride_ = stride + (stride_ - stride) * keep;
    sideways_ = sideways + (sideways_ - sideways) * decay(dt, 0.25f);

    // A narrower track. Each foot is carried toward the midline by a fixed
    // distance, which cannot make a planted foot slide; the distance itself
    // only changes while the foot is moving anyway. Side steps need the room
    // between the feet, so it closes up only when walking forward or back.
    const float moving = std::clamp(speed / 0.5f, 0.0f, 1.0f);
    const float track = amount * lerp(tuning.trackStand, tuning.trackWalk, moving) * (1.0f - std::clamp(sideways_ * 1.5f, 0.0f, 1.0f));
    for (int side = 0; side < 2; ++side) {
        Vec3 step = ankles[side] - lastAnkle_[side];
        step.y = 0;
        const float room = 0.6f * step.length();
        inward_[side] += std::clamp(track - inward_[side], -room, room);
        lastAnkle_[side] = ankles[side];
    }

    // The pelvis: drops on the side of the swinging leg, turns to carry that
    // hip forward, and moves over the standing foot.
    const float gait = std::clamp(speed / 0.4f, 0.0f, 1.0f) * (1.0f - 0.5f * std::clamp(sideways_ * 1.5f, 0.0f, 1.0f));
    drop_ = amount * tuning.hipDrop * weight_ * gait;
    turn_ = amount * tuning.hipTurn * stride_ * gait;
    const Quat sway = Quat::axisAngle({0, 1, 0}, -turn_ * kRadians) * Quat::axisAngle(forward, -drop_ * kRadians);
    const Vec3 hipCentre = (before[kLeftLeg] + before[kRightLeg]) * 0.5f;
    const Vec3 shifted = hipCentre - left * (amount * tuning.hipShift * weight_ * gait) - Vec3{0, amount * tuning.hipLower, 0};
    // Turn the pelvis about the point between the hip joints.
    pose.rot[kHips] = (sway * input.rot[kHips]).normalized();
    pose.root = shifted + sway.rotate(input.root - hipCentre);
    for (int j : {kLeftLeg, kLeftShin, kRightLeg, kRightShin}) pose.rot[j] = (sway * input.rot[j]).normalized();
    // The spine gives the movement back, so the chest and head stay level.
    const float counter = std::clamp(tuning.chestCounter, 0.0f, 1.0f);
    const Vec3 swayVector = toRotVec(sway);
    pose.rot[kSpine1] = (fromRotVec(swayVector * (1 - 0.3f * counter)) * input.rot[kSpine1]).normalized();
    pose.rot[kSpine2] = (fromRotVec(swayVector * (1 - 0.55f * counter)) * input.rot[kSpine2]).normalized();
    pose.rot[kSpine3] = (fromRotVec(swayVector * (1 - 0.8f * counter)) * input.rot[kSpine3]).normalized();
    const Quat chest = fromRotVec(swayVector * (1 - counter));
    for (int j = kChest; j <= kLeftThumb; ++j) pose.rot[j] = (chest * input.rot[j]).normalized();

    // Arms a little closer to the body.
    const float in = amount * tuning.armsIn * kRadians;
    for (int side = 0; side < 2; ++side) {
        const Quat close = Quat::axisAngle(forward, side ? in : -in);
        const int arm = side ? kRightArm : kLeftArm;
        for (int j = arm; j <= arm + 4; ++j) pose.rot[j] = (close * pose.rot[j]).normalized();
    }

    // Feet back where they were, less the narrowing.
    for (int side = 0; side < 2; ++side) solveLeg(&pose, side, ankles[side] + left * (side ? inward_[side] : -inward_[side]));
    const Positions after = positionsOf(pose);
    gap_ = std::fabs((after[kLeftFoot] - after[kRightFoot]).dot(left));
    return pose;
}

}  // namespace iw
