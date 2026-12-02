#include "iw/ground.h"

namespace iw {
namespace {
constexpr float kSpacing = 0.05f;    // metres between trail samples
constexpr float kBaseline = 0.7f;    // metres of travel the slope is measured over
constexpr float kSteepest = 0.7f;    // rise per metre; steeper is a ledge, not a slope
constexpr float kSmoothing = 0.25f;  // seconds
constexpr float kReach = 0.45f;      // metres a foot is moved at most
constexpr float kMaxPitch = 0.5f;    // radians a planted foot tilts at most
}  // namespace

FootPoints footPoints(const Pose& pose) {
    const Positions p = positionsOf(pose);
    FootPoints points;
    for (int side = 0; side < 2; ++side) {
        const int foot = side ? kRightFoot : kLeftFoot;
        points.ankle[side] = {p[foot].x, p[foot].z};
        points.toe[side] = {p[foot + 1].x, p[foot + 1].z};
    }
    return points;
}

Pose FootGround::apply(const Pose& input, const FootHeights& heights, float dt, float strength, float base) {
    strength = std::clamp(strength, 0.0f, 1.5f);
    base_ = base;
    if (strength <= 0) {
        started_ = false;
        return input;
    }
    const Positions before = positionsOf(input);
    const float heading = headingOf(before);
    const Vec3 left{std::cos(heading), 0, -std::sin(heading)};
    float wanted[2], tilt[2], weight[2];
    for (int side = 0; side < 2; ++side) {
        const int foot = side ? kRightFoot : kLeftFoot;
        const float ankle = std::clamp(heights.ankle[side] * strength, -kReach, kReach);
        const float toe = std::clamp(heights.toe[side] * strength, -kReach, kReach);
        Vec3 sole = before[foot + 1] - before[foot];
        sole.y = 0;
        const float length = std::max(sole.length(), 0.05f);
        // A foot on the ground lies along it; one in the air is the model's.
        const float planted = std::clamp(1.0f - (before[foot].y - 0.09f) / 0.12f, 0.0f, 1.0f);
        weight[side] = planted;
        tilt[side] = std::clamp(std::atan2(toe - ankle, length), -kMaxPitch, kMaxPitch) * planted;
        // Whatever rise under the toe the tilt does not take up lifts the whole
        // foot, so a toe never ends up inside a step.
        wanted[side] = ankle + std::max(0.0f, toe - ankle - length * std::tan(std::max(tilt[side], 0.0f)));
    }
    // The hips go with the lower foot and a little of the way to the higher,
    // so the lower leg reaches and the higher one bends. Only a foot on the
    // ground counts: the ground under one swinging through the air, a
    // stride behind on a hill, is not ground the leg has to reach.
    const float held[2] = {wanted[0] * weight[0], wanted[1] * weight[1]};
    const float low = std::min(held[0], held[1]), high = std::max(held[0], held[1]);
    const float hips = low + 0.3f * (high - low);
    if (!started_) {
        for (int side = 0; side < 2; ++side) {
            foot_[side] = wanted[side] + base;
            pitch_[side] = tilt[side];
            footRate_[side] = pitchRate_[side] = 0;
        }
        hips_ = hips;
        hipsRate_ = 0;
        started_ = true;
    }
    for (int side = 0; side < 2; ++side) {
        // Smoothed as a height in the world, not against the capsule: the
        // ground under a planted foot stays where it is while the capsule
        // climbs away from it, and a foot smoothed against the capsule trails
        // that by centimetres, floating up a hill and sinking down one.
        springTo(&foot_[side], &footRate_[side], wanted[side] + base, 0.05f, dt);
        springTo(&pitch_[side], &pitchRate_[side], tilt[side], 0.06f, dt);
    }
    // Never higher than both legs can reach down from: a foot that cannot
    // reach its ground hangs in the air above it. A foot in the air has
    // nothing to reach yet.
    float limit = 1e9f;
    for (int side = 0; side < 2; ++side) {
        const int thigh = side ? kRightLeg : kLeftLeg;
        const float length = (offsetOf(thigh + 1).length() + offsetOf(thigh + 2).length()) * 0.99f;
        Vec3 across = before[thigh + 2] - before[thigh];
        const float drop = -across.y;
        across.y = 0;
        const float reach = std::sqrt(std::max(length * length - across.dot(across), 0.0f));
        // The model's own pose is taken as reachable even where it is stretched.
        limit = std::min(limit, std::max(reach - drop, 0.0f) + (foot_[side] - base) + (1 - weight[side]) * 0.1f);
    }
    // Down at once, up slowly: on a hill the feet are a stride apart at
    // every step and together between them, and hips that followed that, or
    // were pulled down by the straight back leg at each push-off, would pump
    // with every step. Held near the low of it, they ride steady with the
    // knees a little bent, the way a slope is walked.
    const float aim = std::min(hips, limit);
    springTo(&hips_, &hipsRate_, aim, aim < hips_ ? 0.12f : 0.7f, dt);
    const float lift = std::min(hips_, limit);
    hipsApplied_ = lift;
    Pose pose = input;
    pose.root.y += lift;
    for (int side = 0; side < 2; ++side) {
        const int foot = side ? kRightFoot : kLeftFoot;
        const Quat lie = Quat::axisAngle(left, -pitch_[side]);
        pose.rot[foot] = (lie * pose.rot[foot]).normalized();
        pose.rot[foot + 1] = (lie * pose.rot[foot + 1]).normalized();
        solveLeg(&pose, side, before[foot] + Vec3{0, (foot_[side] - base), 0});
    }
    return pose;
}

void GroundSlope::reset() {
    trail_.clear();
    target_ = gradient_ = {};
}

void GroundSlope::add(Vec2 at, float height, float dt) {
    if (trail_.empty() || (at - trail_.back().at).length() >= kSpacing) {
        trail_.push_back({at, height});
        // Keep the oldest sample a baseline behind, and no more.
        while (trail_.size() > 2 && (at - trail_[1].at).length() >= kBaseline) trail_.pop_front();
        const Vec2 run = at - trail_.front().at;
        const float distance = run.length();
        // Standing still or turning on the spot says nothing new: the
        // ground there is what it was on the way in.
        if (distance >= 0.3f) {
            const float slope = std::clamp((height - trail_.front().height) / distance, -kSteepest, kSteepest);
            target_ = run * (slope / distance);
        }
    }
    if (dt > 0) gradient_ = target_ + (gradient_ - target_) * std::exp(-dt / kSmoothing);
}

FootHeights GroundSlope::heights(const FootPoints& points, Vec2 capsule) const {
    FootHeights h;
    for (int side = 0; side < 2; ++side) {
        h.ankle[side] = gradient_.dot(points.ankle[side] - capsule);
        h.toe[side] = gradient_.dot(points.toe[side] - capsule);
    }
    return h;
}

}  // namespace iw
