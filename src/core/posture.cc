#include "iw/posture.h"

namespace iw {
namespace {
constexpr float kRadians = kPi / 180.0f;

// Bends the back by `bend` (a rotation vector) in all: a third at each of
// the two spine joints and the chest. The head keeps `headKeep` of its own
// direction and the arms hang rather than follow the chest all the way.
void bendBack(Pose* pose, Vec3 bend, float headKeep, float armsFollow) {
    auto turn = [&](int joint, float share) { pose->rot[joint] = (fromRotVec(bend * share) * pose->rot[joint]).normalized(); };
    turn(kSpine1, 0.33f);
    turn(kSpine2, 0.67f);
    turn(kChest, 1.0f);
    for (int j = kNeck1; j <= kRightEye; ++j) turn(j, 1.0f - headKeep * (j == kNeck1 ? 0.5f : 1.0f));
    for (int j = kLeftShoulder; j <= kRightMiddleEnd; ++j) turn(j, armsFollow);
}
}  // namespace

float slopePace(float slope, float strength) {
    const float s = std::clamp(slope * strength, -0.7f, 0.7f);
    // A climb costs more than a descent, but neither is taken at full stride.
    return std::clamp(s > 0 ? 1.0f - 0.8f * s : 1.0f + 0.45f * s, 0.55f, 1.0f);
}

Pose Posture::apply(const Pose& input, const PostureInput& in, float dt, const PostureTuning& tuning) {
    Pose pose = input;
    const Positions before = positionsOf(input);
    const float heading = headingOf(before);
    const Vec3 forward{std::sin(heading), 0, std::cos(heading)};
    const Vec3 left{forward.z, 0, -forward.x};
    const Vec3 ankles[2] = {before[kLeftFoot], before[kRightFoot]};
    const float speed = in.velocity.length();

    const float moving = std::clamp(speed / 0.8f, 0.0f, 1.0f);
    const float weight = std::clamp((ankles[0].y - ankles[1].y) / 0.07f, -1.0f, 1.0f);          // +1: left foot in the air
    const float stride = std::clamp((ankles[0] - ankles[1]).dot(forward) / 0.5f, -1.0f, 1.0f);  // +1: left leads
    const float slope = std::clamp(in.slope * tuning.slope, -0.7f, 0.7f);
    if (!started_) {
        slope_ = slope;
        crouch_ = in.crouch ? 1.0f : 0.0f;
        arms_ = in.crouched ? tuning.sneakArms : 1.0f;
        apart_ = {tuning.legsApart, tuning.legsApart};
        lastAnkle_ = {ankles[0], ankles[1]};
        moving_ = moving;
        weight_ = weight;
        stride_ = stride;
        started_ = true;
    }
    slope_ = slope + (slope_ - slope) * decay(dt, 0.35f);
    const float crouch = in.crouch ? 1.0f : 0.0f;
    crouch_ = crouch + (crouch_ - crouch) * decay(dt, 0.12f);
    moving_ = moving + (moving_ - moving) * decay(dt, 0.25f);
    weight_ = weight + (weight_ - weight) * decay(dt, 0.08f);
    stride_ = stride + (stride_ - stride) * decay(dt, 0.08f);
    // Eased, so the crouch settles instead of arriving.
    const float down = crouch_ * crouch_ * (3 - 2 * crouch_);

    // Forward lean: a little into any walk, a lot into a climb, back a
    // little against a descent, and well forward in a crouch.
    const float up = std::max(slope_, 0.0f), descent = std::max(-slope_, 0.0f);
    lean_ = tuning.lean * moving_ + up * 40.0f * (0.4f + 0.6f * moving_) - descent * 12.0f * moving_ + down * tuning.crouchLean;
    // Knees soften on any slope, most going down, where each step is caught.
    lower_ = up * 0.05f + descent * 0.10f + down * tuning.crouchDepth;

    // The pelvis tips with a share of the lean and the hips move back under
    // the weight that has gone forward.
    const Quat tip = Quat::axisAngle(left, lean_ * 0.3f * kRadians);
    const Vec3 hipCentre = (before[kLeftLeg] + before[kRightLeg]) * 0.5f;
    pose.rot[kHips] = (tip * input.rot[kHips]).normalized();
    pose.root = hipCentre + tip.rotate(input.root - hipCentre) - Vec3{0, lower_, 0} - forward * (0.25f * lower_ + 0.0006f * lean_);
    for (int j : {kLeftLeg, kLeftShin, kRightLeg, kRightShin}) pose.rot[j] = (tip * input.rot[j]).normalized();

    // The back: the lean, and with each step the shoulders turning against
    // the pelvis and dipping toward the leg that carries the weight.
    const float gait = std::clamp(speed / 0.4f, 0.0f, 1.0f);
    Vec3 bend = left * (lean_ * kRadians);
    bend = bend + Vec3{0, 1, 0} * (tuning.shoulderTurn * stride_ * gait * kRadians);
    bend = bend + forward * (tuning.shoulderTilt * weight_ * gait * kRadians);
    bendBack(&pose, bend, 0.85f, 0.45f);

    // The arms: a run's and a sneak's are carried as bent as asked, a walk's
    // as the model has them. Eased, so going into a run or a sneak they open
    // or close with it.
    const float running = std::clamp((speed - 1.6f) / 1.0f, 0.0f, 1.0f);
    const float arms = in.crouched ? tuning.sneakArms : lerp(1.0f, tuning.runArms, running);
    arms_ = arms + (arms_ - arms) * decay(dt, 0.15f);
    bendElbows(&pose, arms_);

    // Feet stay where the walk put them, each a fixed way out from the
    // midline. Fixed, a planted foot cannot slide by it; when the distance is
    // changed it follows only as fast as the foot is moving anyway.
    for (int side = 0; side < 2; ++side) {
        Vec3 step = ankles[side] - lastAnkle_[side];
        step.y = 0;
        const float room = 0.6f * step.length();
        apart_[side] += std::clamp(tuning.legsApart - apart_[side], -room, room);
        lastAnkle_[side] = ankles[side];
        solveLeg(&pose, side, ankles[side] + left * (side ? -apart_[side] : apart_[side]));
    }
    return pose;
}

void bendElbows(Pose* pose, float share) {
    if (std::fabs(share - 1.0f) < 1e-3f) return;
    const Pose& stand = standPose();
    for (int upper : {kLeftArm, kRightArm}) {
        const int fore = upper + 1;
        // The forearm against the upper arm, and how far that is from a stand's.
        const Quat rest = stand.rot[upper].conj() * stand.rot[fore];
        const Quat bent = rest.conj() * (pose->rot[upper].conj() * pose->rot[fore]);
        const Quat wanted = pose->rot[upper] * rest * fromRotVec(toRotVec(bent.normalized()) * share);
        const Quat fix = wanted * pose->rot[fore].conj();
        for (int j = fore; j <= fore + 3; ++j) pose->rot[j] = (fix * pose->rot[j]).normalized();
    }
}

void solveArm(Pose* pose, int side, Vec3 target) {
    const int a = side ? kRightArm : kLeftArm, b = a + 1, c = a + 2;
    const Positions p = positionsOf(*pose);
    const Vec3 shoulder = p[a];
    const float upper = offsetOf(b).length(), lower = offsetOf(c).length();
    const Vec3 reach = target - shoulder;
    const float distance = std::clamp(reach.length(), std::fabs(upper - lower) + 1e-3f, (upper + lower) * 0.985f);
    const Vec3 axis = reach.normalized();
    const float heading = headingOf(p);
    const Vec3 forward{std::sin(heading), 0, std::cos(heading)};
    const Vec3 left{forward.z, 0, -forward.x};
    // Elbow down, back and a little out to its own side.
    Vec3 pole = Vec3{0, -1, 0} - forward * 0.6f + left * (side ? -0.35f : 0.35f);
    pole = pole - axis * pole.dot(axis);
    if (pole.length() < 1e-3f) pole = forward * -1.0f - axis * -forward.dot(axis);
    pole = pole.normalized();
    const float along = (upper * upper - lower * lower + distance * distance) / (2 * distance);
    const float out = std::sqrt(std::max(upper * upper - along * along, 0.0f));
    const Vec3 elbow = shoulder + axis * along + pole * out;
    const Vec3 hand = shoulder + axis * distance;
    const Quat swingUpper = Quat::between((p[b] - shoulder).normalized(), (elbow - shoulder).normalized());
    const Vec3 fore = swingUpper.rotate(p[c] - p[b]).normalized();
    const Quat swingLower = Quat::between(fore, (hand - elbow).normalized());
    pose->rot[a] = (swingUpper * pose->rot[a]).normalized();
    pose->rot[b] = (swingLower * swingUpper * pose->rot[b]).normalized();
    // The hand and fingers carry on along the forearm.
    for (int j = c; j <= c + 2; ++j) pose->rot[j] = (swingLower * swingUpper * pose->rot[j]).normalized();
}

Pose reachPose(const Pose& standing, Vec3 object, int* hand) {
    Pose pose = standing;
    const Positions before = positionsOf(standing);
    const float heading = headingOf(before);
    const Vec3 forward{std::sin(heading), 0, std::cos(heading)};
    const Vec3 left{forward.z, 0, -forward.x};
    const Vec3 ankles[2] = {before[kLeftFoot], before[kRightFoot]};
    const float floor = std::min(ankles[0].y, ankles[1].y) - kPlantedAnkle;
    const float height = std::clamp(object.y - floor, 0.0f, 1.6f);
    const Vec3 offset = object - standing.root;
    const float ahead = offset.dot(forward), aside = offset.dot(left);
    const int side = aside > 0.04f ? 0 : 1;
    if (hand) *hand = side;

    // Low things are reached by bending the knees and the back together;
    // anything from hip height up needs only the arm. Something further out
    // takes more back and less knee.
    const float low = std::clamp((0.95f - height) / 0.95f, 0.0f, 1.0f);
    const float far = std::clamp((ahead - 0.25f) / 0.5f, 0.0f, 1.0f);
    const Vec3 hipCentre = (before[kLeftLeg] + before[kRightLeg]) * 0.5f;
    const float arm = (offsetOf(side ? kRightForeArm : kLeftForeArm).length() + offsetOf(side ? kRightHand : kLeftHand).length()) * 0.97f;
    const Vec3 grip = object + Vec3{0, 0.04f, 0};
    // Go down only as far as it takes for the hand to get there.
    for (int step = 0; step <= 10; ++step) {
        const float more = static_cast<float>(step) / 10.0f;
        const float depth = low * lerp(0.22f, 0.62f, more) * (1.0f - 0.2f * far);
        const float lean = lerp(low * 30.0f, 35.0f + low * 60.0f, more);
        pose = standing;
        const Quat tip = Quat::axisAngle(left, lean * 0.35f * kRadians);
        pose.rot[kHips] = (tip * standing.rot[kHips]).normalized();
        pose.root = hipCentre + tip.rotate(standing.root - hipCentre) - Vec3{0, depth, 0} - forward * (0.12f * depth);
        for (int j : {kLeftLeg, kLeftShin, kRightLeg, kRightShin}) pose.rot[j] = (tip * standing.rot[j]).normalized();
        // Turned a little toward the hand that reaches, eyes on the thing.
        const Vec3 bend = left * (lean * kRadians) + Vec3{0, 1, 0} * ((side ? 1.0f : -1.0f) * 0.25f * low);
        bendBack(&pose, bend, 0.45f, 0.5f);
        for (int s = 0; s < 2; ++s) solveLeg(&pose, s, ankles[s]);
        if ((grip - positionsOf(pose)[side ? kRightArm : kLeftArm]).length() <= arm) break;
    }
    solveArm(&pose, side, grip);
    return pose;
}

}  // namespace iw
