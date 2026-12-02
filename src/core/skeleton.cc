#include "iw/skeleton.h"

#include "iw/skeleton_data.h"

namespace iw {

int parentOf(int joint) { return kCoreParents[joint]; }
Vec3 offsetOf(int joint) { return {kCoreOffsets[joint][0], kCoreOffsets[joint][1], kCoreOffsets[joint][2]}; }

Positions positionsOf(const Pose& pose) {
    Positions p;
    p[0] = pose.root;
    for (int j = 1; j < kJoints; ++j) p[j] = p[parentOf(j)] + pose.rot[parentOf(j)].rotate(offsetOf(j));
    return p;
}

float headingOf(const Positions& p) {
    // Forward is up x (right hip - left hip), as the model defines it.
    const Vec3 across = p[kRightLeg] - p[kLeftLeg];
    const Vec3 forward = Vec3{0, 1, 0}.cross(Vec3{across.x, 0, across.z});
    if (forward.length() < 1e-6f) return 0;
    return std::atan2(forward.x, forward.z);
}

float headingOf(const Pose& pose) {
    const Vec3 across = pose.rot[kHips].rotate(offsetOf(kRightLeg) - offsetOf(kLeftLeg));
    const Vec3 forward = Vec3{0, 1, 0}.cross(Vec3{across.x, 0, across.z});
    if (forward.length() < 1e-6f) return 0;
    return std::atan2(forward.x, forward.z);
}

const Pose& standPose() {
    static const Pose pose = [] {
        Pose p;
        p.root = {kCoreStandRoot[0], kCoreStandRoot[1], kCoreStandRoot[2]};
        for (int j = 0; j < kJoints; ++j)
            p.rot[j] = Quat{kCoreStand[j][0], kCoreStand[j][1], kCoreStand[j][2], kCoreStand[j][3]}.normalized();
        return p;
    }();
    return pose;
}

Pose placed(const Pose& pose, float yaw, Vec2 ground) {
    Pose out;
    const Quat turn = Quat::rotY(yaw);
    out.root = {ground.x, pose.root.y, ground.z};
    for (int j = 0; j < kJoints; ++j) out.rot[j] = (turn * pose.rot[j]).normalized();
    return out;
}

Pose translated(const Pose& pose, Vec2 by) {
    Pose out = pose;
    out.root.x += by.x;
    out.root.z += by.z;
    return out;
}

Pose turned(const Pose& pose, float yaw, Vec2 to) {
    const Quat turn = Quat::rotY(yaw);
    Pose out;
    out.root = turn.rotate(pose.root) + Vec3{to.x, 0, to.z};
    for (int j = 0; j < kJoints; ++j) out.rot[j] = (turn * pose.rot[j]).normalized();
    return out;
}

Pose blend(const Pose& a, const Pose& b, float t) {
    Pose out;
    out.root = lerp(a.root, b.root, t);
    for (int j = 0; j < kJoints; ++j) out.rot[j] = nlerp(a.rot[j], b.rot[j], t);
    return out;
}

// A cubic Hermite curve: a's rate is half the way from `before` to `b`, b's
// half the way from `a` to `after` (Catmull-Rom). Rotations run the same
// curve as rotation vectors from `a`.
Pose spline(const Pose& before, const Pose& a, const Pose& b, const Pose& after, float t) {
    const float t2 = t * t, t3 = t2 * t;
    const float atA = t3 - 2 * t2 + t, toB = 3 * t2 - 2 * t3, atB = t3 - t2;
    Pose out;
    out.root = a.root + (b.root - before.root) * (0.5f * atA) + (b.root - a.root) * toB + (after.root - a.root) * (0.5f * atB);
    for (int j = 0; j < kJoints; ++j) {
        const Quat inverse = a.rot[j].conj();
        const Vec3 step = toRotVec(b.rot[j] * inverse);
        const Vec3 rateA = (step - toRotVec(before.rot[j] * inverse)) * 0.5f;
        const Vec3 rateB = (step + toRotVec(after.rot[j] * b.rot[j].conj())) * 0.5f;
        out.rot[j] = (fromRotVec(rateA * atA + step * toB + rateB * atB) * a.rot[j]).normalized();
    }
    return out;
}

bool finite(const Pose& pose) {
    if (!pose.root.finite()) return false;
    for (const Quat& q : pose.rot)
        if (!q.finite()) return false;
    return true;
}

void solveLeg(Pose* pose, int side, Vec3 target) {
    const int a = side ? kRightLeg : kLeftLeg, b = a + 1, c = a + 2;
    const Positions p = positionsOf(*pose);
    const Vec3 hip = p[a];
    const float upper = offsetOf(b).length(), lower = offsetOf(c).length();
    const Vec3 reach = target - hip;
    // Never fully straight: a locked knee pops and reads as hyperextension.
    const float distance = std::clamp(reach.length(), std::fabs(upper - lower) + 1e-3f, (upper + lower) * 0.9985f);
    const Vec3 axis = reach.normalized();
    // The knee keeps bending the way it bends now. A nearly straight leg has
    // no way of its own to speak of, so it is leant toward where the hips
    // face: a knee must never fold backward.
    const float heading = headingOf(p);
    const Vec3 forward{std::sin(heading), 0, std::cos(heading)};
    // The bend is read against the leg's own hip-to-ankle line and carried
    // round with that line to its new direction.
    const Vec3 line = (p[c] - hip).normalized();
    Vec3 bend = (p[b] - hip) - line * (p[b] - hip).dot(line);
    bend = bend + (forward - line * forward.dot(line)) * (0.08f * upper);
    Vec3 pole = Quat::between(line, axis).rotate(bend);
    pole = pole - axis * pole.dot(axis);
    if (pole.length() < 1e-4f * upper) pole = Vec3{0, 1, 0} - axis * axis.y;
    pole = pole.normalized();
    const float along = (upper * upper - lower * lower + distance * distance) / (2 * distance);
    const float out = std::sqrt(std::max(upper * upper - along * along, 0.0f));
    const Vec3 knee = hip + axis * along + pole * out;
    const Vec3 ankle = hip + axis * distance;
    const Quat foot = pose->rot[c], toe = pose->rot[c + 1];
    const Quat swingUpper = Quat::between((p[b] - hip).normalized(), (knee - hip).normalized());
    pose->rot[a] = (swingUpper * pose->rot[a]).normalized();
    const Vec3 shin = swingUpper.rotate(p[c] - p[b]).normalized();
    const Quat swingLower = Quat::between(shin, (ankle - knee).normalized());
    pose->rot[b] = (swingLower * swingUpper * pose->rot[b]).normalized();
    pose->rot[c] = foot;
    pose->rot[c + 1] = toe;
}

float torsoTilt(const Positions& p) {
    const Vec3 up = (p[kNeck] - p[kHips]).normalized();
    return std::acos(std::clamp(up.y, -1.0f, 1.0f)) * 180.0f / kPi;
}

float kneeAngle(const Positions& p, int side) {
    const int a = side ? kRightLeg : kLeftLeg;
    const Vec3 u = (p[a] - p[a + 1]).normalized(), l = (p[a + 2] - p[a + 1]).normalized();
    return std::acos(std::clamp(u.dot(l), -1.0f, 1.0f)) * 180.0f / kPi;
}


}  // namespace iw
