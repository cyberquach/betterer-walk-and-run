#include "iw/model.h"

namespace iw {
namespace {

void toLocal(const Pose& pose, Quat* local) {
    local[0] = pose.rot[0];
    for (int j = 1; j < kJoints; ++j) local[j] = (pose.rot[parentOf(j)].conj() * pose.rot[j]).normalized();
}
void fromLocal(const Quat* local, Pose* pose) {
    pose->rot[0] = local[0].normalized();
    for (int j = 1; j < kJoints; ++j) pose->rot[j] = (pose->rot[parentOf(j)] * local[j]).normalized();
}
Quat fraction(Quat q, float t) { return fromRotVec(toRotVec(q) * t); }

}  // namespace

void encode(const Pose* context, const Pose* targets, int targetCount, bool fullPose, int minTokens, int maxTokens,
            Tensors* tensors, Alignment* alignment) {
    targetCount = std::clamp(targetCount, 1, kTargets);
    std::array<Pose, kSlots> guide;
    for (int i = 0; i < kContext; ++i) guide[i] = context[i];
    // Unused target slots repeat the last pose given.
    for (int i = 0; i < kTargets; ++i) guide[kContext + i] = targets[std::min(i, targetCount - 1)];

    const int last = kContext - 1;
    const float current = headingOf(guide[last]);
    alignment->origin = {guide[last].root.x, 0, guide[last].root.z};
    alignment->turn = Quat::rotY(current - kPi * 0.5f);
    const Quat back = alignment->turn.conj();

    std::array<Positions, kSlots> positions;
    std::array<float, kSlots> heading;
    for (int f = 0; f < kSlots; ++f) {
        Pose aligned;
        aligned.root = back.rotate(guide[f].root - alignment->origin);
        for (int j = 0; j < kJoints; ++j) aligned.rot[j] = (back * guide[f].rot[j]).normalized();
        positions[f] = positionsOf(aligned);
        heading[f] = headingOf(positions[f]);
        float* pose = tensors->poses.data() + f * kPoseValues;
        const Vec3 ground{aligned.root.x, 0, aligned.root.z};
        for (int j = 1; j < kJoints; ++j) {
            const Vec3 p = positions[f][j] - ground;
            pose[(j - 1) * 3] = p.x;
            pose[(j - 1) * 3 + 1] = p.y;
            pose[(j - 1) * 3 + 2] = p.z;
        }
        for (int j = 0; j < kJoints; ++j) toCont6d(toMat(aligned.rot[j]), pose + 87 + j * 6);
    }
    for (int f = 0; f < kSlots; ++f) {
        // Velocities look one slot ahead; the last context pose and the last
        // slot have none.
        const int next = f == last ? f : std::min(f + 1, kSlots - 1);
        const Vec3 root = positions[f][0], ahead = positions[next][0];
        float* g = tensors->globalRoot.data() + f * 5;
        g[0] = root.x; g[1] = root.y; g[2] = root.z;
        g[3] = std::cos(heading[f]); g[4] = std::sin(heading[f]);
        float* l = tensors->localRoot.data() + f * 4;
        l[0] = wrapAngle(heading[next] - heading[f]) * kFps;
        l[1] = (ahead.x - root.x) * kFps;
        l[2] = (ahead.z - root.z) * kFps;
        l[3] = root.y;
    }
    const int given = kContext + targetCount;
    for (int f = 0; f < kSlots; ++f) {
        tensors->hasGlobalRoot[f] = f < given;
        tensors->hasLocalRoot[f] = f < given && f != last && f != given - 1;
        tensors->hasPoses[f] = f < kContext || (f < given && fullPose);
    }
    minTokens = std::clamp(minTokens, kMinTokens, kMaxTokens);
    maxTokens = std::clamp(maxTokens, minTokens, kMaxTokens);
    for (int t = kMinTokens; t <= kMaxTokens; ++t) tensors->allowedTokens[t - kMinTokens] = t >= minTokens && t <= maxTokens;
}

bool decode(const float* motions, int tokens, const Alignment& alignment, std::vector<Pose>* poses,
            std::vector<Contacts>* contacts) {
    poses->clear();
    contacts->clear();
    if (tokens < kMinTokens || tokens > kMaxTokens) return false;
    const int count = tokens * 4 - 2 * kBoundary;
    for (int f = 0; f < count; ++f) {
        const float* frame = motions + (kBoundary + f) * kMotionValues;
        for (int i = 0; i < kMotionValues; ++i)
            if (!std::isfinite(frame[i])) return false;
        Pose pose;
        pose.root = alignment.origin + alignment.turn.rotate({frame[0], frame[1], frame[2]});
        for (int j = 0; j < kJoints; ++j)
            pose.rot[j] = (alignment.turn * toQuat(fromCont6d(frame + 92 + j * 6))).normalized();
        if (!finite(pose)) return false;
        poses->push_back(pose);
        Contacts c;
        for (int i = 0; i < 4; ++i) c[i] = std::clamp(frame[362 + i], 0.0f, 1.0f);
        contacts->push_back(c);
    }
    return true;
}

void correctEndpoints(std::vector<Pose>* poses, const Pose& start, const Pose* end) {
    const int n = static_cast<int>(poses->size());
    if (n < 2) return;
    std::array<Quat, kJoints> first, last, wanted, startDelta, endDelta;
    toLocal(poses->front(), first.data());
    toLocal(start, wanted.data());
    for (int j = 0; j < kJoints; ++j) startDelta[j] = (first[j].conj() * wanted[j]).normalized();
    const Vec3 startShift = start.root - poses->front().root;
    Vec3 endShift;
    if (end) {
        toLocal(poses->back(), last.data());
        toLocal(*end, wanted.data());
        for (int j = 0; j < kJoints; ++j) endDelta[j] = (last[j].conj() * wanted[j]).normalized();
        endShift = end->root - poses->back().root;
    }
    for (int f = 0; f < n; ++f) {
        const float e = static_cast<float>(f) / static_cast<float>(n - 1), s = 1 - e;
        Pose& pose = (*poses)[f];
        std::array<Quat, kJoints> local;
        toLocal(pose, local.data());
        for (int j = 0; j < kJoints; ++j) {
            local[j] = local[j] * fraction(startDelta[j], s);
            if (end) local[j] = local[j] * fraction(endDelta[j], e);
        }
        fromLocal(local.data(), &pose);
        pose.root += startShift * s;
        if (end) pose.root += endShift * e;
    }
}

}  // namespace iw
