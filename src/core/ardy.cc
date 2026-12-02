#include "iw/ardy.h"

#include "iw/skeleton_data.h"

namespace iw {
namespace {
void put(Vec3 v, float* out) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
}
constexpr int kFeet[4] = {kLeftFoot, kLeftToe, kRightFoot, kRightToe};
}  // namespace

void encodeHistory(const Pose* history, Vec3 origin, float* out, float* firstHeading) {
    std::array<Positions, kHistory> positions;
    for (int f = 0; f < kHistory; ++f) positions[f] = positionsOf(history[f]);
    for (int f = 0; f < kHistory; ++f) {
        const Positions& p = positions[f];
        float* o = out + f * kFeatures;
        put(p[0] - origin, o);
        const float h = headingOf(p);
        if (f == 0 && firstHeading) *firstHeading = h;
        o[3] = std::cos(h);
        o[4] = std::sin(h);
        const int a = std::min(f, kHistory - 2), b = a + 1;
        Vec3 velocity[kJoints];
        for (int j = 0; j < kJoints; ++j) {
            if (j) put(p[j] - Vec3{p[0].x, origin.y, p[0].z}, o + 5 + (j - 1) * 3);
            toCont6d(toMat(history[f].rot[j].normalized()), o + 83 + j * 6);
            velocity[j] = (positions[b][j] - positions[a][j]) * kFps;
            put(velocity[j], o + 245 + j * 3);
        }
        for (int i = 0; i < 4; ++i)
            o[326 + i] = velocity[kFeet[i]].length() < 0.15f && p[kFeet[i]].y - origin.y < 0.1f ? 1.0f : 0.0f;
        for (int i = 0; i < kFeatures; ++i) o[i] = (o[i] - kCoreMean[i]) / kCoreScale[i];
    }
}

bool decodeFrame(const float* normalized, Vec3 origin, Frame* frame) {
    float v[kFeatures];
    for (int i = 0; i < kFeatures; ++i) {
        v[i] = normalized[i] * kCoreScale[i] + kCoreMean[i];
        if (!std::isfinite(v[i])) return false;
    }
    frame->pose.root = origin + Vec3{v[0], v[1], v[2]};
    for (int j = 0; j < kJoints; ++j) frame->pose.rot[j] = toQuat(fromCont6d(v + 83 + 6 * j));
    for (int i = 0; i < 4; ++i) frame->contacts[i] = std::clamp(v[326 + i], 0.0f, 1.0f);
    return finite(frame->pose);
}

void Constraints::clear(Vec3 at) {
    origin = at;
    mask.assign(static_cast<size_t>(kWindow) * kFeatures, 0.0f);
    observed.assign(static_cast<size_t>(kWindow) * kFeatures, 0.0f);
}

void Constraints::set(int frame, int feature, float value) {
    if (frame < 0 || frame >= kGenerated) return;
    const size_t index = static_cast<size_t>(kHistory + frame) * kFeatures + feature;
    mask[index] = 1;
    observed[index] = (value - kCoreMean[feature]) / kCoreScale[feature];
}

void Constraints::place(int frame, Vec2 at) {
    set(frame, 0, at.x - origin.x);
    set(frame, 2, at.z - origin.z);
}

void Constraints::path(int frame, Vec2 at, float heading) {
    place(frame, at);
    set(frame, 3, std::cos(heading));
    set(frame, 4, std::sin(heading));
}

void Constraints::height(int frame, float hips) { set(frame, 1, hips - origin.y); }

void Constraints::body(int frame, const Pose& pose) {
    const Positions p = positionsOf(pose);
    path(frame, pose.rootXZ(), headingOf(p));
    set(frame, 1, pose.root.y - origin.y);
    for (int j = 1; j < kJoints; ++j) {
        const Vec3 local = p[j] - Vec3{p[0].x, origin.y, p[0].z};
        set(frame, 5 + (j - 1) * 3, local.x);
        set(frame, 6 + (j - 1) * 3, local.y);
        set(frame, 7 + (j - 1) * 3, local.z);
    }
}

int Constraints::count() const {
    int n = 0;
    for (float m : mask) n += m > 0;
    return n;
}

}  // namespace iw
