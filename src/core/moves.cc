#include "iw/moves.h"

#include <cstring>
#include <fstream>

namespace iw {

Pose Move::pose(double time) const {
    const double f = std::clamp(time * kFps, 0.0, static_cast<double>(poses.size() - 1));
    const int a = static_cast<int>(f), b = std::min(a + 1, static_cast<int>(poses.size()) - 1);
    return blend(poses[a], poses[b], static_cast<float>(f - a));
}

Vec2 Move::capsuleAt(double time) const {
    const double f = std::clamp(time * kFps, 0.0, static_cast<double>(capsule.size() - 1));
    const int a = static_cast<int>(f), b = std::min(a + 1, static_cast<int>(capsule.size()) - 1);
    return capsule[a] + (capsule[b] - capsule[a]) * static_cast<float>(f - a);
}

float Move::yawAt(double time) const {
    const double f = std::clamp(time * kFps, 0.0, static_cast<double>(yaw.size() - 1));
    const int a = static_cast<int>(f), b = std::min(a + 1, static_cast<int>(yaw.size()) - 1);
    return yaw[a] + wrapAngle(yaw[b] - yaw[a]) * static_cast<float>(f - a);
}

bool Move::save(const std::filesystem::path& path) const {
    if (!usable()) return false;
    std::error_code ignored;
    std::filesystem::create_directories(path.parent_path(), ignored);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    const std::int32_t count = static_cast<std::int32_t>(poses.size());
    file.write("IWM3", 4).write(reinterpret_cast<const char*>(&count), 4);
    for (int f = 0; f < count; ++f) {
        float v[3 + 3 + kJoints * 4];
        v[0] = capsule[f].x, v[1] = capsule[f].z, v[2] = yaw[f];
        v[3] = poses[f].root.x, v[4] = poses[f].root.y, v[5] = poses[f].root.z;
        for (int j = 0; j < kJoints; ++j) {
            const Quat& q = poses[f].rot[j];
            v[6 + j * 4] = q.w, v[7 + j * 4] = q.x, v[8 + j * 4] = q.y, v[9 + j * 4] = q.z;
        }
        file.write(reinterpret_cast<const char*>(v), sizeof v);
    }
    return static_cast<bool>(file);
}

bool Move::load(const std::filesystem::path& path, std::string* error) {
    poses.clear();
    capsule.clear();
    yaw.clear();
    auto fail = [&](const char* why) {
        if (error) *error = why;
        poses.clear();
        capsule.clear();
        yaw.clear();
        return false;
    };
    std::ifstream file(path, std::ios::binary);
    if (!file) return fail("no such file");
    char magic[4] = {};
    std::int32_t count = 0;
    file.read(magic, 4).read(reinterpret_cast<char*>(&count), 4);
    if (!file || std::memcmp(magic, "IWM3", 4) != 0) return fail("not a recorded move");
    if (count < 14 || count > 30 * 20) return fail("a recorded move of an impossible length");
    for (int f = 0; f < count; ++f) {
        float v[3 + 3 + kJoints * 4];
        file.read(reinterpret_cast<char*>(v), sizeof v);
        if (!file) return fail("the recorded move is cut short");
        Pose pose;
        pose.root = {v[3], v[4], v[5]};
        for (int j = 0; j < kJoints; ++j) pose.rot[j] = Quat{v[6 + j * 4], v[7 + j * 4], v[8 + j * 4], v[9 + j * 4]}.normalized();
        if (!finite(pose) || !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) return fail("the recorded move is damaged");
        poses.push_back(pose);
        capsule.push_back({v[0], v[1]});
        yaw.push_back(v[2]);
    }
    return true;
}

void MoveRecorder::begin(double now, Vec2 capsule, float yaw) {
    samples_.clear();
    origin_ = capsule;
    yaw_ = yaw;
    start_ = now;
    on_ = true;
    gap_ = false;
}

void MoveRecorder::add(double now, const Pose& pose, Vec2 capsule, float yaw) {
    if (!on_ || !finite(pose)) return;
    const double time = now - start_;
    if (!samples_.empty()) {
        if (time <= samples_.back().time) return;
        if (time - samples_.back().time > 0.12) gap_ = true;
    }
    // Into the move's own frame: from where the capsule stood, facing +Z.
    const Quat back = Quat::rotY(-yaw_);
    const Vec3 at = back.rotate({capsule.x - origin_.x, 0, capsule.z - origin_.z});
    Pose local = pose;
    local.root.x -= origin_.x;
    local.root.z -= origin_.z;
    samples_.push_back({time, turned(local, -yaw_, {}), {at.x, at.z}, wrapAngle(yaw - yaw_)});
}

bool MoveRecorder::finish(Move* move) {
    const bool was = on_;
    on_ = false;
    move->poses.clear();
    move->capsule.clear();
    move->yaw.clear();
    // The first frames of a move may pass before it is noticed.
    if (!was || gap_ || samples_.size() < 10 || samples_.front().time > 0.25) return false;
    const int count = static_cast<int>(samples_.back().time * kFps) + 1;
    size_t b = 1;
    for (int f = 0; f < count; ++f) {
        const double time = std::max(static_cast<double>(f) * kDt, samples_.front().time);
        while (b + 1 < samples_.size() && samples_[b].time < time) ++b;
        const Sample& p = samples_[b - 1];
        const Sample& n = samples_[b];
        const float t = static_cast<float>(std::clamp((time - p.time) / std::max(n.time - p.time, 1e-6), 0.0, 1.0));
        move->poses.push_back(blend(p.pose, n.pose, t));
        move->capsule.push_back(p.capsule + (n.capsule - p.capsule) * t);
        move->yaw.push_back(p.yaw + wrapAngle(n.yaw - p.yaw) * t);
    }
    return move->usable();
}

}  // namespace iw
