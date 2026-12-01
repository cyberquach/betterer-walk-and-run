#include "iw/targets.h"

#include <cstring>
#include <fstream>

namespace iw {
namespace {
constexpr const char* kNames[TargetBank::kCount] = {"stand", "walk", "jog", "run", "idle", "forward", "backward", "left", "right",
                                                    "crouch", "crouchfwd", "crouchback", "crouchleft", "crouchright"};

TargetBank::Four mix(const TargetBank::Four& a, const TargetBank::Four& b, float t) {
    if (t <= 0) return a;
    if (t >= 1) return b;
    TargetBank::Four out;
    for (int i = 0; i < kTargets; ++i) out[i] = blend(a[i], b[i], t);
    return out;
}

// The demo's speed step: every pose's offset from the first along the ground
// is scaled so the four travel at `speed`. Poses that hardly move are left.
void setSpeed(TargetBank::Four* poses, float speed) {
    const Vec2 first = (*poses)[0].rootXZ();
    const float now = ((*poses)[kTargets - 1].rootXZ() - first).length() / ((kTargets - 1) * kDt);
    if (now < 0.05f) return;
    const float scale = speed / now;
    for (int i = 1; i < kTargets; ++i) {
        const Vec2 at = first + ((*poses)[i].rootXZ() - first) * scale;
        (*poses)[i].root.x = at.x;
        (*poses)[i].root.z = at.z;
    }
}
}  // namespace

bool TargetBank::load(const std::filesystem::path& path, std::string* error) {
    loaded_ = false;
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    std::ifstream file(path, std::ios::binary);
    if (!file) return fail("no target pose file");
    char magic[4] = {};
    std::int32_t count = 0;
    file.read(magic, 4).read(reinterpret_cast<char*>(&count), 4);
    if (!file || std::memcmp(magic, "IWT1", 4) != 0) return fail("not a target pose file");
    bool seen[kCount] = {};
    for (int n = 0; n < count; ++n) {
        char name[24];
        float speed;
        float values[kTargets][3 + kJoints * 4];
        file.read(name, 24).read(reinterpret_cast<char*>(&speed), 4).read(reinterpret_cast<char*>(values), sizeof values);
        if (!file) return fail("the target pose file is cut short");
        name[23] = 0;
        for (int id = 0; id < kCount; ++id) {
            if (std::strcmp(name, kNames[id]) != 0) continue;
            for (int i = 0; i < kTargets; ++i) {
                const float* v = values[i];
                Pose& pose = entries_[id][i];
                pose.root = {v[0], v[1], v[2]};
                for (int j = 0; j < kJoints; ++j) pose.rot[j] = Quat{v[3 + j * 4], v[4 + j * 4], v[5 + j * 4], v[6 + j * 4]}.normalized();
                if (!finite(pose)) return fail("the target pose file is damaged");
            }
            seen[id] = true;
        }
    }
    for (bool have : seen)
        if (!have) return fail("the target pose file is from another version: bake it again");
    loaded_ = true;
    return true;
}

bool TargetBank::poses(Vec2 velocity, bool crouched, const TargetTuning& tuning, Four* out) const {
    const float speed = velocity.length();
    const Four& still = entries_[crouched ? kCrouch : kIdle];
    auto finish = [&](const Four& poses, float angle) {
        // Over the origin, the travel turned by `angle` (the body is not), at the speed wanted.
        const Vec2 origin = poses[0].rootXZ();
        const float c = std::cos(angle), s = std::sin(angle);
        *out = poses;
        for (Pose& pose : *out) {
            const Vec2 at = pose.rootXZ() - origin;
            pose.root.x = c * at.x + s * at.z;
            pose.root.z = c * at.z - s * at.x;
        }
        setSpeed(out, speed);
        return true;
    };
    if (speed < 1e-3f) return finish(crouched ? still : entries_[kStand], 0);
    const float ahead = std::max(velocity.z, 0.0f) / speed, behind = std::max(-velocity.z, 0.0f) / speed, aside = std::fabs(velocity.x) / speed;
    auto toward = [&](Id id, float top) { return mix(still, entries_[id], std::min(speed / top, 1.0f)); };
    if (!crouched && aside <= ahead * tuning.aheadWithin) {
        // Ahead, or near enough: standing, walk, jog and run, each whole at
        // its own speed, heading the way the travel goes.
        const Four& walk = entries_[kWalk];
        Four along;
        if (speed <= tuning.walkAt) along = mix(entries_[kStand], walk, speed / tuning.walkAt);
        else if (speed <= tuning.jogAt) along = mix(walk, entries_[kJog], (speed - tuning.walkAt) / std::max(tuning.jogAt - tuning.walkAt, 1e-3f));
        else along = mix(entries_[kJog], entries_[kRun], std::min((speed - tuning.jogAt) / std::max(tuning.runAt - tuning.jogAt, 1e-3f), 1.0f));
        return finish(along, std::atan2(velocity.x, velocity.z));
    }
    // Sideways and backward the clips are all of a jog. At a walk they would
    // make every step a hop, so there the body is left to the model.
    if (!crouched && speed < tuning.asideFrom) return false;
    const Four along = toward(crouched ? (velocity.z >= 0 ? kCrouchForward : kCrouchBackward) : (velocity.z >= 0 ? kForward : kBackward),
                              crouched ? tuning.crouchAt : tuning.asideAt);
    if (aside < 1e-3f) return finish(along, 0);
    const Id side = crouched ? (velocity.x > 0 ? kCrouchLeft : kCrouchRight) : (velocity.x > 0 ? kLeft : kRight);
    return finish(mix(along, toward(side, crouched ? tuning.crouchAt : tuning.asideAt), aside / (ahead + behind + aside)), 0);
}

TargetBank::Four placedTargets(const TargetBank::Four& poses, float facing, Vec2 ground) {
    TargetBank::Four out;
    const Quat turn = Quat::rotY(facing);
    for (int i = 0; i < kTargets; ++i) {
        const Vec3 at = turn.rotate({poses[i].root.x, 0, poses[i].root.z});
        out[i].root = {ground.x + at.x, poses[i].root.y, ground.z + at.z};
        for (int j = 0; j < kJoints; ++j) out[i].rot[j] = (turn * poses[i].rot[j]).normalized();
    }
    return out;
}

}  // namespace iw
