// Skyrim skeleton <-> SOMA pose. Skyrim: +Y forward, +X right, +Z up, game
// units. Model: +Z forward, +X left, +Y up, metres. "Character space" is the
// actor's own frame in model axes: feet at the origin, facing +Z.
#pragma once
#include <array>
#include <string_view>
#include <vector>

#include "iw/soma.h"

namespace iw {

inline constexpr int kMaxBones = 256;

// Bone-local transform composed the way Havok composes hkQsTransform.
struct Xform {
    Vec3 pos;
    Quat rot;
    Vec3 scale{1, 1, 1};
};

struct Rig {
    int count = 0;
    std::array<int, kMaxBones> parents{};
    std::array<int, kJoints> bones{};        // model joint -> bone, -1 unmapped
    std::array<int, kMaxBones> joints{};     // bone -> model joint, -1 unmapped
    std::array<bool, kMaxBones> required{};  // mapped bones and their ancestors
    std::vector<Xform> restGlobal;
    std::array<Quat, kJoints> reference{};   // per-joint frame calibration
    int bodyRoot = -1;                       // lowest ancestor of every mapped bone
    float metresPerUnit = 0;                 // model leg length / skeleton leg length
    float ankleRest = 0;                     // reference-pose ankle height, game units
    bool ok = false;
};

bool configureRig(const std::string_view* names, const int* parents, const Xform* restLocal, int count, Rig* rig);
// LOD poses may drop toes and accessories, never another mapped bone.
bool supportsPoseCount(const Rig& rig, int count);
// `local` holds rig.count transforms.
bool toModel(const Rig& rig, const Xform* local, Pose* pose);
// Overwrites mapped rotations and the body root translation in `local`;
// everything else (fingers, face, weapons, scale) stays native.
bool fromModel(const Rig& rig, const Pose& pose, Xform* local);

bool skeletonGlobals(const Rig& rig, const Xform* local, Xform* global);
Vec3 skyrimToModel(Vec3 v);
Vec3 modelToSkyrim(Vec3 v);

}  // namespace iw
