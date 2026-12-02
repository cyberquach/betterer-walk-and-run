// Skyrim skeleton <-> model pose. Skyrim: +Y forward, +X right, +Z up, game
// units. Model: +Z forward, +X left, +Y up, metres. "Character space" is the
// actor's own frame in model axes: feet at the origin, facing +Z.
#pragma once
#include <array>
#include <string_view>
#include <vector>

#include "iw/skeleton.h"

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
    std::vector<Vec3> restPos;               // each bone's place in its parent at rest
    std::array<Quat, kJoints> reference{};   // per-joint frame calibration
    int bodyRoot = -1;                       // lowest ancestor of every mapped bone
    float metresPerUnit = 0;                 // model leg length / skeleton leg length
    float ankleRest = 0;                     // reference-pose ankle height, game units
    float footPitch = 0;                     // degrees this skeleton's foot points further down from ankle to toe than the model's
    bool ok = false;
    // A bone the generated pose hangs from, below the body root. Its place
    // in its parent is held at rest while the body is generated: the game's
    // animations move the pelvis and the spine apart and together (they are
    // siblings), and left in, that movement would pull the generated waist
    // off the generated hips.
    bool held(int bone) const { return bone > bodyRoot && bone < count && required[bone]; }
};

bool configureRig(const std::string_view* names, const int* parents, const Xform* restLocal, int count, Rig* rig);
// LOD poses may drop toes and accessories, never another mapped bone.
bool supportsPoseCount(const Rig& rig, int count);
// `local` holds rig.count transforms.
bool toModel(const Rig& rig, const Xform* local, Pose* pose);
// Overwrites mapped rotations, the body root translation and the place of
// every held bone in `local`; everything else (fingers, face, weapons, scale)
// stays native.
bool fromModel(const Rig& rig, const Pose& pose, Xform* local);

bool skeletonGlobals(const Rig& rig, const Xform* local, Xform* global);
Vec3 skyrimToModel(Vec3 v);
Vec3 modelToSkyrim(Vec3 v);

}  // namespace iw
