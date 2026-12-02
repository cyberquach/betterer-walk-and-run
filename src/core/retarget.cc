#include "iw/retarget.h"

namespace iw {
namespace {
// 180 degrees about (0, 1, 1): (x, y, z) -> (-x, z, y). Its own inverse up to sign.
constexpr Quat kBasis{0, 0, 0.70710678f, 0.70710678f};
Quat basis(Quat q) { return kBasis * q * kBasis.conj(); }
Quat unbasis(Quat q) { return kBasis.conj() * q * kBasis; }

// The model has four spine joints below the neck to Skyrim's three: its
// third goes unmapped and is carried by the second.
constexpr const char* kBones[kJoints] = {
    "NPC Pelvis [Pelv]",     "NPC Spine [Spn0]",      "NPC Spine1 [Spn1]",    "",
    "NPC Spine2 [Spn2]",     "NPC Neck [Neck]",       "NPC Head [Head]",
    "NPC R Clavicle [RClv]", "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", "NPC R Hand [RHnd]", "", "",
    "NPC L Clavicle [LClv]", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", "", "",
    "NPC R Thigh [RThg]",    "NPC R Calf [RClf]",     "NPC R Foot [Rft ]",    "NPC R Toe0 [RToe]",
    "NPC L Thigh [LThg]",    "NPC L Calf [LClf]",     "NPC L Foot [Lft ]",    "NPC L Toe0 [LToe]"};

bool clavicle(int joint) { return joint == kLeftShoulder || joint == kRightShoulder; }
// The pose the calibration is made in: the model's generated stand.
const Positions& standPositions() {
    static const Positions p = positionsOf(standPose());
    return p;
}
bool validScale(Vec3 v) {
    return v.finite() && v.x >= 0.05f && v.y >= 0.05f && v.z >= 0.05f && v.x <= 20 && v.y <= 20 && v.z <= 20;
}
Xform compose(const Xform& a, const Xform& b) {
    return {a.pos + a.rot.rotate({a.scale.x * b.pos.x, a.scale.y * b.pos.y, a.scale.z * b.pos.z}), a.rot * b.rot,
            {a.scale.x * b.scale.x, a.scale.y * b.scale.y, a.scale.z * b.scale.z}};
}
bool globals(const Rig& rig, const Xform* local, Xform* global) {
    for (int i = 0; i < rig.count; ++i) {
        if (!local[i].pos.finite() || !local[i].rot.finite() || !local[i].scale.finite()) return false;
        if (rig.required[i] && !validScale(local[i].scale)) return false;
        Xform t = local[i];
        t.rot = t.rot.normalized();
        global[i] = rig.parents[i] < 0 ? t : compose(global[rig.parents[i]], t);
    }
    return true;
}
// The hip centre in the pelvis joint's own frame.
Vec3 hipOffset() { return (offsetOf(kLeftLeg) + offsetOf(kRightLeg)) * 0.5f; }

// Two-bone solve on global transforms: thigh `a`, calf `b`, foot `c`.
// Keeps the knee on the side the incoming pose already bends toward, and
// where that leg is all but straight, toward `forward`: the way the hips and
// the foot point, which is where a knee bends.
void solveLeg(Xform* g, int a, int b, int c, Vec3 target, Vec3 bend, Vec3 forward) {
    const Vec3 hip = g[a].pos;
    const float upper = (g[b].pos - hip).length(), lower = (g[c].pos - g[b].pos).length();
    Vec3 reach = target - hip;
    // Never fully straight, and eased over the last of the way there: a
    // knee that locks pops and reads as hyperextension.
    const float distance = softReach(std::max(reach.length(), std::fabs(upper - lower) + 1e-3f), upper + lower);
    const Vec3 axis = reach.normalized();
    // Bend toward the generated knee. The straighter the generated leg, the
    // less its knee says about which way and the more that is noise: the
    // bend then comes round to forward, smoothly, instead of flicking about.
    Vec3 pole = (bend - axis * bend.dot(axis)) * (1.0f / std::max(bend.length(), 1e-6f));
    const Vec3 ahead = forward - axis * forward.dot(axis);
    if (ahead.length() > 1e-3f) pole = pole + ahead.normalized() * 0.1f;
    if (pole.length() < 1e-3f) pole = (g[b].pos - hip) - axis * (g[b].pos - hip).dot(axis);
    if (pole.length() < 1e-3f * upper) pole = Vec3{0, 1, 0} - axis * axis.y;
    pole = pole.normalized();
    const float along = (upper * upper - lower * lower + distance * distance) / (2 * distance);
    const float out = std::sqrt(std::max(upper * upper - along * along, 0.0f));
    const Vec3 knee = hip + axis * along + pole * out;
    const Vec3 ankle = hip + axis * distance;
    const Quat footRotation = g[c].rot;
    const Quat swingUpper = Quat::between((g[b].pos - hip).normalized(), (knee - hip).normalized());
    const Vec3 calfDirection = swingUpper.rotate(g[c].pos - g[b].pos).normalized();
    g[a].rot = (swingUpper * g[a].rot).normalized();
    const Quat swingLower = Quat::between(calfDirection, (ankle - knee).normalized());
    g[b].rot = (swingLower * swingUpper * g[b].rot).normalized();
    g[b].pos = knee;
    g[c].pos = ankle;
    g[c].rot = footRotation;
}
}  // namespace

Vec3 skyrimToModel(Vec3 v) { return {-v.x, v.z, v.y}; }
Vec3 modelToSkyrim(Vec3 v) { return {-v.x, v.z, v.y}; }

bool configureRig(const std::string_view* names, const int* parents, const Xform* restLocal, int count, Rig* rig) {
    *rig = {};
    if (count < 1 || count > kMaxBones) return false;
    rig->count = count;
    for (int b = 0; b < count; ++b) {
        if (parents[b] < -1 || parents[b] >= b) return false;
        rig->parents[b] = parents[b];
    }
    rig->joints.fill(-1);
    rig->bones.fill(-1);
    for (int j = 0; j < kJoints; ++j) {
        if (!*kBones[j]) continue;
        for (int b = 0; b < count; ++b)
            if (names[b] == kBones[j]) {
                if (rig->bones[j] >= 0) return false;
                rig->bones[j] = b;
                rig->joints[b] = j;
            }
        if (rig->bones[j] < 0) return false;
    }
    for (int bone : rig->bones)
        for (int b = bone; b >= 0; b = rig->parents[b]) rig->required[b] = true;
    rig->restPos.resize(count);
    for (int b = 0; b < count; ++b) rig->restPos[b] = restLocal[b].pos;
    rig->restGlobal.resize(count);
    if (!globals(*rig, restLocal, rig->restGlobal.data())) return false;
    const auto& restG = rig->restGlobal;
    const Positions& stand = standPositions();

    int root = rig->bones[0];
    for (int bone : rig->bones) {
        if (bone < 0) continue;
        int a = root, b = bone;
        while (a != b && a >= 0 && b >= 0) (a > b ? a : b) = rig->parents[a > b ? a : b];
        if (a != b || a < 0) return false;
        root = a;
    }
    rig->bodyRoot = root;

    // Facing comes from the hip line: aligning the pelvis to the first spine
    // segment would read lumbar curvature as whole-body pitch.
    Vec3 sourceHips = skyrimToModel(restG[rig->bones[kLeftLeg]].pos - restG[rig->bones[kRightLeg]].pos);
    Vec3 targetHips = stand[kLeftLeg] - stand[kRightLeg];
    sourceHips.y = targetHips.y = 0;
    if (sourceHips.length() < 1e-4f || targetHips.length() < 1e-4f) return false;
    const float pelvisYaw = std::atan2(-sourceHips.z, sourceHips.x) - std::atan2(-targetHips.z, targetHips.x);
    // The two skeletons rest in different poses with differently oriented
    // joint frames, so each bone is calibrated by direction: the smallest
    // swing that lays the model's bone, as it lies in the stand, along this
    // skeleton's bone at rest. Animated rotations transfer on top of that.
    std::array<Quat, kJoints> swing;
    rig->footPitch = 0;
    swing[0] = Quat::rotY(pelvisYaw);
    for (int j = 0; j < kJoints; ++j) {
        if (parentOf(j) >= 0) swing[j] = swing[parentOf(j)];
        // A clavicle's rest direction is shoulder shape, not a pose
        // difference; aligning it widens the shoulders.
        if (j != 0 && !clavicle(j) && rig->bones[j] >= 0) {
            for (int child = j + 1; child < kJoints; ++child) {
                if (rig->bones[child] < 0) continue;
                int ancestor = parentOf(child);
                while (ancestor >= 0 && rig->bones[ancestor] < 0) ancestor = parentOf(ancestor);
                if (ancestor != j) continue;
                Vec3 source = skyrimToModel(restG[rig->bones[child]].pos - restG[rig->bones[j]].pos);
                Vec3 target = stand[child] - stand[j];
                if (source.length() < 1e-5f || target.length() < 1e-5f) return false;
                swing[j] = Quat::between(target.normalized(), source.normalized());
                // A foot is not laid along the other's: the two skeletons put
                // the ankle at different heights over the ball of the foot, and
                // a foot aligned from ankle to toe then stands on its heel with
                // the toes in the air. Both rest flat on the ground, so the
                // foot rests as this skeleton rests it and turns from there.
                if (j == kRightFoot || j == kLeftFoot) {
                    const float model = std::atan2(-target.y, std::hypot(target.x, target.z)), own = std::atan2(-source.y, std::hypot(source.x, source.z));
                    rig->footPitch += 0.5f * (own - model) * 180.0f / kPi;
                    swing[j] = swing[0];
                }
                break;
            }
        }
        rig->reference[j] = swing[j];
    }
    // One scale for everything: the ratio of leg lengths. Generated leg
    // geometry then fits this skeleton's legs without over-reaching.
    float skyrimLeg = 0, modelLeg = 0;
    for (int thigh : {kRightLeg, kLeftLeg}) {
        skyrimLeg += (restG[rig->bones[thigh + 1]].pos - restG[rig->bones[thigh]].pos).length() +
                     (restG[rig->bones[thigh + 2]].pos - restG[rig->bones[thigh + 1]].pos).length();
        modelLeg += offsetOf(thigh + 1).length() + offsetOf(thigh + 2).length();
    }
    if (!std::isfinite(skyrimLeg) || skyrimLeg < 0.01f) return false;
    rig->metresPerUnit = modelLeg / skyrimLeg;
    rig->ankleRest = 0.5f * (restG[rig->bones[kLeftFoot]].pos.z + restG[rig->bones[kRightFoot]].pos.z);
    rig->ok = true;
    return true;
}

bool supportsPoseCount(const Rig& rig, int count) {
    if (!rig.ok || count <= 0 || count > rig.count) return false;
    for (int j = 0; j < kJoints; ++j)
        if (rig.bones[j] >= count && j != kRightToe && j != kLeftToe) return false;
    return true;
}

bool skeletonGlobals(const Rig& rig, const Xform* local, Xform* global) { return globals(rig, local, global); }

bool toModel(const Rig& rig, const Xform* local, Pose* pose) {
    std::array<Xform, kMaxBones> current;
    if (!rig.ok || !globals(rig, local, current.data())) return false;
    const Pose& stand = standPose();
    for (int j = 0; j < kJoints; ++j) {
        const int b = rig.bones[j];
        if (b >= 0)
            pose->rot[j] = (basis(current[b].rot * rig.restGlobal[b].rot.conj()) * rig.reference[j] * stand.rot[j]).normalized();
        else  // carried by its parent the way it is in the stand
            pose->rot[j] = (pose->rot[parentOf(j)] * stand.rot[parentOf(j)].conj() * stand.rot[j]).normalized();
    }
    // The ground is tied by the ankles: this skeleton's reference-pose ankle
    // height is its planted height, as kPlantedAnkle is the model's.
    Vec3 hips = (current[rig.bones[kRightLeg]].pos + current[rig.bones[kLeftLeg]].pos) * 0.5f;
    hips.z -= rig.ankleRest;
    pose->root = skyrimToModel(hips) * rig.metresPerUnit + Vec3{0, kPlantedAnkle, 0} - pose->rot[kHips].rotate(hipOffset());
    return finite(*pose);
}

bool fromModel(const Rig& rig, const Pose& pose, Xform* local) {
    std::array<Xform, kMaxBones> current;
    if (!rig.ok || !finite(pose)) return false;
    for (int b = 0; b < rig.count; ++b)
        if (rig.held(b)) local[b].pos = rig.restPos[b];
    if (!globals(rig, local, current.data())) return false;
    const Pose& stand = standPose();
    const Positions positions = positionsOf(pose);
    for (int b = 0; b < rig.count; ++b) {
        const int j = rig.joints[b], p = rig.parents[b];
        // Clavicles keep the authored pose relative to the chest: shoulder
        // placement is character shape, and the arm is aligned by direction.
        if (j >= 0 && !clavicle(j)) {
            const Quat global = unbasis(pose.rot[j].normalized() * stand.rot[j].conj() * rig.reference[j].conj()) * rig.restGlobal[b].rot;
            local[b].rot = (p < 0 ? global : current[p].rot.conj() * global).normalized();
        }
        current[b] = p < 0 ? local[b] : compose(current[p], local[b]);
    }
    // Place the body by its hip centre, through the common ancestor of the
    // mapped bones: Skyrim's spine and pelvis are siblings, and moving the
    // pelvis alone tears them apart.
    const float toUnits = 1.0f / rig.metresPerUnit;
    const int root = rig.bodyRoot, parent = rig.parents[root];
    const int thighs[2] = {rig.bones[kRightLeg], rig.bones[kLeftLeg]};
    const Vec3 modelHips = (positions[kRightLeg] + positions[kLeftLeg]) * 0.5f;
    Vec3 target = modelToSkyrim(modelHips - Vec3{0, kPlantedAnkle, 0}) * toUnits;
    target.z += rig.ankleRest;
    const Vec3 shift = target - (current[thighs[0]].pos + current[thighs[1]].pos) * 0.5f;
    Vec3 position = current[root].pos + shift;
    if (parent >= 0) {
        const Xform& g = current[parent];
        if (!validScale(g.scale)) return false;
        position = g.rot.conj().rotate(position - g.pos);
        position = {position.x / g.scale.x, position.y / g.scale.y, position.z / g.scale.z};
    }
    if (!position.finite()) return false;
    local[root].pos = position;
    for (int b = root; b < rig.count; ++b) current[b] = rig.parents[b] < 0 ? local[b] : compose(current[rig.parents[b]], local[b]);
    // Legs: reproduce each generated hip-to-ankle vector on this skeleton's
    // own bone lengths. Rotation transfer alone leaves the ankle wherever
    // different proportions put it.
    for (int thighJoint : {kRightLeg, kLeftLeg}) {
        const int a = rig.bones[thighJoint], b = rig.bones[thighJoint + 1], c = rig.bones[thighJoint + 2];
        const int toe = rig.bones[thighJoint + 3];
        const Quat toeRotation = toe >= 0 ? current[toe].rot : Quat{};
        // The ankle is put where the model has it from the middle of the
        // hips, not from its own hip joint: on a skeleton whose hip joints
        // sit closer together than the model's the feet would otherwise
        // come in by the difference, and the legs pass through each other.
        const Vec3 hipsNow = (current[thighs[0]].pos + current[thighs[1]].pos) * 0.5f;
        const Vec3 ankle = hipsNow + modelToSkyrim(positions[thighJoint + 2] - modelHips) * toUnits;
        const Vec3 bend = modelToSkyrim(positions[thighJoint + 1] - positions[thighJoint]);
        Vec3 sole = positions[thighJoint + 3] - positions[thighJoint + 2];
        sole.y = 0;
        const float heading = headingOf(positions);
        const Vec3 forward = modelToSkyrim(Vec3{std::sin(heading), 0, std::cos(heading)} + (sole.length() > 0.02f ? sole.normalized() : Vec3{}));
        solveLeg(current.data(), a, b, c, ankle, bend, forward);
        local[a].rot = (current[rig.parents[a]].rot.conj() * current[a].rot).normalized();
        local[b].rot = (current[rig.parents[b]].rot.conj() * current[b].rot).normalized();
        local[c].rot = (current[rig.parents[c]].rot.conj() * current[c].rot).normalized();
        if (toe >= 0) local[toe].rot = (current[rig.parents[toe]].rot.conj() * toeRotation).normalized();
    }
    for (int b = 0; b < rig.count; ++b)
        if (rig.joints[b] >= 0 && !local[b].rot.finite()) return false;
    return true;
}

}  // namespace iw
