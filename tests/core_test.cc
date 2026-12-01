// Tests of the engine-independent core that need no model file: tensor
// coding, the walk controller against a stand-in model, styling, ground
// fitting and the Skyrim retarget on a synthetic skeleton.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "iw/controller.h"
#include "iw/ground.h"
#include "iw/posture.h"
#include "iw/retarget.h"
#include "iw/style.h"

using namespace iw;

static int failures = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            std::printf("FAILED %s:%d  %s\n", __FILE__, __LINE__, #x);   \
            ++failures;                                                  \
        }                                                                \
    } while (0)

static float angleBetween(Quat a, Quat b) {
    const Quat d = a.normalized().conj() * b.normalized();
    return 2 * std::atan2(Vec3{d.x, d.y, d.z}.length(), std::fabs(d.w));
}
static float apart(const Pose& a, const Pose& b) {
    const Positions p = positionsOf(a), q = positionsOf(b);
    float w = 0;
    for (int j = 0; j < kJoints; ++j) w = std::max(w, (p[j] - q[j]).length());
    return w;
}
static float worst(const Pose& a, const Pose& b) {
    float w = (a.root - b.root).length();
    for (int j = 0; j < kJoints; ++j) w = std::max(w, angleBetween(a.rot[j], b.rot[j]));
    return w;
}

// A stand-in for the model: slides the standing pose in a straight line from
// the last context pose to the first target, in the model's own frame.
static void slide(const Tensors& tensors, std::vector<float>* motions, int* tokens) {
    *tokens = kMinTokens;
    for (int t = kMinTokens; t <= kMaxTokens; ++t)
        if (tensors.allowedTokens[t - kMinTokens]) { *tokens = t; break; }
    motions->assign(kMotionFrames * kMotionValues, 0.0f);
    const float* target = tensors.globalRoot.data() + kContext * 5;
    const int frames = *tokens * 4;
    const Pose& stand = standPose();
    const Quat turn = Quat::rotY(kPi * 0.5f);  // the model's frame faces +X
    for (int f = 0; f < frames; ++f) {
        float* frame = motions->data() + f * kMotionValues;
        const float t = static_cast<float>(f - kBoundary) / kFps;  // the target is one horizon (1 s) away
        frame[0] = target[0] * t;
        frame[1] = stand.root.y;
        frame[2] = target[2] * t;
        for (int j = 0; j < kJoints; ++j) toCont6d(toMat(turn * stand.rot[j]), frame + 92 + j * 6);
        for (int i = 0; i < 4; ++i) frame[362 + i] = 1;
    }
}

static void coding() {
    std::array<Pose, kContext> context;
    std::array<Pose, kTargets> targets;
    const float yaw = 1.1f;
    const Vec2 at{3, -2}, step = headingDir(yaw) * (1.2f * kDt);
    for (int i = 0; i < kContext; ++i) context[i] = placed(standPose(), yaw, at + step * static_cast<float>(i - 3));
    for (int i = 0; i < kTargets; ++i) targets[i] = placed(standPose(), yaw, at + headingDir(yaw) * 1.2f);
    Tensors tensors;
    Alignment alignment;
    encode(context.data(), targets.data(), kTargets, false, 8, 14, &tensors, &alignment);
    // The last context pose sits on the origin facing +X, walking along +X.
    const float* root = tensors.globalRoot.data() + 3 * 5;
    CHECK(std::fabs(root[0]) < 1e-4f && std::fabs(root[2]) < 1e-4f);
    CHECK(std::fabs(root[3]) < 1e-3f && std::fabs(root[4] - 1) < 1e-3f);
    CHECK(std::fabs(tensors.localRoot[2 * 4 + 1] - 1.2f) < 1e-2f && std::fabs(tensors.localRoot[2 * 4 + 2]) < 1e-2f);
    CHECK(std::fabs(tensors.globalRoot[4 * 5] - 1.2f) < 1e-3f);
    for (int f = 0; f < kSlots; ++f) {
        CHECK(tensors.hasGlobalRoot[f] == 1);
        CHECK(tensors.hasPoses[f] == (f < kContext));
        CHECK(tensors.hasLocalRoot[f] == (f != 3 && f != 7));
    }
    int allowed = 0;
    for (int v : tensors.allowedTokens) allowed += v;
    CHECK(allowed == 7 && tensors.allowedTokens[2] && !tensors.allowedTokens[1]);

    // What the model is shown decodes back to the pose it was made from.
    std::vector<float> motions(kMotionFrames * kMotionValues, 0.0f);
    for (int f = 0; f < 32; ++f) {
        float* frame = motions.data() + f * kMotionValues;
        const float* pose = tensors.poses.data() + 3 * kPoseValues;
        frame[1] = tensors.globalRoot[3 * 5 + 1];
        for (int i = 0; i < kJoints * 6; ++i) frame[92 + i] = pose[87 + i];
    }
    std::vector<Pose> poses;
    std::vector<Contacts> contacts;
    CHECK(decode(motions.data(), 8, alignment, &poses, &contacts));
    CHECK(poses.size() == 26);
    CHECK(worst(poses[0], context[3]) < 2e-3f);
    CHECK(!decode(motions.data(), 5, alignment, &poses, &contacts));
    motions[10 * kMotionValues + 100] = std::nanf("");
    CHECK(!decode(motions.data(), 8, alignment, &poses, &contacts));
    motions[10 * kMotionValues + 100] = 0;

    // Endpoint correction starts exactly on the pose asked for and fades out.
    CHECK(decode(motions.data(), 8, alignment, &poses, &contacts));
    Pose start = poses[0];
    start.root.x += 0.03f;
    start.rot[kLeftArm] = Quat::axisAngle({1, 0, 0}, 0.2f) * start.rot[kLeftArm];
    const Pose lastBefore = poses.back();
    correctEndpoints(&poses, start, nullptr);
    CHECK(worst(poses[0], start) < 1e-3f);
    CHECK(worst(poses.back(), lastBefore) < 1e-3f);
}

static void walking() {
    Walker walker;
    walker.tuning.standSeconds = 1.0f;
    walker.tuning.horizon = 1.0f;  // what the stand-in model takes the target to be away
    struct Flight { Request request; std::vector<float> motions; int tokens; double due; };
    std::vector<Flight> flights;
    const float dt = 1.0f / 60;
    double now = 0;
    Vec2 capsule;
    Pose last = standPose();
    bool wasOwning = false;
    float worstStep = 0, facing = 0.4f;
    Vec2 startedAt;
    double ownedFrom = -1;
    for (int f = 0; f < 60 * 12; ++f, now += dt) {
        Input input;
        input.active = f < 60 * 11;
        input.facing = facing;
        input.move = f > 30 && f < 60 * 5 ? Vec2{0, 1} : Vec2{};
        walker.setInput(input);
        for (size_t i = 0; i < flights.size();) {
            if (flights[i].due > now) { ++i; continue; }
            walker.deliver(flights[i].request, flights[i].motions.data(), flights[i].tokens, now);
            flights.erase(flights.begin() + static_cast<std::ptrdiff_t>(i));
        }
        walker.update(now);
        Request request;
        if (walker.makeRequest(now, &request)) {
            Flight flight{request, {}, 0, now + 0.05};
            slide(request.tensors, &flight.motions, &flight.tokens);
            flights.push_back(std::move(flight));
        }
        // As in the game: the pose is shown after the controller has been asked.
        if (!walker.owning()) walker.observeNative(now, placed(standPose(), facing, capsule));
        if (walker.owning()) {
            const Pose pose = walker.sample(now);
            CHECK(finite(pose));
            if (!wasOwning) {
                startedAt = pose.rootXZ();
                ownedFrom = now;
                // Taking over continues the pose the game was showing. (The
                // stand-in sets off at full speed, and its answer took 50 ms.)
                CHECK((pose.rootXZ() - capsule).length() < 0.1f);
            } else {
                worstStep = std::max(worstStep, (pose.root - last.root).length());
            }
            last = pose;
            capsule = pose.rootXZ();
        }
        if (f == 60 * 4) {
            CHECK(walker.owning());
            // Walking the way it faces, near the speed asked.
            const Vec2 travelled = last.rootXZ() - startedAt;
            const float speed = travelled.length() / static_cast<float>(now - ownedFrom);
            CHECK(speed > 0.9f && speed < 1.7f);
            CHECK(travelled.normalized().dot(headingDir(facing)) > 0.98f);
            CHECK(std::fabs(walker.stats().asked - walker.tuning.forwardSpeed) < 1e-3f);
        }
        if (f == 60 * 8) {
            CHECK(!walker.owning());
            CHECK(std::string(walker.lastRelease()) == "standing still");
        }
        wasOwning = walker.owning();
    }
    CHECK(walker.stats().takeovers == 1);
    CHECK(walker.stats().generations > 4);
    CHECK(walker.stats().rejected == 0);
    CHECK(worstStep < 3.0f * dt);  // no jump where one clip hands to the next

    // Leaving walk mode hands the body back at once, and a late answer is ignored.
    walker.reset();
    now = 0;
    Request pending;
    bool asked = false;
    for (int f = 0; f < 30; ++f, now += dt) {
        Input input;
        input.active = true;
        input.move = {0, 1};
        walker.setInput(input);
        walker.update(now);
        if (!asked) asked = walker.makeRequest(now, &pending);
        walker.observeNative(now, standPose());
    }
    CHECK(asked && walker.state() == Walker::State::Pending);
    walker.setInput({});
    walker.update(now);
    CHECK(walker.state() == Walker::State::Native);
    std::vector<float> motions;
    int tokens = 0;
    slide(pending.tensors, &motions, &tokens);
    walker.deliver(pending, motions.data(), tokens, now);
    CHECK(!walker.owning());

    // A clip that is not a pose is refused.
    walker.reset();
    now = 0;
    asked = false;
    for (int f = 0; f < 30; ++f, now += dt) {
        Input input;
        input.active = true;
        input.move = {0, 1};
        walker.setInput(input);
        walker.update(now);
        if (!asked) asked = walker.makeRequest(now, &pending);
        walker.observeNative(now, standPose());
    }
    slide(pending.tensors, &motions, &tokens);
    motions[20 * kMotionValues + 1] = 9;  // hips nine metres up
    walker.deliver(pending, motions.data(), tokens, now);
    CHECK(!walker.owning() && walker.stats().rejected == 1);
}

static void legs() {
    Pose pose = standPose();
    const Positions before = positionsOf(pose);
    for (int side = 0; side < 2; ++side) {
        const int thigh = side ? kRightLeg : kLeftLeg;
        const Vec3 target = before[thigh + 2] + Vec3{0.05f, 0.2f, 0.15f};
        const Quat foot = pose.rot[thigh + 2];
        solveLeg(&pose, side, target);
        const Positions after = positionsOf(pose);
        CHECK((after[thigh + 2] - target).length() < 2e-3f);
        CHECK(angleBetween(foot, pose.rot[thigh + 2]) < 1e-3f);
        CHECK(after[thigh + 1].z > after[thigh].z);  // the knee bends forward
        CHECK(kneeAngle(after, side) < 170);
    }
}

static void styling() {
    Stylist stylist;
    StyleTuning tuning;
    tuning.amount = 0;
    const Pose stand = standPose();
    CHECK(worst(stylist.apply(stand, {}, 1.0f / 60, tuning), stand) < 1e-4f);

    // Walking on the spot: each foot is lifted, carried and set down in turn.
    // The styled feet land closer together, and a planted foot stays put.
    tuning.amount = 1;
    stylist.reset();
    const Positions base = positionsOf(stand);
    float gapPlain = 0, gapStyled = 0, slid = 0;
    Vec3 planted[2];
    int count = 0;
    for (int f = 0; f < 600; ++f) {
        const float phase = static_cast<float>(f) / 60 * 2 * kPi;  // one stride a second
        Pose pose = stand;
        pose.root.z = 0.8f * static_cast<float>(f) / 60;
        pose.root.y -= 0.06f;  // knees soft enough that every step is within reach
        Vec3 ankle[2];
        for (int side = 0; side < 2; ++side) {
            const float p = phase + (side ? kPi : 0.0f);
            const int foot = side ? kRightFoot : kLeftFoot;
            // Stance: the foot stays on the ground while the hips pass over; swing: it is carried forward.
            const float cycle = p / (2 * kPi) - std::floor(p / (2 * kPi));
            const bool stance = cycle < 0.6f;
            const float along = stance ? 0.24f - 0.8f * cycle : -0.24f + 1.2f * (cycle - 0.6f);
            ankle[side] = {base[foot].x, base[foot].y + (stance ? 0.0f : 0.08f * std::sin((cycle - 0.6f) / 0.4f * kPi)), pose.root.z + along};
            solveLeg(&pose, side, ankle[side]);
        }
        const Pose styled = stylist.apply(pose, {0, 0.8f}, 1.0f / 60, tuning);
        CHECK(finite(styled));
        if (f < 300) continue;
        const Positions a = positionsOf(pose), b = positionsOf(styled);
        gapPlain += std::fabs(a[kLeftFoot].x - a[kRightFoot].x);
        gapStyled += std::fabs(b[kLeftFoot].x - b[kRightFoot].x);
        ++count;
        for (int side = 0; side < 2; ++side) {
            const float p = phase + (side ? kPi : 0.0f);
            const float cycle = p / (2 * kPi) - std::floor(p / (2 * kPi));
            const int foot = side ? kRightFoot : kLeftFoot;
            if (cycle > 0.1f && cycle < 0.5f) slid = std::max(slid, (b[foot] - planted[side]).length());
            if (cycle <= 0.1f || cycle >= 0.5f) planted[side] = b[foot];
        }
    }
    gapPlain /= static_cast<float>(count);
    gapStyled /= static_cast<float>(count);
    std::printf("styled walk: ankle gap %.3f -> %.3f m, planted foot slid %.4f m\n", gapPlain, gapStyled, slid);
    CHECK(gapStyled < gapPlain - 0.05f);
    CHECK(gapStyled > 0.05f);     // never crossing over
    CHECK(slid < 0.012f);
    CHECK(std::fabs(stylist.lastDrop()) <= tuning.hipDrop + 0.1f);

    // Standing: the feet do not creep together under a still body.
    stylist.reset();
    Pose first = stylist.apply(stand, {}, 1.0f / 60, tuning), later = first;
    for (int f = 0; f < 240; ++f) later = stylist.apply(stand, {}, 1.0f / 60, tuning);
    const Positions a = positionsOf(first), b = positionsOf(later);
    for (int foot : {kLeftFoot, kRightFoot}) CHECK((a[foot] - b[foot]).length() < 0.01f);
}

static void ground() {
    FootGround feet;
    const Pose stand = standPose();
    FootHeights flat;
    Pose out = stand;
    for (int f = 0; f < 120; ++f) out = feet.apply(stand, flat, 1.0f / 60, 1.0f);
    CHECK(apart(out, stand) < 6e-3f);  // a leg is never left quite straight

    // The left foot's ground is 15 cm up: that foot rises and its knee bends, the other stays.
    FootHeights step;
    step.ankle[0] = step.toe[0] = 0.15f;
    for (int f = 0; f < 240; ++f) out = feet.apply(stand, step, 1.0f / 60, 1.0f);
    const Positions a = positionsOf(stand), b = positionsOf(out);
    CHECK(std::fabs(b[kLeftFoot].y - a[kLeftFoot].y - 0.15f) < 0.02f);
    CHECK(std::fabs(b[kRightFoot].y - a[kRightFoot].y) < 0.02f);
    CHECK(kneeAngle(b, 0) < kneeAngle(a, 0) - 5);

    // The right foot's ground is 15 cm down: the hips come down so it reaches.
    feet.reset();
    FootHeights drop;
    drop.ankle[1] = drop.toe[1] = -0.15f;
    for (int f = 0; f < 240; ++f) out = feet.apply(stand, drop, 1.0f / 60, 1.0f);
    const Positions c = positionsOf(out);
    CHECK(c[kHips].y < a[kHips].y - 0.1f);
    CHECK(std::fabs(c[kRightFoot].y - a[kRightFoot].y + 0.15f) < 0.02f);
    CHECK(std::fabs(c[kLeftFoot].y - a[kLeftFoot].y) < 0.02f);

    // Strength 0 switches it off.
    feet.reset();
    for (int f = 0; f < 60; ++f) out = feet.apply(stand, step, 1.0f / 60, 0.0f);
    CHECK(worst(out, stand) < 2e-3f);

    // A slope is found from the heights the capsule passes over.
    GroundSlope slope;
    for (int f = 0; f < 240; ++f) {
        const float z = 1.2f * static_cast<float>(f) / 60;
        slope.add({0, z}, 0.2f * z, 1.0f / 60);
    }
    CHECK(std::fabs(slope.gradient().z - 0.2f) < 0.03f && std::fabs(slope.gradient().x) < 0.03f);
}

// A skeleton in Skyrim's axes and units: the model's proportions (or odd
// ones), a rest pose unlike the model's stand, the root / COM split with
// spine and pelvis as siblings, and arbitrary bone frames.
struct Skeleton {
    std::vector<std::string> names;
    std::vector<int> parents;
    std::vector<Xform> rest;
    std::array<int, kJoints> bone{};
    Rig rig;
    bool ok = false;
};
static Skeleton makeSkeleton(bool odd, float unit = 70.0f) {
    static const char* kNames[kJoints] = {
        "NPC Pelvis [Pelv]", "NPC Spine [Spn0]", "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]", "NPC Neck [Neck]", "",
        "NPC Head [Head]", "", "", "", "NPC L Clavicle [LClv]", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]",
        "NPC L Hand [LHnd]", "", "", "NPC R Clavicle [RClv]", "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]",
        "NPC R Hand [RHnd]", "", "", "NPC L Thigh [LThg]", "NPC L Calf [LClf]", "NPC L Foot [Lft ]", "NPC L Toe0 [LToe]",
        "NPC R Thigh [RThg]", "NPC R Calf [RClf]", "NPC R Foot [Rft ]", "NPC R Toe0 [RToe]"};
    Skeleton s;
    s.names = {"NPC Root [Root]", "NPC COM [COM ]"};
    s.parents = {-1, 0};
    s.rest.resize(2);
    s.bone.fill(-1);
    // The rest pose: the stand with the arms raised 40 degrees to the side.
    Pose rest = standPose();
    for (int side = 0; side < 2; ++side) {
        const int arm = side ? kRightArm : kLeftArm;
        const Quat raise = Quat::axisAngle({0, 0, 1}, side ? -0.7f : 0.7f);
        for (int j = arm; j <= arm + 4; ++j) rest.rot[j] = raise * rest.rot[j];
    }
    const Positions positions = positionsOf(rest);
    std::vector<Xform> global(2);
    for (int j = 0; j < kJoints; ++j) {
        if (!*kNames[j]) continue;
        int p = parentOf(j);
        while (p >= 0 && s.bone[p] < 0) p = parentOf(p);
        const int parent = p < 0 || j == kSpine1 ? 1 : s.bone[p];
        Xform g;
        g.pos = modelToSkyrim(positions[j]) * unit;
        g.rot = Quat::axisAngle(Vec3{0.3f, 1, 0.2f * static_cast<float>(j)}.normalized(), 0.5f + 0.1f * static_cast<float>(j));
        Xform l;
        l.rot = global[parent].rot.conj() * g.rot;
        l.pos = global[parent].rot.conj().rotate(g.pos - global[parent].pos);
        s.bone[j] = static_cast<int>(s.names.size());
        s.names.push_back(kNames[j]);
        s.parents.push_back(parent);
        s.rest.push_back(l);
        global.push_back(g);
    }
    if (odd)  // long thigh, short calf
        for (int thigh : {kLeftLeg, kRightLeg}) {
            s.rest[s.bone[thigh + 1]].pos = s.rest[s.bone[thigh + 1]].pos * 1.2f;
            s.rest[s.bone[thigh + 2]].pos = s.rest[s.bone[thigh + 2]].pos * 0.85f;
        }
    std::vector<std::string_view> views(s.names.begin(), s.names.end());
    s.ok = configureRig(views.data(), s.parents.data(), s.rest.data(), static_cast<int>(s.names.size()), &s.rig);
    return s;
}

// A mid-stride pose: stand with the legs swung and the knees bent.
static Pose stride() {
    Pose pose = placed(standPose(), 0.6f, {0.4f, -0.2f});
    const Positions p = positionsOf(pose);
    solveLeg(&pose, 0, p[kLeftFoot] + Vec3{0.1f, 0.06f, 0.25f});
    solveLeg(&pose, 1, p[kRightFoot] + Vec3{-0.05f, 0.02f, -0.2f});
    for (int j = kLeftArm; j <= kLeftMiddleEnd; ++j) pose.rot[j] = Quat::axisAngle({1, 0, 0}, 0.4f) * pose.rot[j];
    for (int j = kChest; j <= kRightMiddleEnd; ++j) pose.rot[j] = Quat::rotY(0.15f) * pose.rot[j];
    return pose;
}

static void retarget() {
    Skeleton s = makeSkeleton(false);
    CHECK(s.ok);
    if (!s.ok) return;
    CHECK(std::fabs(s.rig.metresPerUnit - 1.0f / 70) < 1e-5f);
    CHECK(s.rig.bodyRoot == 1);
    const int count = static_cast<int>(s.names.size());
    CHECK(supportsPoseCount(s.rig, count) && supportsPoseCount(s.rig, count - 1) && !supportsPoseCount(s.rig, 5));

    // Same proportions: what goes in comes back, joint for joint.
    const Pose want = stride();
    std::vector<Xform> local = s.rest;
    CHECK(fromModel(s.rig, want, local.data()));
    Pose back;
    CHECK(toModel(s.rig, local.data(), &back));
    const Positions a = positionsOf(want), b = positionsOf(back);
    for (int j : {kHips, kChest, kHead, kLeftForeArm, kLeftHand, kRightHand, kLeftShin, kLeftFoot, kLeftToe, kRightShin, kRightFoot, kRightToe})
        CHECK((a[j] - b[j]).length() < 0.02f);
    for (int j : {kHips, kChest, kHead, kLeftArm, kLeftForeArm, kLeftFoot, kRightFoot}) CHECK(angleBetween(want.rot[j], back.rot[j]) < 0.03f);
    // And the skeleton really is where the model put it, in the game's axes.
    std::vector<Xform> global(count);
    CHECK(skeletonGlobals(s.rig, local.data(), global.data()));
    for (int j : {kLeftFoot, kRightFoot, kLeftHand, kHead}) {
        const Vec3 expect = modelToSkyrim(a[j]) * 70.0f;
        CHECK((global[s.bone[j]].pos - expect).length() < 1.5f);
    }
    // The game's own rest pose reads as a standing pose facing forward.
    Pose rest;
    CHECK(toModel(s.rig, s.rest.data(), &rest));
    CHECK(std::fabs(headingOf(rest)) < 0.02f);
    CHECK(std::fabs(rest.root.y - standPose().root.y) < 0.01f);

    // Other proportions: the hip-to-ankle vectors are kept, on this skeleton's own bone lengths.
    Skeleton odd = makeSkeleton(true);
    CHECK(odd.ok);
    if (!odd.ok) return;
    local = odd.rest;
    CHECK(fromModel(odd.rig, want, local.data()));
    CHECK(skeletonGlobals(odd.rig, local.data(), global.data()));
    for (int thigh : {kLeftLeg, kRightLeg}) {
        const Vec3 expect = modelToSkyrim(a[thigh + 2] - a[thigh]) * (1 / odd.rig.metresPerUnit);
        const Vec3 got = global[odd.bone[thigh + 2]].pos - global[odd.bone[thigh]].pos;
        CHECK((got - expect).length() < 0.02f * expect.length());
        const float calf = (global[odd.bone[thigh + 2]].pos - global[odd.bone[thigh + 1]].pos).length();
        CHECK(std::fabs(calf - odd.rest[odd.bone[thigh + 2]].pos.length()) < 0.01f * calf);
    }
    // Untouched: every translation but the body root's.
    for (int b = 0; b < count; ++b)
        if (b != odd.rig.bodyRoot) CHECK((local[b].pos - odd.rest[b].pos).length() < 1e-4f);

    // A skeleton missing a mapped bone is refused.
    std::vector<std::string_view> views(s.names.begin(), s.names.end());
    views[s.bone[kLeftShin]] = "something else";
    Rig rig;
    CHECK(!configureRig(views.data(), s.parents.data(), s.rest.data(), count, &rig));
}

// Carriage: a crouch lowers the hips and leaves the feet alone, hills cost
// pace, and a reach puts the hand on the thing with the feet where they were.
void carriage() {
    const Pose stand = standPose();
    const Positions before = positionsOf(stand);
    Posture posture;
    PostureTuning tuning;
    tuning.slope = 2.0f;
    tuning.lean = 10.0f;
    tuning.legsApart = 0;
    PostureInput input;
    input.crouch = true;
    Pose crouched = stand;
    for (int i = 0; i < 120; ++i) crouched = posture.apply(stand, input, 1.0f / 60, tuning);
    const Positions low = positionsOf(crouched);
    CHECK(finite(crouched));
    CHECK(std::fabs((before[kHips].y - low[kHips].y) - tuning.crouchDepth) < 0.03f);
    for (int foot : {kLeftFoot, kRightFoot}) CHECK((low[foot] - before[foot]).length() < 0.005f);
    CHECK(torsoTilt(low) > 10 && low[kHead].y < before[kHead].y - 0.15f);
    for (int side = 0; side < 2; ++side) CHECK(kneeAngle(low, side) < 150);

    CHECK(slopePace(0, 1) == 1.0f && slopePace(0.3f, 1) < 0.85f && slopePace(-0.3f, 1) < 0.95f && slopePace(-0.3f, 1) > slopePace(0.3f, 1));
    CHECK(slopePace(0.3f, 0) == 1.0f);
    Posture hill;
    PostureInput climbing;
    climbing.velocity = {0, 1.2f};
    climbing.slope = 0.3f;
    Pose leaning = stand;
    for (int i = 0; i < 240; ++i) leaning = hill.apply(stand, climbing, 1.0f / 60, tuning);
    CHECK(hill.lastLean() > 10 && positionsOf(leaning)[kHead].z > before[kHead].z + 0.05f);

    for (const Vec3 object : {Vec3{-0.15f, 0.03f, 0.35f}, Vec3{0.2f, 0.4f, 0.4f}, Vec3{-0.1f, 0.9f, 0.45f}}) {
        int hand = -1;
        const Pose reach = reachPose(stand, object, &hand);
        const Positions p = positionsOf(reach);
        CHECK(finite(reach) && hand == (object.x > 0.04f ? 0 : 1));
        CHECK((p[hand ? kRightHand : kLeftHand] - (object + Vec3{0, 0.04f, 0})).length() < 0.03f);
        for (int foot : {kLeftFoot, kRightFoot}) CHECK((p[foot] - before[foot]).length() < 0.005f);
        CHECK(p[kHips].y > 0.3f && kneeAngle(p, 0) > 25 && kneeAngle(p, 1) > 25);
    }
    std::printf("carriage: crouch lowers hips %.2f m, climb leans %.0f degrees\n", before[kHips].y - low[kHips].y, hill.lastLean());
}

// The target poses: read back as written, blended by speed, and moving at the speed asked for.
static void targets() {
    static const char* names[] = {"stand", "walk", "jog", "run", "idle", "forward", "backward", "left", "right",
                                  "crouch", "crouchfwd", "crouchback", "crouchleft", "crouchright"};
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "iw_core_test_targets.bin";
    {
        std::ofstream file(path, std::ios::binary);
        const std::int32_t count = 14;
        file.write("IWT1", 4).write(reinterpret_cast<const char*>(&count), 4);
        for (int n = 0; n < count; ++n) {
            char name[24] = {};
            std::snprintf(name, sizeof name, "%s", names[n]);
            const float speed = 0;
            file.write(name, 24).write(reinterpret_cast<const char*>(&speed), 4);
            // Each entry travels its own way at 1.5 m/s, hips at a height that names it.
            const Vec2 way = n == 6 || n == 11 ? Vec2{0, -1} : n == 7 || n == 12 ? Vec2{1, 0} : n == 8 || n == 13 ? Vec2{-1, 0} : Vec2{0, 1};
            const bool still = n == 0 || n == 4 || n == 9;
            for (int i = 0; i < kTargets; ++i) {
                Pose pose = standPose();
                pose.root = {way.x * 0.05f * i * !still, 0.5f + 0.01f * n, way.z * 0.05f * i * !still};
                file.write(reinterpret_cast<const char*>(&pose.root), 12);
                for (const Quat& q : pose.rot) file.write(reinterpret_cast<const char*>(&q), 16);
            }
        }
    }
    TargetBank bank;
    std::string why;
    CHECK(bank.load(path, &why));  // target poses load
    std::filesystem::remove(path);
    TargetBank none;
    CHECK(!none.load(path, &why) && !none.loaded());  // a missing target file is reported
    const TargetTuning tuning;
    auto near = [](float a, float b, float within) { return std::fabs(a - b) <= within; };
    auto travel = [](const TargetBank::Four& f) { return (f[kTargets - 1].rootXZ() - f[0].rootXZ()) * (1.0f / ((kTargets - 1) * kDt)); };
    TargetBank::Four four;
    // Standing, walking, between jog and run: the poses blended, the speed as asked.
    CHECK(bank.poses({0, 0}, false, tuning, &four) && travel(four).length() < 1e-4f && near(four[0].root.y, 0.50f, 1e-4f));  // standing target stands
    CHECK(bank.poses({0, tuning.walkAt}, false, tuning, &four) && near(four[0].root.y, 0.51f, 1e-4f));  // the walk pose is whole at walking speed
    CHECK(near(travel(four).z, tuning.walkAt, 1e-3f) && std::fabs(travel(four).x) < 1e-3f);  // and travels at it
    const float between = (tuning.jogAt + tuning.runAt) / 2;
    CHECK(bank.poses({0, between}, false, tuning, &four) && near(four[0].root.y, 0.525f, 1e-4f) && near(travel(four).z, between, 1e-3f));  // jog and run blend by speed
    // A little aside is still ahead, heading the way the travel goes.
    CHECK(bank.poses({0.3f, 1.2f}, false, tuning, &four) && near(travel(four).x, 0.3f, 1e-3f) && near(travel(four).z, 1.2f, 1e-3f));  // travel a little aside keeps the forward poses
    // Sideways at a walk there is no fitting clip; at a run there is.
    CHECK(!bank.poses({1.0f, 0}, false, tuning, &four));  // a sideways walk is left to the model
    CHECK(bank.poses({2.5f, 0}, false, tuning, &four) && near(travel(four).x, 2.5f, 1e-3f));  // a sideways run has its poses
    CHECK(bank.poses({0, -1.0f}, true, tuning, &four) && near(travel(four).z, -1.0f, 1e-3f) && four[0].root.y > 0.59f);  // crouched poses at any speed
    const TargetBank::Four turned = placedTargets(four, kPi / 2, {3, 4});
    CHECK(near(turned[0].root.x, 3, 1e-4f) && near(turned[0].root.z, 4, 1e-4f) && near(travel(turned).x, -1.0f, 1e-3f));  // targets are placed and turned together
}

int main() {
    coding();
    walking();
    legs();
    styling();
    ground();
    retarget();
    carriage();
    targets();
    if (failures) return std::printf("%d checks failed\n", failures), 1;
    std::printf("all core tests passed\n");
    return 0;
}
