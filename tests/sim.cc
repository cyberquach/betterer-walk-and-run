// Runs the walk controller against the real model, off line: a scripted
// player, a simulated capsule and ground, and the same pose pipeline the
// plugin runs every frame. Prints what a person would otherwise have to
// judge by eye, and can dump every frame for tools/view.py.
//
//   sim MODEL.onnx LIBONNXRUNTIME [--latency S] [--ground flat|ramp|stairs]
//       [--style A] [--fps N] [--script NAME] [--dump FILE] [--check IN OUT]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "iw/controller.h"
#include "iw/ground.h"
#include "iw/runtime.h"
#include "iw/posture.h"
#include "iw/style.h"

using namespace iw;

namespace {

struct Segment {
    const char* name;
    float seconds;
    Vec2 move;       // x right, z forward
    float facing;    // degrees
};

// What a player does in a minute of walking about.
const std::vector<Segment> kTour = {
    {"stand", 0.6f, {0, 0}, 0},        {"forward", 6.0f, {0, 1}, 0},     {"stop", 2.5f, {0, 0}, 0},
    {"forward", 3.0f, {0, 1}, 0},      {"turn left 90", 4.0f, {0, 1}, 90}, {"strafe right", 4.0f, {1, 0}, 90},
    {"strafe left", 4.0f, {-1, 0}, 90}, {"backward", 4.0f, {0, -1}, 90},  {"diagonal", 4.0f, {0.7f, 0.7f}, 90},
    {"turn right 180", 5.0f, {0, 1}, -90}, {"stop", 6.0f, {0, 0}, -90},
};
// Running, as the always-on mode does when the game is in run mode.
const std::vector<Segment> kRun = {{"stand", 0.6f, {0, 0}, 0}, {"run forward", 8.0f, {0, 1}, 0}, {"run turn 90", 4.0f, {0, 1}, 90},
                                   {"run strafe", 4.0f, {1, 0}, 90}, {"run back", 4.0f, {0, -1}, 90}, {"forward", 4.0f, {0, 1}, 90},
                                   {"run forward", 4.0f, {0, 1}, 90}, {"stop", 3.0f, {0, 0}, 90}};
// Walk up to something on the ground, pick it up, walk on.
const std::vector<Segment> kReach = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"stop", 1.5f, {0, 0}, 0},
                                     {"reach", 1.4f, {0, 0}, 0}, {"stop", 2.0f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}};
// Sneaking, falling and landing, as the game's animation would show them.
const std::vector<Segment> kSneak = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"sneak forward", 6.0f, {0, 1}, 0},
                                     {"sneak stop", 3.0f, {0, 0}, 0}, {"sneak turn 90", 4.0f, {0, 1}, 90}, {"forward", 4.0f, {0, 1}, 90}};
const std::vector<Segment> kFall = {{"stand", 0.6f, {0, 0}, 0}, {"run forward", 4.0f, {0, 1}, 0}, {"fall", 1.2f, {0, 1}, 0},
                                    {"run forward", 3.0f, {0, 1}, 0}, {"stop", 2.0f, {0, 0}, 0}, {"fall", 1.5f, {0, 0}, 0}, {"stop", 3.0f, {0, 0}, 0}};
const std::vector<Segment> kForwardRun = {{"stand", 0.6f, {0, 0}, 0}, {"run forward", 14.0f, {0, 1}, 0}, {"stop", 3.0f, {0, 0}, 0}};
const std::vector<Segment> kForward = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 12.0f, {0, 1}, 0}, {"stop", 3.0f, {0, 0}, 0}};
// Mouse steering: the facing sweeps while walking.
const std::vector<Segment> kSteer = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"sweep", 8.0f, {0, 1}, 360}, {"forward", 3.0f, {0, 1}, 360}};

float terrain(const std::string& kind, Vec2 at) {
    if (kind == "ramp") return at.z > 2 ? 0.25f * (at.z - 2) : 0;  // 25% grade from two metres on
    if (kind == "stairs") return at.z > 2 ? 0.17f * std::floor((at.z - 2) / 0.30f + 1) : 0;  // 17 cm risers, 30 cm treads
    return 0;
}

// Stand-ins for the game's animations, in the actor's frame at 30 Hz. The real
// ones are hand made; these are the model's own walk and run, recorded, and
// poses made from them, which is enough to test that a clip arrives in the
// pose it is given.
std::vector<Pose> record(Runtime& runtime, float speed) {
    Walker walker;
    walker.tuning.guided = false;
    walker.tuning.forwardSpeed = speed;
    std::vector<Pose> cycle;
    Vec2 capsule;
    const float dt = 1.0f / 60;
    double now = 0;
    for (int f = 0; f < 60 * 7; ++f, now += dt) {
        Input input;
        input.move = {0, 1};
        input.active = true;
        walker.setInput(input);
        walker.update(now);
        Request request;
        if (walker.makeRequest(now, &request)) {
            std::vector<float> motions;
            int tokens = 0;
            if (runtime.generate(request.tensors, &motions, &tokens)) walker.deliver(request, motions.data(), tokens, now);
            else walker.failed(request, now);
        }
        if (!walker.owning()) {
            walker.observeNative(now, placed(standPose(), 0, capsule));
            continue;
        }
        Pose pose = walker.sample(now);
        capsule = capsule + (walker.velocity(now) + (pose.rootXZ() - capsule) * 4.0f) * dt;
        if (now > 3.5 && f % 2 == 0) {
            pose.root.x = pose.root.z = 0;
            cycle.push_back(pose);
        }
    }
    return cycle;
}

Pose crouched(const Pose& pose) {
    Posture posture;
    PostureTuning tuning;
    tuning.crouchDepth = 0.22f;
    tuning.crouchLean = 26;
    PostureInput in;
    in.crouch = true;
    Pose out = pose;
    for (int i = 0; i < 120; ++i) out = posture.apply(pose, in, 1.0f / 30, tuning);
    return out;
}

// Falling: arms out and up, legs drawn up a little.
Pose falling() {
    Pose pose = standPose();
    const Positions p = positionsOf(pose);
    for (int side = 0; side < 2; ++side) {
        const float out = side ? -1.0f : 1.0f;
        solveArm(&pose, side, p[side ? kRightShoulder : kLeftShoulder] + Vec3{out * 0.42f, 0.12f, 0.18f});
        solveLeg(&pose, side, p[side ? kRightFoot : kLeftFoot] + Vec3{0, 0.16f, side ? 0.12f : -0.1f});
    }
    return pose;
}

struct Pending {
    Request request;
    std::vector<float> motions;
    int tokens = 0;
    double due = 0;
    bool ok = false;
};

void writePose(std::ofstream& out, const Pose& pose) {
    const Positions p = positionsOf(pose);
    out.write(reinterpret_cast<const char*>(p.data()), sizeof(Vec3) * kJoints);
}

int check(Runtime& runtime, const char* in, const char* outPath) {
    // Eight poses in (hip position, then 30 rotations w x y z); the tensors,
    // the token count and the decoded clip out, for tools/check_core.py.
    std::ifstream file(in, std::ios::binary);
    std::array<Pose, 8> poses;
    for (Pose& pose : poses) {
        float v[3 + kJoints * 4];
        file.read(reinterpret_cast<char*>(v), sizeof(v));
        pose.root = {v[0], v[1], v[2]};
        for (int j = 0; j < kJoints; ++j) pose.rot[j] = {v[3 + j * 4], v[4 + j * 4], v[5 + j * 4], v[6 + j * 4]};
    }
    if (!file) return std::printf("cannot read %s\n", in), 1;
    Tensors tensors;
    Alignment alignment;
    encode(poses.data(), poses.data() + 4, 4, false, 8, 14, &tensors, &alignment);
    std::vector<float> motions;
    int tokens = 0;
    if (!runtime.generate(tensors, &motions, &tokens)) return std::printf("%s\n", runtime.status().c_str()), 1;
    std::vector<Pose> clip;
    std::vector<Contacts> contacts;
    if (!decode(motions.data(), tokens, alignment, &clip, &contacts)) return std::printf("decode failed\n"), 1;
    correctEndpoints(&clip, poses[3], nullptr);
    std::ofstream out(outPath, std::ios::binary);
    auto put = [&](const void* data, size_t bytes) { out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)); };
    put(tensors.globalRoot.data(), sizeof(tensors.globalRoot));
    put(tensors.localRoot.data(), sizeof(tensors.localRoot));
    put(tensors.poses.data(), sizeof(tensors.poses));
    put(tensors.hasGlobalRoot.data(), sizeof(tensors.hasGlobalRoot));
    put(tensors.hasLocalRoot.data(), sizeof(tensors.hasLocalRoot));
    put(tensors.hasPoses.data(), sizeof(tensors.hasPoses));
    put(tensors.allowedTokens.data(), sizeof(tensors.allowedTokens));
    const std::int32_t count[2] = {tokens, static_cast<std::int32_t>(clip.size())};
    put(count, sizeof(count));
    for (const Pose& pose : clip) {
        put(&pose.root, sizeof(Vec3));
        put(pose.rot.data(), sizeof(Quat) * kJoints);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return std::printf("usage: sim MODEL.onnx LIBONNXRUNTIME [options]\n"), 2;
    float latency = 0.02f, styleAmount = 1.0f, fps = 60, runSpeed = 3.7f;
    bool crouch = false, hunched = false, guide = true, always = false;
    float gameSpeed = 0;
    Tuning walker0;
    std::string ground = "flat", script = "tour", dump;
    const char *checkIn = nullptr, *checkOut = nullptr;
    int threads = 4;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--latency") latency = std::stof(next());
        else if (a == "--style") styleAmount = std::stof(next());
        else if (a == "--fps") fps = std::stof(next());
        else if (a == "--run-speed") runSpeed = std::stof(next());
        else if (a == "--crouch") crouch = true;
        else if (a == "--hunched") hunched = true;
        else if (a == "--no-guide") guide = false;
        else if (a == "--always") always = true;
        else if (a == "--game-speed") gameSpeed = std::stof(next());
        else if (a == "--max-rate") walker0.maxRate = std::stof(next());
        else if (a == "--top") walker0.topForward = std::stof(next());
        else if (a == "--no-key") walker0.keyPose = false;
        else if (a == "--adapt") walker0.adaptPace = true;
        else if (a == "--accel") { walker0.accelHalflife = std::stof(next()); walker0.decelHalflife = walker0.accelHalflife * 0.67f; }
        else if (a == "--ground") ground = next();
        else if (a == "--script") script = next();
        else if (a == "--dump") dump = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--check") { checkIn = next(); checkOut = next(); }
        else return std::printf("unknown option %s\n", a.c_str()), 2;
    }
    Runtime runtime;
    if (!runtime.load(argv[1], argv[2], false, 0, false, threads)) return std::printf("%s\n", runtime.status().c_str()), 1;
    if (checkIn) return check(runtime, checkIn, checkOut);

    const std::vector<Segment>& segments = script == "forward" ? kForward : script == "steer" ? kSteer : script == "run" ? kRun : script == "reach" ? kReach : script == "forwardrun" ? kForwardRun : script == "sneak" ? kSneak : script == "fall" ? kFall : kTour;
    Walker walker;
    walker.tuning = walker0;
    walker.tuning.guided = guide;
    // Kinds of animation the "game" plays: idle, walk, run, sneak idle, sneak walk, fall.
    std::vector<Pose> cycles[6];
    if (guide) {
        cycles[0] = {standPose()};
        cycles[1] = record(runtime, 1.3f);
        cycles[2] = record(runtime, 3.4f);
        cycles[3] = {crouched(standPose())};
        for (const Pose& pose : cycles[1]) cycles[4].push_back(crouched(pose));
        cycles[5] = {falling()};
        std::printf("stand-in animations: walk %zu frames, run %zu frames\n", cycles[1].size(), cycles[2].size());
    }
    Stylist stylist;
    FootGround feet;
    Posture posture;
    PostureTuning carriage;
    const Tuning walking;
    float handMiss = -1, reachLow = 9, reachSlide = 0;
    int reachHand = 1;
    StyleTuning style;
    style.amount = styleAmount;
    std::ofstream out;
    if (!dump.empty()) out.open(dump, std::ios::binary);

    const float dt = 1.0f / fps;
    double now = 0;
    Vec2 capsule;
    float capsuleHeight = 0;
    std::vector<Pending> flights;
    double modelMs = 0;
    int runs = 0;
    float previousFacing = 0;
    std::printf("%-16s %6s %6s %7s %7s %6s %6s %6s %6s %6s %5s %5s\n", "segment", "asked", "moved", "heading", "gap cm", "slide", "knee-", "knee+", "hips", "float", "tilt", "gens");

    for (const Segment& segment : segments) {
        const int frames = static_cast<int>(segment.seconds * fps);
        // Per-segment measurements, over its second half so starts and stops do not blur them.
        float moved = 0, headingError = 0, gapSum = 0, slide = 0, slideTime = 0, kneeLow = 180, kneeHigh = 0, hipsSum = 0, floatSum = 0, tiltSum = 0;
        int counted = 0;
        // Stride times: from one planting of the left foot to the next.
        double plantedAt = -1;
        bool wasDown = true;
        float strideLow = 9, strideHigh = 0;
        const std::uint64_t generationsBefore = walker.stats().generations;
        Positions last{};
        bool haveLast = false;
        for (int f = 0; f < frames; ++f, now += dt) {
            // A sweep turns steadily through the segment; anything else snaps, as a camera does.
            const float t = static_cast<float>(f) / static_cast<float>(frames);
            const float facing = (std::strcmp(segment.name, "sweep") == 0 ? lerp(previousFacing, segment.facing, t) : segment.facing) * kPi / 180;
            Input input;
            input.move = segment.move;
            input.facing = facing;
            input.active = true;
            // Speeds as the plugin sets them: running, sneaking, and slower on a slope.
            const bool running = std::strncmp(segment.name, "run", 3) == 0;
            const bool sneaking = std::strncmp(segment.name, "sneak", 5) == 0, inAir = std::strcmp(segment.name, "fall") == 0;
            const bool moving = segment.move.length() > 0.1f;
            const int kind = inAir ? 5 : sneaking ? (moving ? 4 : 3) : !moving ? 0 : running ? 2 : 1;
            input.kind = kind;
            input.always = always;
            if (gameSpeed > 0 && running) input.speed = gameSpeed;
            Pose guidePose = standPose();
            if (guide) {
                const auto& cycle = cycles[kind];
                const double at = now * kFps;
                const size_t a = static_cast<size_t>(at) % cycle.size(), b = (a + 1) % cycle.size();
                guidePose = blend(cycle[a], cycle[b], static_cast<float>(at - std::floor(at)));
                walker.guide(now, guidePose);
            }
            const float pace = slopePace(posture.slope(), carriage.slope) * (crouch || sneaking ? 0.6f : 1.0f);
            walker.tuning.forwardSpeed = (running ? runSpeed : walking.forwardSpeed) * pace;
            walker.tuning.backSpeed = (running ? runSpeed * 0.6f : walking.backSpeed) * pace;
            walker.tuning.strafeSpeed = (running ? runSpeed * 0.75f : walking.strafeSpeed) * pace;
            walker.setInput(input);
            const bool reaching = std::strcmp(segment.name, "reach") == 0 && f < frames * 0.75f;
            static Vec3 object;
            if (walker.owning() && !walker.reaching()) {
                const Pose here = walker.sample(now);
                const float yaw = headingOf(here);
                object = Vec3{here.root.x, 0.05f, here.root.z} + Vec3{std::sin(yaw), 0, std::cos(yaw)} * 0.45f + Vec3{std::cos(yaw), 0, -std::sin(yaw)} * -0.15f;
                if (reaching) {
                    const Pose standing = placed(standPose(), yaw, here.rootXZ());
                    walker.reach(reachPose(standing, object, &reachHand), standing);
                }
            }
            if (!reaching && walker.reaching()) walker.endReach();
            // Deliveries the "worker" has finished by now.
            for (size_t i = 0; i < flights.size();) {
                if (flights[i].due > now) { ++i; continue; }
                if (flights[i].ok) walker.deliver(flights[i].request, flights[i].motions.data(), flights[i].tokens, now);
                else walker.failed(flights[i].request, now);
                flights.erase(flights.begin() + static_cast<std::ptrdiff_t>(i));
            }
            walker.update(now);
            Request request;
            if (walker.makeRequest(now, &request)) {
                Pending flight;
                flight.request = request;
                const auto start = std::chrono::steady_clock::now();
                flight.ok = runtime.generate(request.tensors, &flight.motions, &flight.tokens);
                modelMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                ++runs;
                flight.due = now + latency;
                flights.push_back(std::move(flight));
            }
            if (!walker.owning()) {
                // The "game" shows its idle: the stand, where the capsule is. As in the game,
                // this comes after the controller has been asked for a request.
                // Or a landing from a jump: knees bent, bent over.
                Pose idle = placed(guidePose, facing, capsule);
                if (hunched) idle = reachPose(idle, Vec3{capsule.x, 0.45f, capsule.z} + Vec3{std::sin(facing), 0, std::cos(facing)} * 0.4f, nullptr);
                walker.observeNative(now, idle);
                stylist.reset();
                feet.reset();
                posture.reset();
            }
            Pose shown = walker.owning() ? walker.sample(now) : placed(standPose(), facing, capsule);
            const Pose raw = shown;
            if (walker.owning()) {
                // The capsule follows the generated hips, as the plugin steers it.
                const Vec2 drive = walker.velocity(now) + (shown.rootXZ() - capsule) * 4.0f;
                capsule = capsule + drive * dt;
                const Vec2 off = shown.rootXZ() - capsule;
                if (off.length() > 0.3f) walker.shift(off * (-(off.length() - 0.3f) / off.length()));
                if (walker.reaching()) reachLow = std::min(reachLow, shown.root.y);
                shown = stylist.apply(shown, walker.velocity(now), dt, style);
                PostureInput carry;
                carry.velocity = walker.velocity(now);
                carry.crouch = crouch;
                if (carry.velocity.length() > 0.05f) {
                    const Vec2 way = carry.velocity.normalized();
                    carry.slope = (terrain(ground == "stairs" ? "flat" : ground, capsule + way * 0.5f) - terrain(ground == "stairs" ? "flat" : ground, capsule - way * 0.5f)) * std::min(carry.velocity.length() / 0.5f, 1.0f);
                }
                shown = posture.apply(shown, carry, dt, carriage);
                if (const float weight = walker.reachWeight(now); weight > 0) {
                    // The styling moved the arm; the hand still has to arrive.
                    Pose onIt = shown;
                    solveArm(&onIt, reachHand, object + Vec3{0, 0.04f, 0});
                    shown = blend(shown, onIt, weight);
                }
                capsuleHeight += (terrain(ground, capsule) - capsuleHeight) * (1 - decay(dt, ground == "stairs" ? 0.08f : 0.01f));
                const FootPoints points = footPoints(shown);
                FootHeights heights;
                for (int side = 0; side < 2; ++side) {
                    heights.ankle[side] = terrain(ground, points.ankle[side]) - capsuleHeight;
                    heights.toe[side] = terrain(ground, points.toe[side]) - capsuleHeight;
                }
                shown = feet.apply(shown, heights, dt, 1.0f, capsuleHeight);
                if (walker.reached(now) && handMiss < 0) {
                    // The moment the thing would be picked up.
                    const Positions at = positionsOf(shown);
                    const Vec3 grip = object + Vec3{0, 0.04f, 0};
                    handMiss = std::min((at[kRightHand] - grip).length(), (at[kLeftHand] - grip).length());
                }
                shown.root.y += capsuleHeight;
            }
            const Positions p = positionsOf(shown);
            if (out) {
                const float head[8] = {static_cast<float>(now), walker.owning() ? 1.0f : 0.0f, capsule.x, capsule.z, capsuleHeight,
                                       terrain(ground, {p[kLeftFoot].x, p[kLeftFoot].z}), terrain(ground, {p[kRightFoot].x, p[kRightFoot].z}), 0};
                out.write(reinterpret_cast<const char*>(head), sizeof(head));
                writePose(out, raw);
                writePose(out, shown);
            }
            if (walker.owning() && f > frames / 5) {
                const bool down = walker.contacts(now)[0] > 0.5f;
                if (down && !wasDown) {
                    if (plantedAt >= 0) {
                        strideLow = std::min(strideLow, static_cast<float>(now - plantedAt));
                        strideHigh = std::max(strideHigh, static_cast<float>(now - plantedAt));
                    }
                    plantedAt = now;
                }
                wasDown = down;
            }
            if (f >= frames / 2 && walker.owning()) {
                const Contacts contact = walker.contacts(now);
                // Measured across the model's own hip line: the styled pelvis turns with each step.
                const float across = headingOf(raw);
                const Vec3 left{std::cos(across), 0, -std::sin(across)};
                gapSum += std::fabs((p[kLeftFoot] - p[kRightFoot]).dot(left));
                headingError += std::fabs(wrapAngle(across - facing));
                hipsSum += p[kHips].y - capsuleHeight;
                tiltSum += torsoTilt(positionsOf(raw));
                for (int side = 0; side < 2; ++side) {
                    const int foot = side ? kRightFoot : kLeftFoot;
                    const float knee = kneeAngle(p, side);
                    kneeLow = std::min(kneeLow, knee);
                    kneeHigh = std::max(kneeHigh, knee);
                    // A foot the model calls planted should not travel or hang in the air.
                    if (haveLast && contact[side * 2] > 0.5f && contact[side * 2 + 1] > 0.5f) {
                        Vec3 step = p[foot] - last[foot];
                        step.y = 0;
                        slide += step.length();
                        slideTime += dt;
                        floatSum += p[foot].y - kPlantedAnkle - terrain(ground, {p[foot].x, p[foot].z});
                    }
                }
                ++counted;
            }
            if (f >= frames / 2 && haveLast) {
                Vec3 step = p[kHips] - last[kHips];
                step.y = 0;
                moved += step.length();
            }
            last = p;
            haveLast = true;
        }
        previousFacing = segment.facing;
        const float asked = segment.move.length() < 0.1f ? 0 : std::sqrt(std::pow(segment.move.x * walker.tuning.strafeSpeed, 2.0f) + std::pow(segment.move.z * (segment.move.z > 0 ? walker.tuning.forwardSpeed : walker.tuning.backSpeed), 2.0f)) / std::max(1.0f, segment.move.length());
        const float half = segment.seconds * 0.5f;
        const float n = static_cast<float>(std::max(counted, 1));
        const float planted = std::max(slideTime, 1e-3f);
        std::printf("%-16s %6.2f %6.2f %7.1f %7.1f %6.3f %6.0f %6.0f %6.3f %6.3f %5.1f %5llu%s\n", segment.name, asked, moved / half,
                    headingError / n * 180 / kPi, gapSum / n * 100, slide / planted, kneeLow, kneeHigh, hipsSum / n,
                    floatSum / std::max(slideTime / dt, 1.0f), tiltSum / n, static_cast<unsigned long long>(walker.stats().generations - generationsBefore),
                    walker.owning() ? "" : (std::string("  [game: ") + walker.lastRelease() + "]").c_str());
        if (strideHigh > 0) std::printf("%-16s strides %.2f..%.2f s\n", "", strideLow, strideHigh);
    }
    if (handMiss >= 0) std::printf("\nreach: hand arrived %.3f m from the object; hips came down to %.2f m\n", handMiss, reachLow);
    (void)reachSlide;
    const auto& s = walker.stats();
    std::printf("\ngenerations %llu, rejected %llu, late %llu, takeovers %llu; model %.0f ms per run on %d CPU threads; "
                "simulated delay %.0f ms, lead %.0f ms\n",
                static_cast<unsigned long long>(s.generations), static_cast<unsigned long long>(s.rejected),
                static_cast<unsigned long long>(s.late), static_cast<unsigned long long>(s.takeovers), modelMs / std::max(runs, 1), threads,
                latency * 1000, s.lead * 1000);
    std::printf("columns: asked/moved m/s; heading error degrees; ankle gap cm; slide = planted-foot speed m/s; knee angle range; "
                "hip height m; float = planted ankle above ground m; tilt = the model's torso off vertical, degrees\n");
    return 0;
}
