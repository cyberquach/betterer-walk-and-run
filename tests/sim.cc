// Runs the walk controller against the real ARDY graphs, off line: a scripted
// player, a simulated capsule and ground, and the same pose pipeline the
// plugin runs every frame. Prints what a person would otherwise have to
// judge by eye, and can dump every frame for tools/view.py.
//
//   sim MODELS_DIR LIBONNXRUNTIME [--prompts DIR] [--script tour|forward|forwardrun|steer|run|reach|sneak]
//       [--ground flat|ramp|stairs] [--latency S|real] [--fps N] [--style A] [--run-speed V]
//       [--always] [--crouch] [--hunched] [--threads N] [--dump FILE] [--move FILE SECONDS] [--move-kind LEDGE]
//       [--make-move FILE] [--stand FILE] [--prompt KIND "sentence"] [--guidance TEXT PATH POSE]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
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
// Sneaking: the same walk, carried crouched.
const std::vector<Segment> kSneak = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"sneak forward", 6.0f, {0, 1}, 0},
                                     {"sneak stop", 3.0f, {0, 0}, 0}, {"sneak turn 90", 4.0f, {0, 1}, 90}, {"forward", 4.0f, {0, 1}, 90}};
const std::vector<Segment> kForwardRun = {{"stand", 0.6f, {0, 0}, 0}, {"run forward", 14.0f, {0, 1}, 0}, {"stop", 3.0f, {0, 0}, 0}};
const std::vector<Segment> kForward = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 12.0f, {0, 1}, 0}, {"stop", 3.0f, {0, 0}, 0}};
// Mouse steering: the facing sweeps while walking.
const std::vector<Segment> kSteer = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"sweep", 8.0f, {0, 1}, 360}, {"forward", 3.0f, {0, 1}, 360}};

float terrain(const std::string& kind, Vec2 at) {
    if (kind == "ramp") return at.z > 2 ? 0.25f * (at.z - 2) : 0;  // 25% grade from two metres on
    // "grade8", "grade-12": that many percent from two metres on.
    if (kind.rfind("grade", 0) == 0) return at.z > 2 ? std::strtof(kind.c_str() + 5, nullptr) * 0.01f * (at.z - 2) : 0;
    if (kind == "stairs") return at.z > 2 ? 0.17f * std::floor((at.z - 2) / 0.30f + 1) : 0;  // 17 cm risers, 30 cm treads
    return 0;
}

struct Pending {
    Request request;
    std::vector<float> features;
    double due = 0;
    bool ok = false;
};

// What the plugin's worker does with a request.
bool generate(ArdyRuntime& runtime, const PromptBank& bank, const Request& request, std::vector<float>* features) {
    static std::mt19937 random{12345};
    std::normal_distribution<float> normal;
    ArdyInput input;
    input.history = request.history;
    input.heading = request.heading;
    input.constraints = request.constraints.mask;
    input.observed = request.constraints.observed;
    input.textGuidance = request.textGuidance;
    input.constraintGuidance = request.constraintGuidance;
    input.text.assign(kTextWidth, 0.0f);
    if (!bank.embedding(request.kind, input.text.data())) input.textGuidance = 0;
    else if ((request.move || request.reach || request.rise) && bank.state(request.kind) != PromptBank::State::Ready) input.textGuidance = 0;
    input.noise.resize(kNoiseValues);
    for (float& value : input.noise) value = normal(random);
    return runtime.generate(input, features);
}

// A stand-in for a recorded climb: up onto something `height` high and a
// metre on, over a second and a half.
Move madeMove(float height) {
    Move move;
    const int frames = 31;
    for (int f = 0; f < frames; ++f) {
        const float t = static_cast<float>(f) / (frames - 1), eased = smoothstep(t);
        Pose pose = standPose();
        pose.root.z = eased * 1.0f;
        pose.root.y += std::sin(t * kPi) * 0.15f * height;
        move.poses.push_back(pose);
        move.capsule.push_back({0, eased * 1.0f});
        move.yaw.push_back(0);
    }
    return move;
}

void writePose(std::ofstream& out, const Pose& pose) {
    const Positions p = positionsOf(pose);
    out.write(reinterpret_cast<const char*>(p.data()), sizeof(Vec3) * kJoints);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return std::printf("usage: sim MODELS_DIR LIBONNXRUNTIME [options]\n"), 2;
    bool realLatency = false;
    std::string promptDir = "models/prompts", standOut, makeMove;
    int moveLedge = 6;
    std::vector<std::pair<std::string, std::string>> sentences;
    float latency = 0.3f, styleAmount = 0.0f, fps = 60, runSpeed = 4.2f;
    bool crouch = false, hunched = false, always = false;
    Tuning walker0;
    PostureTuning carriage;
    std::string ground = "flat", script = "tour", dump;
    float walkSpeed = 0;
    std::string moveFile;
    float moveAt = 0, moveScale = 1;  // the capsule travels this share of what the record has
    int threads = 4;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--latency") { const std::string v = next(); if (v == "real") realLatency = true; else latency = std::stof(v); }
        else if (a == "--prompts") promptDir = next();
        else if (a == "--stand") standOut = next();
        else if (a == "--make-move") makeMove = next();
        else if (a == "--move-kind") moveLedge = std::stoi(next());
        else if (a == "--prompt") { const std::string k = next(); sentences.push_back({k, next()}); }
        else if (a == "--guidance") { walker0.textGuidance = std::stof(next()); walker0.pathGuidance = std::stof(next()); walker0.poseGuidance = std::stof(next()); }
        else if (a == "--ahead") walker0.keepAhead = std::stof(next());
        else if (a == "--waypoints") walker0.waypointFrames = std::stoi(next());
        else if (a == "--keyframes") walker0.keyframeFrames = std::stoi(next());
        else if (a == "--style") styleAmount = std::stof(next());
        else if (a == "--fps") fps = std::stof(next());
        else if (a == "--run-speed") runSpeed = std::stof(next());
        else if (a == "--crouch") crouch = true;
        else if (a == "--apart") carriage.legsApart = std::stof(next());
        else if (a == "--arms") { carriage.runArms = std::stof(next()); carriage.sneakArms = std::stof(next()); }
        else if (a == "--hunched") hunched = true;
        else if (a == "--always") always = true;
        else if (a == "--accel") { walker0.accelHalflife = std::stof(next()); walker0.decelHalflife = walker0.accelHalflife * 0.67f; }
        else if (a == "--ground") ground = next();
        else if (a == "--move") { moveFile = next(); moveAt = std::stof(next()); }
        else if (a == "--move-scale") moveScale = std::stof(next());
        else if (a == "--walk-speed") walkSpeed = std::stof(next());
        else if (a == "--script") script = next();
        else if (a == "--dump") dump = next();
        else if (a == "--threads") threads = std::stoi(next());
        else return std::printf("unknown option %s\n", a.c_str()), 2;
    }
    if (!makeMove.empty()) return madeMove(1.0f).save(makeMove) ? 0 : (std::printf("cannot write %s\n", makeMove.c_str()), 1);
    ArdyRuntime runtime;
    if (!runtime.load(argv[1], argv[2], false, 0, false, threads)) return std::printf("%s\n", runtime.status().c_str()), 1;
    PromptBank bank;
    bank.setDirectories(promptDir, {});
    for (const auto& [key, sentence] : sentences) {
        bool found = false;
        for (int k = 0; k < kKinds; ++k)
            if (key == kindInfo(static_cast<Kind>(k)).key) bank.setText(static_cast<Kind>(k), sentence), found = true;
        if (!found) return std::printf("no kind of movement is called %s\n", key.c_str()), 2;
    }
    int ready = 0;
    for (int k = 0; k < kKinds; ++k) ready += bank.state(static_cast<Kind>(k)) == PromptBank::State::Ready;
    std::printf("sentences: %d of %d have their own embedding\n", ready, kKinds);
    if (!standOut.empty()) {
        // The pose the model settles into, asked to stand: generated on from
        // the stand a few times over, and the last frame kept.
        std::array<Pose, kHistory> history;
        history.fill(standPose());
        std::vector<float> features;
        for (int round = 0; round < 4; ++round) {
            Request request;
            request.history.resize(static_cast<size_t>(kHistory) * kFeatures);
            const Vec3 origin{history.back().root.x, 0, history.back().root.z};
            encodeHistory(history.data(), origin, request.history.data(), &request.heading);
            request.constraints.clear(origin);
            for (int f = 9; f < kGenerated; f += 10) request.constraints.path(f, {origin.x, origin.z}, 0);
            request.kind = Kind::Stand;
            request.textGuidance = 3.5f;
            request.constraintGuidance = 1.5f;
            if (!generate(runtime, bank, request, &features)) return std::printf("%s\n", runtime.status().c_str()), 1;
            for (int f = 0; f < kHistory; ++f) {
                Frame frame;
                if (!decodeFrame(features.data() + static_cast<size_t>(kHistory + f) * kFeatures, origin, &frame)) return std::printf("undecodable\n"), 1;
                history[f] = frame.pose;
            }
        }
        const Pose stand = placed(history.back(), -headingOf(history.back()), {});
        std::ofstream file(standOut);
        file << "{\"root\": [0, " << stand.root.y << ", 0], \"rot\": [";
        for (int j = 0; j < kJoints; ++j) file << (j ? ", " : "") << "[" << stand.rot[j].w << ", " << stand.rot[j].x << ", " << stand.rot[j].y << ", " << stand.rot[j].z << "]";
        file << "]}\n";
        return std::printf("standing pose written to %s (hips %.3f m up)\n", standOut.c_str(), stand.root.y), 0;
    }

    const std::vector<Segment>& segments = script == "forward" ? kForward : script == "steer" ? kSteer : script == "run" ? kRun : script == "reach" ? kReach : script == "forwardrun" ? kForwardRun : script == "sneak" ? kSneak : kTour;
    Walker walker;
    walker.tuning = walker0;
    Stylist stylist;
    FootGround feet;
    // A recorded move played at a set moment, as the plugin plays a climb.
    Move move;
    if (!moveFile.empty()) {
        std::string error;
        if (!move.load(moveFile, &error)) return std::printf("%s: %s\n", moveFile.c_str(), error.c_str()), 1;
    }
    bool movePlayed = false, wasMoving = false;
    double moveBegan = 0;
    float moveError = 0, moveWorst = 0, moveEnd = -1, moveHigh = 0;
    int moveFrames = 0;
    float moveFacing = 0;
    Vec2 moveFrom;
    float hipOffLow = 1e9f, hipOffHigh = -1e9f;  // how far the ground moved the hips
    Posture posture;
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
            const bool sneaking = std::strncmp(segment.name, "sneak", 5) == 0;
            input.always = always;
            input.crouched = sneaking && !crouch;
            const float pace = slopePace(posture.slope(), carriage.slope);
            walker.tuning.forwardSpeed = (running ? runSpeed : walkSpeed > 0 ? walkSpeed : walking.forwardSpeed) * pace;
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
                if (flights[i].ok) walker.deliver(flights[i].request, flights[i].features.data(), now);
                else walker.failed(flights[i].request, now);
                flights.erase(flights.begin() + static_cast<std::ptrdiff_t>(i));
            }
            if (move.usable() && !movePlayed && now >= moveAt && walker.owning()) {
                walker.play(move, parkourKind(moveLedge), now, capsule, facing);
                movePlayed = true;
                moveBegan = now;
                moveFacing = facing;
                moveFrom = capsule;
            }
            walker.update(now);
            Request request;
            if (walker.makeRequest(now, &request)) {
                Pending flight;
                flight.request = request;
                const auto start = std::chrono::steady_clock::now();
                flight.ok = generate(runtime, bank, request, &flight.features);
                const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                modelMs += took;
                ++runs;
                flight.due = now + (realLatency ? took / 1000 : latency);
                flights.push_back(std::move(flight));
            }
            if (!walker.owning()) {
                // The "game" shows its idle: the stand, where the capsule is. As in the game,
                // this comes after the controller has been asked for a request.
                // Or a landing from a jump: knees bent, bent over.
                Pose idle = placed(standPose(), facing, capsule);
                if (hunched) idle = reachPose(idle, Vec3{capsule.x, 0.45f, capsule.z} + Vec3{std::sin(facing), 0, std::cos(facing)} * 0.4f, nullptr);
                walker.observeNative(now, idle);
                stylist.reset();
                feet.reset();
                posture.reset();
            }
            Pose shown = walker.owning() ? walker.sample(now) : placed(standPose(), facing, capsule);
            const Pose raw = shown;
            const bool inMove = walker.owning() && movePlayed && now - moveBegan <= move.seconds();
            if (inMove) {
                // The other mod moves the capsule; the body is shown as generated.
                const double at = now - moveBegan;
                const Vec2 there = move.capsuleAt(at);
                const Vec3 gone = Quat::rotY(moveFacing).rotate({there.x, 0, there.z});
                // Off the record by a little, as the game's capsule would be.
                capsule = moveFrom + Vec2{gone.x, gone.z} * moveScale;
                walker.followMove(now, capsule, moveFacing);
                shown = walker.sample(now);
                Pose record = move.pose(at);
                record.root.x -= there.x;
                record.root.z -= there.z;
                const Positions is = positionsOf(shown), was = positionsOf(turned(record, moveFacing, capsule));
                float worst = 0;
                for (int j = 0; j < kJoints; ++j) worst = std::max(worst, (is[j] - was[j]).length());
                moveError += worst;
                moveWorst = std::max(moveWorst, worst);
                moveHigh = std::max(moveHigh, shown.root.y);
                ++moveFrames;
                if (at <= move.seconds()) moveEnd = worst;
                stylist.reset();
                feet.reset();
                posture.reset();
            } else if (walker.owning()) {
                // The capsule follows the generated hips, as the plugin steers it.
                const Vec2 drive = walker.velocity(now) + (shown.rootXZ() - capsule) * 4.0f;
                capsule = capsule + drive * dt;
                const Vec2 off = shown.rootXZ() - capsule;
                if (off.length() > 0.3f) walker.shift(off * (-(off.length() - 0.3f) / off.length()));
                if (walker.reaching()) reachLow = std::min(reachLow, shown.root.y);
                shown = stylist.apply(shown, walker.velocity(now), dt, style);
                PostureInput carry;
                carry.velocity = walker.velocity(now);
                carry.crouch = crouch && sneaking;
                carry.crouched = sneaking && !crouch;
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
                if (f >= frames / 2 && walker.owning() && walker.velocity(now).length() > 0.8f && capsule.z > 4) {
                    hipOffLow = std::min(hipOffLow, feet.hipOffset());
                    hipOffHigh = std::max(hipOffHigh, feet.hipOffset());
                }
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
    if (movePlayed)
        std::printf("\nmove: %d frames generated; furthest joint from the record %.2f m on average, %.2f m at worst, %.2f m at its end; hips up to %.2f m%s",
                    moveFrames, moveFrames ? moveError / static_cast<float>(moveFrames) : 0.0f, moveWorst, moveEnd, moveHigh,
                    walker.owning() ? "" : "; THE BODY WAS LOST");
    (void)wasMoving;
    if (hipOffHigh >= hipOffLow) std::printf("\nground moved the hips %+.3f..%+.3f m", hipOffLow, hipOffHigh);
    std::printf("\ngenerations %llu, rejected %llu, late %llu, takeovers %llu; model %.0f ms per run on %d CPU threads; "
                "simulated delay %.0f ms, lead %.0f ms\n",
                static_cast<unsigned long long>(s.generations), static_cast<unsigned long long>(s.rejected),
                static_cast<unsigned long long>(s.late), static_cast<unsigned long long>(s.takeovers), modelMs / std::max(runs, 1), threads,
                latency * 1000, s.lead * 1000);
    std::printf("columns: asked/moved m/s; heading error degrees; ankle gap cm; slide = planted-foot speed m/s; knee angle range; "
                "hip height m; float = planted ankle above ground m; tilt = the model's torso off vertical, degrees\n");
    return 0;
}
