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
const std::vector<Segment> kForward = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 12.0f, {0, 1}, 0}, {"stop", 3.0f, {0, 0}, 0}};
// Mouse steering: the facing sweeps while walking.
const std::vector<Segment> kSteer = {{"stand", 0.6f, {0, 0}, 0}, {"forward", 3.0f, {0, 1}, 0}, {"sweep", 8.0f, {0, 1}, 360}, {"forward", 3.0f, {0, 1}, 360}};

float terrain(const std::string& kind, Vec2 at) {
    if (kind == "ramp") return at.z > 2 ? 0.25f * (at.z - 2) : 0;  // 25% grade from two metres on
    if (kind == "stairs") return at.z > 2 ? 0.17f * std::floor((at.z - 2) / 0.30f + 1) : 0;  // 17 cm risers, 30 cm treads
    return 0;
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
    float latency = 0.02f, styleAmount = 1.0f, fps = 60;
    std::string ground = "flat", script = "tour", dump;
    const char *checkIn = nullptr, *checkOut = nullptr;
    int threads = 4;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--latency") latency = std::stof(next());
        else if (a == "--style") styleAmount = std::stof(next());
        else if (a == "--fps") fps = std::stof(next());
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

    const std::vector<Segment>& segments = script == "forward" ? kForward : script == "steer" ? kSteer : kTour;
    Walker walker;
    Stylist stylist;
    FootGround feet;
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
    std::printf("%-16s %6s %6s %7s %7s %6s %6s %6s %6s %6s %5s\n", "segment", "asked", "moved", "heading", "gap cm", "slide", "knee-", "knee+", "hips", "float", "gens");

    for (const Segment& segment : segments) {
        const int frames = static_cast<int>(segment.seconds * fps);
        // Per-segment measurements, over its second half so starts and stops do not blur them.
        float moved = 0, headingError = 0, gapSum = 0, slide = 0, slideTime = 0, kneeLow = 180, kneeHigh = 0, hipsSum = 0, floatSum = 0;
        int counted = 0;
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
            walker.setInput(input);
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
                walker.observeNative(now, placed(standPose(), facing, capsule));
                stylist.reset();
                feet.reset();
            }
            Pose shown = walker.owning() ? walker.sample(now) : placed(standPose(), facing, capsule);
            const Pose raw = shown;
            if (walker.owning()) {
                // The capsule follows the generated hips, as the plugin steers it.
                const Vec2 drive = walker.velocity(now) + (shown.rootXZ() - capsule) * 4.0f;
                capsule = capsule + drive * dt;
                const Vec2 off = shown.rootXZ() - capsule;
                if (off.length() > 0.3f) walker.shift(off * (-(off.length() - 0.3f) / off.length()));
                shown = stylist.apply(shown, walker.velocity(now), dt, style);
                capsuleHeight += (terrain(ground, capsule) - capsuleHeight) * (1 - decay(dt, 0.08f));
                const FootPoints points = footPoints(shown);
                FootHeights heights;
                for (int side = 0; side < 2; ++side) {
                    heights.ankle[side] = terrain(ground, points.ankle[side]) - capsuleHeight;
                    heights.toe[side] = terrain(ground, points.toe[side]) - capsuleHeight;
                }
                shown = feet.apply(shown, heights, dt, 1.0f);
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
            if (f >= frames / 2 && walker.owning()) {
                const Contacts contact = walker.contacts(now);
                // Measured across the model's own hip line: the styled pelvis turns with each step.
                const float across = headingOf(raw);
                const Vec3 left{std::cos(across), 0, -std::sin(across)};
                gapSum += std::fabs((p[kLeftFoot] - p[kRightFoot]).dot(left));
                headingError += std::fabs(wrapAngle(across - facing));
                hipsSum += p[kHips].y - capsuleHeight;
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
        std::printf("%-16s %6.2f %6.2f %7.1f %7.1f %6.3f %6.0f %6.0f %6.3f %6.3f %5llu%s\n", segment.name, asked, moved / half,
                    headingError / n * 180 / kPi, gapSum / n * 100, slide / planted, kneeLow, kneeHigh, hipsSum / n,
                    floatSum / std::max(slideTime / dt, 1.0f), static_cast<unsigned long long>(walker.stats().generations - generationsBefore),
                    walker.owning() ? "" : (std::string("  [game: ") + walker.lastRelease() + "]").c_str());
    }
    const auto& s = walker.stats();
    std::printf("\ngenerations %llu, rejected %llu, late %llu, takeovers %llu; model %.0f ms per run on %d CPU threads; "
                "simulated delay %.0f ms, lead %.0f ms\n",
                static_cast<unsigned long long>(s.generations), static_cast<unsigned long long>(s.rejected),
                static_cast<unsigned long long>(s.late), static_cast<unsigned long long>(s.takeovers), modelMs / std::max(runs, 1), threads,
                latency * 1000, s.lead * 1000);
    std::printf("columns: asked/moved m/s; heading error degrees; ankle gap cm; slide = planted-foot speed m/s; knee angle range; "
                "hip height m; float = planted ankle above ground m\n");
    return 0;
}
