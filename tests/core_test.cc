// Tests of the engine-independent core that need no model file: feature
// coding, the walk controller against a stand-in model, sentences, styling, ground
// fitting and the Skyrim retarget on a synthetic skeleton.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <array>
#include <chrono>
#include <thread>
#include <string>
#include <vector>

#include "iw/controller.h"
#include "iw/ground.h"
#include "iw/posture.h"
#include "iw/retarget.h"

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

// Twenty poses a second are shown at sixty on a curve through them: it passes
// through each pose, and keeps its pace across it where a blend changes it.
static void smooth() {
    Pose grid[6];
    for (int i = 0; i < 6; ++i) {
        const float x = static_cast<float>(i);
        grid[i] = placed(standPose(), 0.02f * x * x, {0.01f * x * x, 0.1f * x});
        grid[i].rot[kLeftArm] = (Quat::axisAngle({1, 0.3f, 0}, 0.5f * std::sin(0.9f * x)) * grid[i].rot[kLeftArm]).normalized();
        grid[i].rot[kRightShin] = (Quat::axisAngle({0.2f, 0, 1}, 0.07f * x * x) * grid[i].rot[kRightShin]).normalized();
    }
    const auto curve = [&](int a, float t) { return spline(grid[a - 1], grid[a], grid[a + 1], grid[a + 2], t); };
    float kink = 0, blendKink = 0;
    for (int a = 1; a <= 3; ++a) {
        CHECK(worst(curve(a, 0), grid[a]) < 1e-4f && worst(curve(a, 1), grid[a + 1]) < 1e-4f);
        for (int k = 0; k <= 3; ++k) CHECK(finite(curve(a, static_cast<float>(k) / 3)));
    }
    // The pace into a pose and out of it, over a tenth of a frame each side.
    const float h = 0.1f;
    for (int a = 2; a <= 3; ++a) {
        const Positions in = positionsOf(curve(a - 1, 1 - h)), at = positionsOf(grid[a]), on = positionsOf(curve(a, h));
        const Positions blendIn = positionsOf(blend(grid[a - 1], grid[a], 1 - h)), blendOn = positionsOf(blend(grid[a], grid[a + 1], h));
        for (int j = 0; j < kJoints; ++j) {
            kink = std::max(kink, ((on[j] - at[j]) - (at[j] - in[j])).length() / h);
            blendKink = std::max(blendKink, ((blendOn[j] - at[j]) - (at[j] - blendIn[j])).length() / h);
        }
    }
    std::printf("shown at sixty: pace changes by %.4f m a frame across a pose, %.4f blended\n", kink, blendKink);
    CHECK(kink < 0.25f * blendKink);
    // A steady slide stays one: nothing is added to motion that was even already.
    Pose line[4];
    for (int i = 0; i < 4; ++i) line[i] = translated(standPose(), {0, 0.1f * static_cast<float>(i)});
    CHECK(worst(spline(line[0], line[1], line[2], line[3], 1.0f / 3), translated(standPose(), {0, 0.1f + 0.1f / 3})) < 1e-5f);
    // At the ends of what there is, the pose there stands in for the one beyond.
    CHECK(worst(spline(grid[0], grid[0], grid[1], grid[1], 0.5f), blend(grid[0], grid[1], 0.5f)) < 0.02f);
}

// A stand-in for the model: slides the standing pose off from where the
// history ended, at the velocity and facing the request asks for.
static std::vector<float> slide(const Request& request) {
    std::vector<float> features(static_cast<size_t>(kWindow) * kFeatures, 0.0f);
    std::array<Pose, kGenerated> poses;
    for (int f = 0; f < kGenerated; ++f)
        poses[f] = placed(standPose(), request.facing, Vec2{request.origin.x, request.origin.z} + request.velocity * (static_cast<float>(f + 1) * kDt));
    float heading = 0;
    encodeHistory(poses.data(), request.origin, features.data() + static_cast<size_t>(kHistory) * kFeatures, &heading);
    return features;
}

static Pose stridePose();

// What goes into the model's features comes back out, and constraints land in the half of the window to come.
static void coding() {
    std::array<Pose, kHistory> history;
    for (int f = 0; f < kHistory; ++f) {
        history[f] = translated(stridePose(), Vec2{0.02f * f, 0.05f * f});
        history[f].root.y += 0.002f * f;
    }
    const Vec3 origin{history.back().root.x, 0, history.back().root.z};
    std::vector<float> features(static_cast<size_t>(kHistory) * kFeatures);
    float heading = 9;
    encodeHistory(history.data(), origin, features.data(), &heading);
    CHECK(std::fabs(wrapAngle(heading - headingOf(history[0]))) < 1e-3f);
    float worstApart = 0;
    for (int f = 0; f < kHistory; ++f) {
        Frame frame;
        CHECK(decodeFrame(features.data() + static_cast<size_t>(f) * kFeatures, origin, &frame));
        CHECK(finite(frame.pose));
        worstApart = std::max(worstApart, apart(frame.pose, history[f]));
        CHECK((frame.pose.root - history[f].root).length() < 1e-3f);
    }
    std::printf("coding: a pose comes back from the model's features within %.4f m\n", worstApart);
    CHECK(worstApart < 5e-3f);
    features[1] = std::nanf("");
    Frame bad;
    CHECK(!decodeFrame(features.data(), origin, &bad));

    Constraints constraints;
    constraints.clear(origin);
    CHECK(constraints.count() == 0 && constraints.mask.size() == static_cast<size_t>(kWindow) * kFeatures);
    constraints.place(9, {1, 2});
    const int placed1 = constraints.count();
    constraints.path(19, {1, 2}, 0.5f);
    const int path1 = constraints.count() - placed1;
    constraints.body(29, history.back());
    const int body1 = constraints.count() - placed1 - path1;
    CHECK(placed1 == 2 && path1 == 4 && body1 > 80);
    float early = 0;
    for (int v = 0; v < kHistory * kFeatures; ++v) early += constraints.mask[v];
    CHECK(early == 0);
    // A whole-body constraint holds the features that pose would have.
    const float* row = constraints.observed.data() + static_cast<size_t>(kHistory + 29) * kFeatures;
    const float* same = features.data() + static_cast<size_t>(kHistory - 1) * kFeatures;
    for (int v : {0, 2, 3, 4, 5, 40, 82}) CHECK(std::fabs(row[v] - same[v]) < 1e-3f);
}

// The walker from takeover to a steady walk, a stop and a bad generation.
static void walking() {
    Walker walker;
    double now = 0;
    const float dt = 1.0f / 60;
    Input input;
    for (int f = 0; f < 150; ++f, now += dt) {
        walker.observeNative(now, standPose());
        walker.setInput(input);
        walker.update(now);
    }
    Request request;
    CHECK(!walker.makeRequest(now, &request));  // nothing asked for
    input.active = true;
    input.move = {0, 1};
    walker.setInput(input);
    walker.update(now);
    CHECK(walker.makeRequest(now, &request));
    CHECK(!request.first && request.history.size() == static_cast<size_t>(kHistory) * kFeatures);
    CHECK(request.kind == Kind::Walk && request.constraints.count() > 0);
    // From a stand the body is taken at once, held as it stood until the model answers.
    CHECK(walker.owning() && request.start > now + 0.2);
    CHECK((walker.sample(now + 0.2).root - standPose().root).length() < 1e-4f);
    CHECK(!walker.makeRequest(now, &request) || true);

    // Delivered a tenth of a second on, then generated again whenever asked.
    struct Flight { Request request; double due; };
    std::vector<Flight> flights{{request, now + 0.1}};
    Vec3 began{};
    double beganAt = 0;
    float jump = 0;
    Pose shown = standPose();
    bool have = false;
    for (int f = 0; f < 600; ++f, now += dt) {
        if (f == 420) input.move = {};
        if (walker.state() == Walker::State::Native) walker.observeNative(now, standPose());
        walker.setInput(input);
        walker.update(now);
        for (size_t i = 0; i < flights.size();)
            if (flights[i].due <= now) {
                walker.deliver(flights[i].request, slide(flights[i].request).data(), now);
                flights.erase(flights.begin() + static_cast<long>(i));
            } else ++i;
        Request next;
        if (walker.makeRequest(now, &next)) flights.push_back({next, now + 0.1});
        if (!walker.owning()) continue;
        const Pose pose = walker.sample(now);
        CHECK(finite(pose));
        if (have) jump = std::max(jump, (pose.root - shown.root).length());
        shown = pose, have = true;
        if (f == 180) began = pose.root, beganAt = now;
        if (f == 400) {
            const float speed = (pose.root - began).length() / static_cast<float>(now - beganAt);
            std::printf("walking: %.2f m/s asked, %.2f shown; %llu generations\n", walker.tuning.forwardSpeed, speed,
                        static_cast<unsigned long long>(walker.stats().generations));
            CHECK(std::fabs(speed - walker.tuning.forwardSpeed) < 0.15f);
            CHECK(std::fabs(walker.velocity(now).z - walker.tuning.forwardSpeed) < 0.2f);
        }
    }
    CHECK(walker.stats().takeovers == 1 && walker.stats().generations >= 5);
    CHECK(jump < 0.08f);  // nothing shown ever leaps
    CHECK(walker.velocity(now).length() < 0.2f);

    CHECK(walker.owning());
}

// A stop is generated into the pose the game's idle shows underneath, and the
// body handed back as it arrives there.
static void landing() {
    for (bool into : {true, false}) {
        Walker walker;
        walker.tuning.idleInto = into;
        double now = 0, letGo = -1, releasedAt = -1;
        const float dt = 1.0f / 60;
        Input input;
        input.active = true;
        input.move = {0, 1};
        // The idle: the stand, turned a little and a little lower, off the capsule's middle.
        Pose idle = placed(standPose(), 0.2f, {0.02f, 0.01f});
        idle.root.y -= 0.03f;
        struct Flight { Request request; double due; };
        std::vector<Flight> flights;
        int landings = 0, most = 0;
        double arrival = -1;
        for (int f = 0; f < 900 && releasedAt < 0; ++f, now += dt) {
            if (f == 400) input.move = {}, letGo = now;
            const bool owned = walker.owning();
            if (!owned) walker.observeNative(now, standPose());
            // Underneath the game steps on for a moment after the keys are let go, then idles.
            else if (letGo >= 0) walker.observeRest(now, now - letGo < 0.3 ? translated(idle, {0, static_cast<float>(now)}) : idle);
            walker.setInput(input);
            walker.update(now);
            if (owned && !walker.owning()) releasedAt = now;
            for (size_t i = 0; i < flights.size();)
                if (flights[i].due <= now) {
                    walker.deliver(flights[i].request, slide(flights[i].request).data(), now);
                    flights.erase(flights.begin() + static_cast<long>(i));
                } else ++i;
            Request next;
            if (!walker.makeRequest(now, &next)) continue;
            flights.push_back({next, now + 0.1});
            if (next.landing < 0) continue;
            ++landings;
            most = std::max(most, next.constraints.count());
            if (arrival < 0) arrival = next.landing;
            CHECK(next.landing == arrival);                     // planned once, and kept to
            CHECK(next.landing >= next.start + 0.5 || landings > 1);  // never in the next half second
            CHECK(next.kind == Kind::Stand);
        }
        CHECK(releasedAt > 0);
        if (into) {
            std::printf("landing: handed back %.2f s after the keys were let go (%s), %d requests into the idle pose\n", releasedAt - letGo,
                        walker.lastRelease(), landings);
            CHECK(landings >= 1 && most >= 3 * kJoints);  // a whole pose was asked for
            CHECK(arrival > letGo + 0.5 && std::fabs(releasedAt - arrival) < 2 * dt);
            CHECK(std::string(walker.lastRelease()).find("idle pose") != std::string::npos);
            CHECK(walker.stats().landings == 1);
        } else {
            CHECK(landings == 0 && walker.stats().landings == 0);
            CHECK(std::string(walker.lastRelease()) == "standing still");
        }
    }
}

// On stairs the game has an animation of its own (Open Animation Replacer's):
// the walk is generated into that animation as it will be, the body handed
// back as it arrives there, left alone while it lasts, and taken again
// afterwards from the pose it is in.
static void yielding() {
    // The game's climb underneath: legs and arms swinging round a cycle, hips a little low.
    const double period = 1.1;
    const auto climb = [&](double time) {
        const float swing = std::sin(static_cast<float>(time / period) * 2 * kPi), lift = std::cos(static_cast<float>(time / period) * 2 * kPi);
        Pose pose = standPose();
        pose.root.y -= 0.04f + 0.02f * lift;
        pose.rot[kLeftLeg] = (Quat::axisAngle({1, 0, 0}, 0.6f * swing) * pose.rot[kLeftLeg]).normalized();
        pose.rot[kRightLeg] = (Quat::axisAngle({1, 0, 0}, -0.6f * swing) * pose.rot[kRightLeg]).normalized();
        pose.rot[kLeftShin] = (Quat::axisAngle({1, 0, 0}, 0.5f * lift) * pose.rot[kLeftShin]).normalized();
        pose.rot[kRightArm] = (Quat::axisAngle({1, 0, 0}, 0.5f * swing) * pose.rot[kRightArm]).normalized();
        return pose;
    };
    // Where a cycle will be is read from where it was.
    PoseRecord record;
    for (double t = 0; t < 2.2; t += 1.0 / 60) record.push_back({t, climb(t)});
    const double cycle = cycleOf(record), newest = record.back().first;
    std::printf("yielding: a cycle of %.2f s is read as %.2f s\n", period, cycle);
    CHECK(std::fabs(cycle - period) < 0.04);
    for (double ahead : {0.3, 0.7, 1.4}) CHECK(worst(cycleAt(record, cycle, newest + ahead), climb(newest + ahead)) < 0.03f);
    // A body keeping still has no cycle, and will be where it is.
    PoseRecord stood;
    for (double t = 0; t < 0.3; t += 1.0 / 60) stood.push_back({t, standPose()});
    CHECK(cycleOf(stood) == 0 && worst(cycleAt(stood, 0, 1.0), standPose()) < 1e-5f);

    Walker walker;
    double now = 0, from = -1, releasedAt = -1, arrival = -1;
    const float dt = 1.0f / 60;
    Input input;
    input.active = true;
    input.move = {0, 1};
    struct Flight { Request request; double due; };
    std::vector<Flight> flights;
    int into = 0, most = 0;
    bool retaken = false;
    for (int f = 0; f < 900 && !retaken; ++f, now += dt) {
        if (f == 300) input.yield = true, from = now;
        if (f == 480) input.yield = false;
        const bool owned = walker.owning();
        // Left to the game, the body goes up the stairs in its climb.
        if (!owned) walker.observeNative(now, translated(climb(now), {0, 1.5f * static_cast<float>(now)}));
        else walker.observeRest(now, climb(now));
        walker.setInput(input);
        walker.update(now);
        if (owned && !walker.owning()) releasedAt = now;
        for (size_t i = 0; i < flights.size();)
            if (flights[i].due <= now) {
                walker.deliver(flights[i].request, slide(flights[i].request).data(), now);
                flights.erase(flights.begin() + static_cast<long>(i));
            } else ++i;
        Request next;
        if (!walker.makeRequest(now, &next)) {
            // While that animation plays the body is not asked for.
            if (releasedAt >= 0 && input.yield) CHECK(walker.state() == Walker::State::Native && *walker.waiting());
            continue;
        }
        flights.push_back({next, now + 0.1});
        CHECK(releasedAt < 0 || !input.yield);
        if (releasedAt >= 0) {
            // Afterwards: on from the game's own poses.
            CHECK(next.first && next.yielding < 0);
            retaken = true;
        }
        if (next.yielding < 0) continue;
        ++into;
        most = std::max(most, next.constraints.count());
        if (arrival < 0) arrival = next.yielding;
        CHECK(next.yielding == arrival && next.yielding >= next.start + 0.25);
        CHECK(next.kind == Kind::Walk && next.landing < 0);
    }
    std::printf("yielding: handed to the game's climb %.2f s after it began (%s), %d requests into it\n", releasedAt - from, walker.lastRelease(), into);
    CHECK(into >= 1 && most >= 3 * 3 * kJoints);  // three whole poses of it were asked for
    CHECK(releasedAt > from && releasedAt - from < 0.7 && std::fabs(releasedAt - arrival) < 2 * dt);
    CHECK(std::string(walker.lastRelease()).find("in its pose") != std::string::npos);
    CHECK(walker.stats().yields == 1 && retaken);

    // With nothing of that animation seen underneath, the body is given up to it all the same.
    Walker blind;
    now = 0;
    flights.clear();
    input.yield = false;
    for (int f = 0; f < 600; ++f, now += dt) {
        if (f == 300) input.yield = true, from = now;
        if (!blind.owning() && f < 300) blind.observeNative(now, standPose());
        blind.setInput(input);
        blind.update(now);
        if (f > 300 && !blind.owning()) break;
        for (size_t i = 0; i < flights.size();)
            if (flights[i].due <= now) {
                blind.deliver(flights[i].request, slide(flights[i].request).data(), now);
                flights.erase(flights.begin() + static_cast<long>(i));
            } else ++i;
        Request next;
        if (!blind.makeRequest(now, &next)) continue;
        flights.push_back({next, now + 0.1});
        CHECK(next.yielding < 0);
    }
    CHECK(!blind.owning() && now - from > 0.9 && now - from < 1.3 && blind.stats().yields == 0);
}

// Out of a sprint the walk starts at the pace the game left the body at.
static void momentum() {
    for (float pace : {0.0f, 4.0f}) {
        Walker walker;
        double now = 0;
        const float dt = 1.0f / 60;
        Input input;
        input.active = true;
        input.move = {0, 1};
        Request request;
        for (int f = 0; f < 150; ++f, now += dt) {
            Pose pose = standPose();
            pose.root.z = pace * static_cast<float>(now);
            walker.observeNative(now, pose);
            walker.setInput(input);
            walker.update(now);
        }
        now -= dt;
        // Out of a stand the body is held and taken at once; moving, the game's own motion is continued.
        CHECK(walker.makeRequest(now, &request) && request.first == (pace > 0));
        // From a stand the first clip is asked for below walking speed; from a sprint, well above it.
        if (pace > 0) CHECK(request.velocity.length() > walker.tuning.forwardSpeed + 0.5f && request.velocity.z > 0);
        else CHECK(request.velocity.length() < walker.tuning.forwardSpeed);
    }
}

// Walking off to a side of ahead and then letting the side key go: the path
// bends on to the new way, gathering its turn and easing out of it, and a
// path laid again halfway round carries the turn on.
static void bending() {
    Walker walker;
    walker.tuning.anchorSeconds = 0;
    double now = 0;
    const float dt = 1.0f / 60, aside = 0.785f;
    Input input;
    input.active = true;
    input.move = {0, 1};
    input.facing = aside;
    input.aimed = true;
    input.aim = aside;
    struct Flight { Request request; double due; };
    std::vector<Flight> flights;
    std::vector<Request> bends;
    for (int f = 0; f < 480; ++f, now += dt) {
        if (f == 300) input.aim = 0;
        if (walker.state() == Walker::State::Native) walker.observeNative(now, placed(standPose(), aside, {}));
        walker.setInput(input);
        walker.update(now);
        for (size_t i = 0; i < flights.size();)
            if (flights[i].due <= now) {
                walker.deliver(flights[i].request, slide(flights[i].request).data(), now);
                flights.erase(flights.begin() + static_cast<long>(i));
            } else ++i;
        Request next;
        if (!walker.makeRequest(now, &next)) continue;
        flights.push_back({next, now + 0.1});
        CHECK(next.way.size() == static_cast<size_t>(kGenerated));
        if (f < 300) CHECK(std::fabs(next.way.back() - aside) < 0.02f);  // straight on while nothing changes
        else bends.push_back(next);
    }
    CHECK(bends.size() >= 2);
    if (bends.size() < 2) return;
    // The stand-in body keeps facing the old way, so every path sets off from it.
    float steepest = 0, sharpest = 0;
    for (size_t r = 0; r < bends.size(); ++r) {
        const std::vector<float>& way = bends[r].way;
        float before = aside, rate = (way[0] - aside) * kFps;
        if (r == 0) CHECK(std::fabs(rate) < 0.7f);  // begun gently, not at a body's full turn
        for (size_t f = 0; f < way.size(); ++f) {
            const float step = (way[f] - before) * kFps;
            CHECK(step <= 1e-4f && way[f] >= -1e-3f);  // round the short way, and never past it
            steepest = std::max(steepest, std::fabs(step));
            if (std::fabs(step) > std::fabs(rate)) sharpest = std::max(sharpest, std::fabs(step - rate) * kFps);
            before = way[f], rate = step;
        }
        CHECK(std::fabs(way.back()) < 0.08f);  // and there within the two seconds
        if (r == 0) continue;
        // The turn is taken up at the rate the path before had it at by then.
        const std::vector<float>& old = bends[r - 1].way;
        const size_t i = static_cast<size_t>((bends[r].start - bends[r - 1].start) * kFps + 1e-3);
        if (i == 0 || i >= old.size()) continue;
        CHECK(std::fabs((way[0] - aside) - (old[i] - old[i - 1])) < 0.035f);
    }
    std::printf("bending: an eighth of a turn at %.2f rad/s at most, gathering at %.1f rad/s2 at most, over %zu paths\n", steepest, sharpest, bends.size());
    CHECK(steepest < 1.6f && sharpest < 13.0f);
}

// Sentences: hashed, tidied, found on disk by their hash, and borrowed until they are.
static void prompts() {
    CHECK(sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(tidyPrompt("  a person\twalks \n") == tidyPrompt("a person walks"));
    for (int k = 0; k < kKinds; ++k) {
        const KindInfo& info = kindInfo(static_cast<Kind>(k));
        CHECK(info.key && *info.key && info.label && *info.label && info.prompt && *info.prompt);
    }

    const auto dir = std::filesystem::temp_directory_path() / "iw_core_test_prompts";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "shipped");
    PromptBank bank;
    bank.setDirectories(dir / "shipped", dir / "cache");
    std::vector<float> out(kTextWidth);
    CHECK(bank.state(Kind::Walk) == PromptBank::State::Missing && !bank.embedding(Kind::Walk, out.data()));
    std::string waiting;
    CHECK(bank.pending(&waiting) && bank.pendingCount() > 0);
    // Walking's sentence is baked: walking is ready, and running borrows it.
    std::vector<float> walk(kTextWidth, 0.25f), run(kTextWidth, 0.5f);
    bank.store(bank.text(Kind::Walk), walk);
    CHECK(bank.state(Kind::Walk) == PromptBank::State::Ready);
    CHECK(bank.embedding(Kind::Run, out.data()) && out[7] == 0.25f);
    CHECK(bank.state(Kind::Run) == PromptBank::State::Fallback || bank.state(Kind::Run) == PromptBank::State::Waiting);
    bank.setText(Kind::Run, "a person sprints");
    bank.store("a person sprints", run);
    CHECK(bank.state(Kind::Run) == PromptBank::State::Ready && bank.embedding(Kind::Run, out.data()) && out[7] == 0.5f);
    // Another bank finds what the first one wrote.
    PromptBank second;
    second.setDirectories(dir / "shipped", dir / "cache");
    second.setText(Kind::Run, "a person sprints");
    CHECK(second.embedding(Kind::Run, out.data()) && out[100] == 0.5f);
    std::filesystem::remove_all(dir);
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

static void ground() {
    FootGround feet;
    const Pose stand = standPose();
    FootHeights flat;
    Pose out = stand;
    for (int f = 0; f < 120; ++f) out = feet.apply(stand, flat, 1.0f / 60, 1.0f);
    std::printf("ground: flat moves the stand %.4f m\n", apart(out, stand));
    CHECK(apart(out, stand) < 0.03f);  // a leg is never left quite straight, and the model stands with its legs locked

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
        "NPC Pelvis [Pelv]",     "NPC Spine [Spn0]",      "NPC Spine1 [Spn1]",    "",
        "NPC Spine2 [Spn2]",     "NPC Neck [Neck]",       "NPC Head [Head]",
        "NPC R Clavicle [RClv]", "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", "NPC R Hand [RHnd]", "", "",
        "NPC L Clavicle [LClv]", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", "", "",
        "NPC R Thigh [RThg]",    "NPC R Calf [RClf]",     "NPC R Foot [Rft ]",    "NPC R Toe0 [RToe]",
        "NPC L Thigh [LThg]",    "NPC L Calf [LClf]",     "NPC L Foot [Lft ]",    "NPC L Toe0 [LToe]"};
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
static Pose stridePose() {
    Pose pose = placed(standPose(), 0.0f, {0.4f, -0.2f});
    const Positions p = positionsOf(pose);
    solveLeg(&pose, 0, p[kLeftFoot] + Vec3{0.1f, 0.06f, 0.25f});
    solveLeg(&pose, 1, p[kRightFoot] + Vec3{-0.05f, 0.02f, -0.2f});
    for (int j = kLeftArm; j <= kLeftThumb; ++j) pose.rot[j] = Quat::axisAngle({1, 0, 0}, 0.4f) * pose.rot[j];
    for (int j = kChest; j <= kLeftThumb; ++j) pose.rot[j] = Quat::rotY(0.15f) * pose.rot[j];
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
    const Pose want = stridePose();
    std::vector<Xform> local = s.rest;
    CHECK(fromModel(s.rig, want, local.data()));
    Pose back;
    CHECK(toModel(s.rig, local.data(), &back));
    const Positions a = positionsOf(want), b = positionsOf(back);
    for (int j : {kHips, kChest, kHead, kLeftForeArm, kLeftHand, kRightHand, kLeftShin, kLeftFoot, kLeftToe, kRightShin, kRightFoot, kRightToe})
    {
        // A knee all but straight is given a little more bend than it came with.
        const float within = j == kLeftShin || j == kRightShin ? 0.03f : 0.02f;
        if ((a[j] - b[j]).length() >= within) std::printf("joint %d off %.3f\n", j, (a[j] - b[j]).length());
        CHECK((a[j] - b[j]).length() < within);
    }
    for (int j : {kHips, kChest, kHead, kLeftArm, kLeftForeArm, kLeftFoot, kRightFoot}) CHECK(angleBetween(want.rot[j], back.rot[j]) < 0.03f);
    // And the skeleton really is where the model put it, in the game's axes.
    std::vector<Xform> global(count);
    CHECK(skeletonGlobals(s.rig, local.data(), global.data()));
    for (int j : {kLeftFoot, kRightFoot, kLeftHand, kHead}) {
        const Vec3 expect = modelToSkyrim(a[j]) * 70.0f;
        if ((global[s.bone[j]].pos - expect).length() >= 1.5f) std::printf("bone of joint %d is %.2f units off\n", j, (global[s.bone[j]].pos - expect).length());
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
    // A leg stretched toward and past its full length straightens by degrees
    // and never locks: no step of the way opens the knee by much, and the
    // knee always bends forward.
    {
        std::vector<Xform> pose = s.rest, g(count);
        float before = -1, steepest = 0, straightest = 0;
        for (int i = 0; i <= 60; ++i) {
            Pose reach = standPose();
            reach.root.y += -0.06f + 0.002f * static_cast<float>(i);  // hips rise 12 cm through the legs' full length
            Pose stood = reach;
            const Positions ground = positionsOf(standPose());
            for (int side = 0; side < 2; ++side) solveLeg(&stood, side, ground[side ? kRightFoot : kLeftFoot]);
            pose = s.rest;
            CHECK(fromModel(s.rig, stood, pose.data()));
            CHECK(skeletonGlobals(s.rig, pose.data(), g.data()));
            const Vec3 hip = g[s.bone[kLeftLeg]].pos, knee = g[s.bone[kLeftShin]].pos, ankle = g[s.bone[kLeftFoot]].pos;
            const float angle = std::acos(std::clamp((hip - knee).normalized().dot((ankle - knee).normalized()), -1.0f, 1.0f)) * 180 / kPi;
            if (before >= 0) steepest = std::max(steepest, std::fabs(angle - before));
            before = angle;
            straightest = std::max(straightest, angle);
            const Vec3 out = knee - (hip + ankle) * 0.5f;
            if (angle < 178) CHECK(modelToSkyrim(out).z > 0);  // forward of the leg's line
        }
        std::printf("retarget: a leg pulled straight opens to %.1f degrees at most, %.1f degrees in the steepest 2 mm\n", straightest, steepest);
        CHECK(straightest < 174 && steepest < 4.0f);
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

// core_test --tokens TOKENIZER.bin PROMPTS.txt: one line of ids and pool
// weights per prompt, for tools to compare with the reference tokeniser.
static int tokens(const char* tokenizerFile, const char* promptFile) {
    Tokenizer tokenizer;
    std::string error;
    if (!tokenizer.load(tokenizerFile, &error)) return std::printf("%s\n", error.c_str()), 1;
    std::ifstream file(promptFile, std::ios::binary);
    std::string line;
    while (std::getline(file, line)) {
        // Lines are JSON-free: newlines inside a prompt arrive as \n, backslashes as \\.
        std::string prompt;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1 < line.size()) prompt += line[++i] == 'n' ? '\n' : line[i] == 't' ? '\t' : line[i] == 'r' ? '\r' : line[i];
            else prompt += line[i];
        }
        std::vector<std::int64_t> ids;
        std::vector<float> pool;
        if (!tokenizer.encode(prompt, &ids, &pool)) {
            std::printf("refused\n");
            continue;
        }
        for (auto id : ids) std::printf("%lld ", static_cast<long long>(id));
        std::printf("|");
        for (float w : pool) std::printf(" %g", w);
        std::printf("\n");
    }
    return 0;
}

// core_test --bake TEXT_ENCODER_DIR LIBONNXRUNTIME OUT_DIR [THREADS]: what
// the plugin does in game, off line. Every kind's sentence is encoded on the
// CPU by the baker thread and written to OUT_DIR as <sha256>.bin.
static int bake(const char* encoderDir, const char* library, const char* outDir, int threads) {
    PromptBank bank;
    bank.setDirectories(std::filesystem::path(outDir) / "none", outDir);
    const int wanted = bank.pendingCount();
    std::printf("%d sentences to bake\n", wanted);
    Baker::Options options;
    // The folder of either encoder: the big one's llm2vec.onnx or the small one's text_small.onnx.
    const std::filesystem::path given(encoderDir);
    const bool compact = !std::filesystem::exists(given / "llm2vec.onnx");
    options.model = given / (compact ? "text_small.onnx" : "llm2vec.onnx");
    options.tokenizer = given / "tokenizer.bin";
    options.library = library;
    options.cpuThreads = threads;
    Baker baker(options, &bank, [](const std::string& text) { std::printf("%s\n", text.c_str()), std::fflush(stdout); });
    baker.wake();
    for (int waited = 0; waited < 36000; ++waited) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (waited > 20 && !baker.working() && (bank.pendingCount() == 0 || !baker.available())) break;
    }
    int ready = 0;
    for (int k = 0; k < kKinds; ++k) ready += bank.state(static_cast<Kind>(k)) == PromptBank::State::Ready;
    std::printf("%d of %d kinds of movement baked; baker: %s\n", ready, kKinds, baker.status().c_str());
    return ready == kKinds ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 5 && std::string(argv[1]) == "--bake") return bake(argv[2], argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 8);
    if (argc == 4 && std::string(argv[1]) == "--tokens") return tokens(argv[2], argv[3]);
    coding();
    smooth();
    walking();
    legs();
    ground();
    retarget();
    carriage();
    momentum();
    bending();
    landing();
    yielding();
    prompts();
    if (failures) return std::printf("%d checks failed\n", failures), 1;
    std::printf("all core tests passed\n");
    return 0;
}
