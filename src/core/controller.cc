#include "iw/controller.h"

namespace iw {
namespace {
constexpr float kMoveThreshold = 0.1f;     // input below this is standing
constexpr float kSpeedChange = 0.3f;       // share of the speed range left that asks for a new clip
constexpr float kTopSpeed = 4.5f;          // metres per second, the fastest the model runs well
constexpr float kDirectionChange = 0.92f;  // cosine between wanted directions
constexpr float kFacingChange = 0.26f;     // radians
constexpr double kMinInterval = 0.1;       // seconds between requests
constexpr double kHistory = 0.5;           // seconds of native poses kept
constexpr float kLookAhead = 0.25f;        // seconds
}  // namespace

Pose Walker::Clip::sample(double time) const {
    const double f = std::clamp((time - start) * kFps, 0.0, static_cast<double>(frames.size() - 1));
    const int a = static_cast<int>(f), b = std::min(a + 1, static_cast<int>(frames.size()) - 1);
    return blend(frames[a], frames[b], static_cast<float>(f - a));
}

void Walker::reset() {
    const Tuning keep = tuning;
    const TargetBank* had = bank;
    *this = {};
    tuning = keep;
    bank = had;
}

void Walker::observeNative(double now, const Pose& pose) {
    if (!native_.empty() && (now <= native_.back().first || now - native_.back().first > 0.12)) native_.clear();
    native_.push_back({now, pose});
    while (native_.size() > 2 && now - native_[1].first > kHistory) native_.pop_front();
}

// Moves the wanted speed and direction `dt` on toward the input's: the speed
// eases, more slowly up than down, and the direction turns.
void Walker::Wanted::advance(Vec2 goal, const Tuning& tuning, float dt) {
    const float want = goal.length();
    const bool moving = speed >= 0.05f;
    springTo(&speed, &speedRate, want, want > speed ? tuning.accelHalflife : tuning.decelHalflife, dt);
    if (want <= 1e-3f) return;
    const float to = std::atan2(goal.x, goal.z);
    // From a stand there is no direction to turn from.
    if (!moving) angle = to, angleRate = 0;
    else springTo(&angle, &angleRate, angle + wrapAngle(to - angle), tuning.turnHalflife, dt);
    angle = wrapAngle(angle);
}

Vec2 Walker::velocityAfter(float seconds) const {
    Wanted then = wanted_;
    then.advance(inputVelocity(), tuning, seconds);
    return Vec2{std::sin(then.angle), std::cos(then.angle)} * std::max(then.speed, 0.0f);
}

Vec2 Walker::wantedVelocity() const {
    // The clip being asked for plays over the next second, so it is generated
    // for the velocity the springs will have reached a little way into it.
    return velocityAfter(kLookAhead);
}

Vec2 Walker::inputVelocity() const {
    Vec2 move = input_.move;
    if (!input_.active || move.length() < kMoveThreshold) return {};
    if (move.length() > 1) move = move.normalized();
    const Vec2 forward = headingDir(input_.facing);
    const Vec2 right{-forward.z, forward.x};
    const float along = move.z * (move.z > 0 ? tuning.forwardSpeed : tuning.backSpeed);
    return forward * along + right * (move.x * tuning.strafeSpeed);
}

void Walker::update(double now) {
    const float dt = last_ < 0 ? 0.0f : static_cast<float>(std::clamp(now - last_, 0.0, 0.1));
    last_ = now;
    const Vec2 goal = inputVelocity();
    // Nothing to smooth from while the game owns the body.
    if (state_ == State::Native) wanted_.speed = wanted_.speedRate = wanted_.angleRate = 0;
    wanted_.advance(goal, tuning, dt);
    // How fast the facing is being turned, so a steady turn (steering with
    // the mouse) can be led instead of followed a clip behind. A snap of the
    // camera is not a rate.
    const float turned = wrapAngle(input_.facing - lastFacing_);
    lastFacing_ = input_.facing;
    const float rate = dt > 1e-4f && std::fabs(turned) < 0.35f ? std::clamp(turned / dt, -2.5f, 2.5f) : 0.0f;
    turnRate_ = rate + (turnRate_ - rate) * decay(dt, 0.12f);
    stats_.turnRate = turnRate_;
    stats_.asked = goal.length();

    if (queued_.valid() && now >= queued_.start + (kContext - 1) * kDt) {
        clip_ = std::move(queued_);
        queued_ = {};
        ++splice_;
    }
    if (state_ == State::Pending) {
        if (!input_.active) release("walk mode ended");
        else if (now - pendingSince_ > 1.5) release("the model did not answer in time");
    } else if (state_ == State::Owning) {
        stats_.remaining = static_cast<float>(clip_.end() - now);
        stats_.generated = velocity(now).length();
        if (!input_.active) {
            release("walk mode ended");
        } else if (now > clip_.end() + (clip_.reach ? 3.0 : 0.5)) {
            release("the model did not answer in time");
        } else if (goal.length() < 1e-3f && stats_.generated < 0.15f && !reaching()) {
            if (stoodSince_ < 0) stoodSince_ = now;
            if (!input_.always && tuning.standSeconds > 0 && now - stoodSince_ > tuning.standSeconds) release("standing still");
        } else {
            stoodSince_ = -1;
        }
    }
}

bool Walker::history(double now, Pose* context) const {
    if (native_.size() < 2) return false;
    for (int i = 0; i < kContext; ++i) {
        const double time = now - (kContext - 1 - i) * kDt;
        if (time < native_.front().first - 1e-4 || time > native_.back().first + 1e-4) return false;
        size_t b = 1;
        while (b + 1 < native_.size() && native_[b].first < time) ++b;
        const auto& [ta, pa] = native_[b - 1];
        const auto& [tb, pb] = native_[b];
        context[i] = blend(pa, pb, static_cast<float>(std::clamp((time - ta) / (tb - ta), 0.0, 1.0)));
    }
    return true;
}

// The model carries on from the poses it is given, bent back and all: taken
// over from a landing or an odd idle it would walk on hunched for a long
// time. So what it is given is first brought most of the way back to an
// upright carriage, wherever it is further off than a walk ever is. Twist
// about the vertical, which every step has, is left alone; so are the limbs.
static Pose upright(const Pose& given) {
    Pose pose = given;
    const Positions before = positionsOf(given);
    const Vec3 ankles[2] = {before[kLeftFoot], before[kRightFoot]};
    const Quat yaw = Quat::rotY(headingOf(before));
    const Pose& stand = standPose();
    struct Limit {
        int joint;
        float degrees;
    };
    static constexpr Limit limits[] = {{kHips, 6}, {kSpine1, 7}, {kSpine2, 8}, {kChest, 9}, {kNeck1, 12}, {kNeck2, 13}, {kHead, 14},
                                       {kLeftShoulder, 12}, {kRightShoulder, 12}};
    bool changed = false;
    for (const Limit& limit : limits) {
        // How far this joint is tipped from where it sits in a stand.
        const Quat off = pose.rot[limit.joint] * (yaw * stand.rot[limit.joint]).conj();
        const Vec3 up = off.rotate({0, 1, 0});
        const float tipped = std::acos(std::clamp(up.y, -1.0f, 1.0f));
        const float allowed = limit.degrees * kPi / 180.0f;
        if (tipped <= allowed) continue;
        const float keep = allowed + (tipped - allowed) * 0.3f;
        const Vec3 back = toRotVec(Quat::between(up, {0, 1, 0}));
        const Quat fix = fromRotVec(back * ((tipped - keep) / tipped));
        pose.rot[limit.joint] = (fix * pose.rot[limit.joint]).normalized();
        // What hangs from the head goes with it.
        if (limit.joint == kHead)
            for (int j = kJaw; j <= kRightEye; ++j) pose.rot[j] = (fix * pose.rot[j]).normalized();
        changed = true;
    }
    // Hips sunk lower than a step ever takes them come most of the way up.
    const float low = stand.root.y - 0.09f;
    if (pose.root.y < low) {
        pose.root.y += (low - pose.root.y) * 0.7f;
        changed = true;
    }
    if (changed)
        for (int side = 0; side < 2; ++side) solveLeg(&pose, side, ankles[side]);
    return pose;
}

void Walker::fill(double now, double start, const Pose* context, bool first, Request* request) {
    const Vec2 wanted = wantedVelocity();
    const Vec2 from = context[kContext - 1].rootXZ();
    // Where the hips should be `horizon` seconds on, moving as wanted and
    // facing where the character should face by then. Only the hips' place
    // and heading are asked for; the model chooses the rest of the pose.
    const float current = headingOf(context[kContext - 1]);
    const float ahead = input_.facing + turnRate_ * tuning.horizon * 0.7f;
    const float facing = current + std::clamp(wrapAngle(ahead - current), -2.2f, 2.2f);
    const Vec2 forward = headingDir(input_.facing);
    const bool straight = wanted.dot(forward) >= std::fabs(wanted.cross(forward));
    const float pace = straight ? tuning.pace : tuning.paceAside;
    std::array<Pose, kTargets> targets;
    for (int i = 0; i < kTargets; ++i)
        targets[i] = placed(standPose(), facing, from + wanted * (pace * (tuning.horizon + i * kDt)));
    // Down into the pose asked for, to be still in it; afterwards up into
    // standing the same way, before any walking.
    request->reach = reaching_;
    request->rise = !reaching_ && !first && clip_.reach;
    const bool posed = request->reach || request->rise;
    if (posed) targets.fill(translated(request->reach ? reach_ : rise_, shift_ - reachShift_));
    // With a bank the model is given what the demo gives it: four whole
    // poses out of a walk, jog or run it was trained on, moving at the speed
    // wanted. It then arrives in that gait, arms and all, instead of
    // inventing a body for a pair of hips.
    bool whole = !posed && bank && bank->loaded();
    if (whole) {
        const Vec2 ahead = headingDir(facing);
        const Vec2 local{-wanted.dot(Vec2{-ahead.z, ahead.x}), wanted.dot(ahead)};
        const float run = std::clamp((wanted.length() - tuning.targets.walkAt) / std::max(tuning.targets.jogAt - tuning.targets.walkAt, 1e-3f), 0.0f, 1.0f);
        const float share = lerp(tuning.walkPace, tuning.runPace, run), horizon = lerp(tuning.walkHorizon, tuning.runHorizon, run);
        TargetBank::Four poses;
        whole = bank->poses(local * share, input_.crouched, tuning.targets, &poses);
        if (whole) targets = placedTargets(poses, facing, from + wanted * (share * horizon));
    }
    request->whole = whole;
    request->target = targets.front();
    request->id = nextId_++;
    for (int i = 0; i < kContext; ++i) request->context[i] = context[i];
    request->start = start;
    request->asked = now;
    request->shift = shift_;
    asked_ = request->velocity = posed ? Vec2{} : wanted;
    request->facing = input_.facing;
    request->first = first;
    // Coming to a stop the model is told the pose to stop in as well. Left to
    // choose, it sometimes ends a walk in a bow and stays there.
    const bool still = !posed && inputVelocity().length() < 1e-3f;
    if (whole)
        encode(context, targets.data(), kTargets, true, tuning.minTokens, tuning.maxTokens, &request->tensors, &request->alignment);
    else if (posed)  // a reach takes under a second
        encode(context, targets.data(), kTargets, true, 7, 9, &request->tensors, &request->alignment);
    else
        encode(context, targets.data(), kTargets, still, tuning.minTokens, tuning.maxTokens, &request->tensors, &request->alignment);
    pending_ = request->id;
    requested_ = now;
    stats_.lead = static_cast<float>(start - now);
}

bool Walker::makeRequest(double now, Request* request) {
    waiting_ = "";
    if (pending_ || !input_.active) return false;
    std::array<Pose, kContext> context;
    if (state_ == State::Native) {
        if (!input_.always && !reaching_ && inputVelocity().length() < 1e-3f) {
            waiting_ = "no movement input";
            return false;
        }
        // The game shows its pose after this is called each frame, so the
        // newest pose recorded is the previous frame's: continue from there.
        const double from = native_.empty() ? now : native_.back().first;
        if (now - from > 0.12 || !history(from, context.data())) {
            waiting_ = "not enough of the game's own poses recorded yet";
            return false;
        }
        for (int i = 0; i < kContext - 1; ++i) request->lead[i] = context[i];
        if (straightening()) for (Pose& pose : context) pose = upright(pose);
        fill(now, from, context.data(), true, request);
        state_ = State::Pending;
        pendingSince_ = now;
        return true;
    }
    if (state_ != State::Owning || queued_.valid() || now - requested_ < kMinInterval) return false;
    const double lead = std::clamp(stats_.latency * 1.25 + 0.012, 0.02, static_cast<double>(tuning.maxLead));
    const double start = std::min(now + lead, clip_.end());
    const Vec2 wanted = wantedVelocity();
    bool due = start >= clip_.end() - tuning.earlyFrames * kDt;
    if (reaching_ && clip_.reach) return false;  // arrived or arriving: hold
    if (reaching_ != clip_.reach) due = true;    // start reaching, or come back up
    if (!due) {
        // The demo's rule: a new clip when the wanted speed has moved by
        // three tenths of the range left to it, and no less than a tenth of
        // the top speed; when the direction has turned; or when starting.
        const float a = wanted.length(), b = asked_.length();
        const float range = a > b ? std::max(kTopSpeed - b, 0.0f) : b;
        due = (a > 1e-3f && b <= 1e-3f) || std::fabs(a - b) > std::max(range * kSpeedChange, kTopSpeed * 0.1f) ||
              (a > 0.15f && b > 0.15f && wanted.dot(asked_) < kDirectionChange * a * b) ||
              std::fabs(wrapAngle(input_.facing - clip_.facing)) > kFacingChange;
    }
    if (!due) return false;
    for (int i = 0; i < kContext; ++i) context[i] = clip_.sample(start - (kContext - 1 - i) * kDt);
    for (int i = 0; i < kContext - 1; ++i) request->lead[i] = context[i];
    if (straightening() && !reaching_ && !clip_.reach && !clip_.rise)
        for (Pose& pose : context) pose = upright(pose);
    fill(now, start, context.data(), false, request);
    return true;
}

void Walker::deliver(const Request& request, const float* motions, int tokens, double now) {
    if (request.id != pending_) return;  // released or reset meanwhile
    pending_ = 0;
    Clip clip;
    std::vector<Pose> poses;
    std::vector<Contacts> contacts;
    bool ok = decode(motions, tokens, request.alignment, &poses, &contacts) && poses.size() >= 8;
    if (ok) {
        correctEndpoints(&poses, request.context[kContext - 1], request.reach || request.rise || (request.whole && tuning.endOnTarget) ? &request.target : nullptr);
        // A clip that leaves the ground or bolts is not walking. One that
        // arrives in a pose may go as low as the pose is.
        const float low = request.reach || request.rise ? 0.25f : 0.5f;
        float travelled = 0;
        ok = poses.size() >= 6;
        for (size_t i = 0; i < poses.size() && ok; ++i) {
            ok = poses[i].root.y > low && poses[i].root.y < 1.3f;
            if (i) travelled += (poses[i].rootXZ() - poses[i - 1].rootXZ()).length();
        }
        ok = ok && travelled / (static_cast<float>(poses.size() - 1) * kDt) < 9.0f;
    }
    if (!ok) {
        ++stats_.rejected;
        if (state_ != State::Native) release("the model returned an unusable clip");
        return;
    }
    // The context poses lead in, so the clip can be sampled a little before
    // it starts and the next request can always find four poses in it.
    const Vec2 moved = shift_ - request.shift;
    clip.start = request.start - (kContext - 1) * kDt;
    for (int i = 0; i < kContext - 1; ++i) {
        clip.frames.push_back(translated(request.lead[i], moved));
        clip.contacts.push_back(contacts.front());
    }
    for (size_t i = 0; i < poses.size(); ++i) {
        clip.frames.push_back(translated(poses[i], moved));
        clip.contacts.push_back(contacts[i]);
    }
    clip.velocity = request.velocity;
    clip.facing = request.facing;
    clip.reach = request.reach;
    clip.rise = request.rise;
    ++stats_.generations;
    stats_.tokens = tokens;
    stats_.frames = static_cast<int>(poses.size());
    const float took = static_cast<float>(now - request.asked);
    stats_.latency = stats_.generations == 1 ? took : stats_.latency + (took - stats_.latency) * 0.2f;
    if (state_ == State::Pending) {
        clip_ = std::move(clip);
        state_ = State::Owning;
        stoodSince_ = -1;
        ++stats_.takeovers;
        ++splice_;
    } else if (state_ == State::Owning) {
        if (now > request.start + kDt) ++stats_.late;
        queued_ = std::move(clip);  // update() swaps it in at its start
    }
}

void Walker::failed(const Request& request, double) {
    if (request.id != pending_) return;
    pending_ = 0;
    ++stats_.rejected;
    if (state_ != State::Native) release("generation failed");
}

void Walker::release(const char* why) {
    if (state_ == State::Native) return;
    state_ = State::Native;
    pending_ = 0;
    clip_ = {};
    queued_ = {};
    reaching_ = false;
    native_.clear();
    stoodSince_ = -1;
    lastRelease_ = why;
    ++splice_;
}

void Walker::shift(Vec2 by) {
    shift_ = shift_ + by;
    for (Clip* clip : {&clip_, &queued_})
        for (Pose& pose : clip->frames) pose = translated(pose, by);
}

float Walker::reachWeight(double now) const {
    if (!clip_.valid() || !(clip_.reach || clip_.rise)) return 0;
    const double begin = clip_.start + (kContext - 1) * kDt;
    const float t = static_cast<float>(std::clamp((now - begin) / std::max(clip_.end() - begin, 1e-3), 0.0, 1.0));
    const float eased = t * t * (3 - 2 * t);
    return clip_.reach ? eased : 1 - eased;
}

Pose Walker::sample(double time) const { return clip_.valid() ? clip_.sample(time) : standPose(); }

Contacts Walker::contacts(double time) const {
    if (!clip_.valid()) return {1, 1, 1, 1};
    const double f = std::clamp((time - clip_.start) * kFps, 0.0, static_cast<double>(clip_.contacts.size() - 1));
    return clip_.contacts[static_cast<size_t>(f + 0.5)];
}

Vec2 Walker::velocity(double time) const {
    if (!clip_.valid() || time >= clip_.end()) return {};
    const double a = std::max(time - 0.5 * kDt, clip_.start), b = std::min(time + 0.5 * kDt, clip_.end());
    if (b - a < 1e-4) return {};
    return (clip_.sample(b).rootXZ() - clip_.sample(a).rootXZ()) * static_cast<float>(1.0 / (b - a));
}

}  // namespace iw
