#include "iw/controller.h"

namespace iw {
namespace {
constexpr float kMoveThreshold = 0.1f;     // input below this is standing
constexpr float kSpeedChange = 0.3f;       // share of the speed range left that asks for a new generation
constexpr float kTopSpeed = 4.5f;          // metres per second
constexpr float kDirectionChange = 0.92f;  // cosine between wanted directions
constexpr float kFacingChange = 0.26f;     // radians
constexpr double kMinInterval = 0.15;      // seconds between requests
constexpr double kNativeKept = 2.2;        // seconds of the game's poses kept
constexpr float kLookAhead = 0.25f;        // seconds
constexpr int kReachFrames = 16;           // frames a reach takes to arrive
constexpr int kKeptBehind = kHistory + 8;  // frames kept behind the one shown
}  // namespace

long long Walker::Stream::indexAtOrAfter(double time) const {
    return static_cast<long long>(std::ceil((time - origin) / kDt - 1e-6));
}

const Frame& Walker::Stream::at(long long index) const {
    return frames[static_cast<size_t>(std::clamp(index, first, last()) - first)];
}

Pose Walker::Stream::sample(double time) const {
    const double f = std::clamp((time - origin) / kDt, static_cast<double>(first), static_cast<double>(last()));
    const long long a = static_cast<long long>(std::floor(f)), b = std::min(a + 1, last());
    return blend(at(a).pose, at(b).pose, static_cast<float>(f - static_cast<double>(a)));
}

void Walker::reset() {
    const Tuning keep = tuning;
    *this = {};
    tuning = keep;
}

void Walker::observeNative(double now, const Pose& pose) {
    if (!native_.empty() && (now <= native_.back().first || now - native_.back().first > 0.12)) native_.clear();
    native_.push_back({now, pose});
    while (native_.size() > 2 && now - native_[1].first > kNativeKept) native_.pop_front();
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

Vec2 Walker::wantedVelocity() const { return velocityAfter(kLookAhead); }

Vec2 Walker::inputVelocity() const {
    Vec2 move = input_.move;
    if (!input_.active || move.length() < kMoveThreshold) return {};
    if (move.length() > 1) move = move.normalized();
    const Vec2 forward = headingDir(input_.facing);
    const Vec2 right{-forward.z, forward.x};
    const float along = move.z * (move.z > 0 ? tuning.forwardSpeed : tuning.backSpeed);
    return forward * along + right * (move.x * tuning.strafeSpeed);
}

Kind Walker::wantedKind() const {
    // What the input is asking for, not what the springs have got to: the
    // sentence should already say "walks" on the first step.
    const Vec2 goal = inputVelocity();
    const float speed = goal.length();
    const bool sneak = input_.crouched;
    if (speed < 0.15f) {
        const bool turning = !stream_.empty() && std::fabs(wrapAngle(input_.facing - headingOf(stream_.at(stream_.last()).pose))) > 0.6f;
        if (turning) return sneak ? Kind::SneakTurn : Kind::Turn;
        return sneak ? Kind::SneakStand : Kind::Stand;
    }
    const Vec2 forward = headingDir(input_.facing);
    const float along = goal.dot(forward), aside = goal.dot(Vec2{-forward.z, forward.x});  // + to the right
    const bool run = speed >= tuning.runAt;
    if (std::fabs(along) >= std::fabs(aside)) {
        if (along >= 0) return sneak ? (run ? Kind::SneakRun : Kind::Sneak) : (run ? Kind::Run : Kind::Walk);
        return sneak ? Kind::SneakBack : (run ? Kind::RunBack : Kind::WalkBack);
    }
    if (aside < 0) return sneak ? Kind::SneakLeft : (run ? Kind::RunLeft : Kind::WalkLeft);
    return sneak ? Kind::SneakRight : (run ? Kind::RunRight : Kind::WalkRight);
}

void Walker::update(double now) {
    const float dt = last_ < 0 ? 0.0f : static_cast<float>(std::clamp(now - last_, 0.0, 0.1));
    last_ = now;
    const Vec2 goal = inputVelocity();
    // Nothing to smooth from while the game owns the body.
    if (state_ == State::Native) wanted_.speed = wanted_.speedRate = wanted_.angleRate = 0;
    wanted_.advance(goal, tuning, dt);
    // How fast the facing is being turned, so a steady turn (steering with
    // the mouse) can be led instead of followed. A snap of the camera is not a rate.
    const float turned = wrapAngle(input_.facing - lastFacing_);
    lastFacing_ = input_.facing;
    const float rate = dt > 1e-4f && std::fabs(turned) < 0.35f ? std::clamp(turned / dt, -2.5f, 2.5f) : 0.0f;
    turnRate_ = rate + (turnRate_ - rate) * decay(dt, 0.12f);
    stats_.turnRate = turnRate_;
    stats_.asked = goal.length();

    if (moving_ && now > moveStart_ + move_.seconds()) moving_ = false;
    if (reachStage_ == 2 && now >= riseEnd_) reachStage_ = 0;
    if (state_ == State::Pending) {
        if (!input_.active) release("walk mode ended");
        else if (now - pendingSince_ > 3.0) release("the model did not answer in time");
    } else if (state_ == State::Owning) {
        while (stream_.frames.size() > 2 && stream_.timeOf(stream_.first + kKeptBehind) < now) {
            stream_.frames.pop_front();
            ++stream_.first;
        }
        stats_.remaining = static_cast<float>(stream_.end() - now);
        stats_.generated = velocity(now).length();
        if (!input_.active) {
            release("walk mode ended");
        } else if (now > stream_.end() + (reachStage_ == 1 ? 3.0 : 0.75)) {
            release("the model did not answer in time");
        } else if (goal.length() < 1e-3f && stats_.generated < 0.15f && !reaching() && !moving()) {
            if (stoodSince_ < 0) stoodSince_ = now;
            if (!input_.always && tuning.standSeconds > 0 && now - stoodSince_ > tuning.standSeconds) release("standing still");
        } else {
            stoodSince_ = -1;
        }
    }
}

// Forty poses a twentieth of a second apart, the last at `from`, out of the
// game's own. Where the record does not reach back two seconds, its oldest
// pose stands in: the body is then taken to have been still before.
bool Walker::nativeHistory(double from, Pose* history) const {
    if (native_.size() < 2 || from - native_.front().first < 0.25) return false;
    size_t b = 1;
    for (int i = 0; i < kHistory; ++i) {
        const double time = std::max(from - (kHistory - 1 - i) * static_cast<double>(kDt), native_.front().first);
        while (b + 1 < native_.size() && native_[b].first < time) ++b;
        const auto& [ta, pa] = native_[b - 1];
        const auto& [tb, pb] = native_[b];
        history[i] = blend(pa, pb, static_cast<float>(std::clamp((time - ta) / std::max(tb - ta, 1e-6), 0.0, 1.0)));
    }
    return true;
}

// The pose the record has at `time` into the move, seen from where the
// capsule stands now.
Pose Walker::movePose(double time) const {
    const double seen = moveSeen_ - moveStart_;
    const Vec2 was = move_.capsuleAt(seen);
    Pose pose = move_.pose(time);
    pose.root.x -= was.x;
    pose.root.z -= was.z;
    return turned(pose, moveFacing_ - move_.yawAt(seen), moveAt_);
}

void Walker::fill(double now, long long commit, double start, const Pose* history, bool first, Request* request) {
    const Pose& last = history[kHistory - 1];
    const Vec3 origin{last.root.x, 0, last.root.z};
    request->id = nextId_++;
    request->history.resize(static_cast<size_t>(kHistory) * kFeatures);
    encodeHistory(history, origin, request->history.data(), &request->heading);
    request->origin = origin;
    request->commit = commit;
    request->start = start;
    request->asked = now;
    request->shift = shift_;
    request->facing = input_.facing;
    request->first = first;
    request->lead.clear();
    if (first) request->lead.assign(history, history + kHistory);
    Constraints& c = request->constraints;
    c.clear(origin);

    const float lead = static_cast<float>(start - now);
    const float current = headingOf(last);
    Kind kind = wantedKind();
    float pull = tuning.pathGuidance;
    request->reach = request->rise = request->move = false;

    // A recorded move: wherever the frames to come fall inside it, they are
    // held to its path, and every few frames to its whole pose.
    int moveFrames = 0;
    if (!reaching_ && reachStage_ == 1) {
        reachStage_ = 2;
        riseBegin_ = start;
        riseEnd_ = start + kReachFrames * static_cast<double>(kDt);
    }
    if (moving_ && !first) {
        const int every = std::max(tuning.keyframeFrames, 1);
        const double length = move_.seconds();
        for (int f = 0; f < kGenerated; ++f) {
            const double time = start + (f + 1) * static_cast<double>(kDt) - moveStart_;
            if (time < 0 || time > length) continue;
            const Pose pose = movePose(time);
            const long long frame = static_cast<long long>(std::llround(time * kFps));
            // The last pose of the record is always one of them: the move ends where it ended.
            if (frame % every == 0 || time + kDt > length) c.body(f, pose);
            else c.path(f, pose.rootXZ(), headingOf(pose));
            ++moveFrames;
        }
    }
    if (moveFrames > 0) {
        request->move = true;
        kind = moveKind_;
        pull = tuning.poseGuidance;
        request->velocity = {};
    } else if (reaching_) {
        // Down into the pose asked for, and held in it.
        if (reachStage_ != 1) {
            reachBegin_ = start;
            reachArrive_ = start + kReachFrames * static_cast<double>(kDt);
            reachStage_ = 1;
        }
        const Pose target = translated(reach_, shift_ - reachShift_);
        for (int f = 0; f < kGenerated; ++f) {
            const double time = start + (f + 1) * static_cast<double>(kDt);
            if (time + 1e-6 < reachArrive_) continue;
            if (f % 4 == 3 || time - kDt + 1e-6 < reachArrive_) c.body(f, target);
        }
        request->reach = true;
        kind = Kind::PickUp;
        pull = tuning.poseGuidance;
        request->velocity = {};
    } else if (reachStage_ == 2 && start < riseEnd_ - 2 * kDt) {
        // And up again the same way, before any walking.
        const Pose target = translated(rise_, shift_ - reachShift_);
        for (int f = 0; f < kGenerated; ++f) {
            const double time = start + (f + 1) * static_cast<double>(kDt);
            if (time + 1e-6 >= riseEnd_ && (f % 8 == 7 || time - kDt + 1e-6 < riseEnd_)) c.body(f, target);
        }
        request->rise = true;
        kind = Kind::Rise;
        pull = tuning.poseGuidance;
        request->velocity = {};
    } else {
        // The path: from where the hips are, along the velocity the springs
        // will take the input to, facing where the character should face by then.
        Wanted then = wanted_;
        const Vec2 goal = inputVelocity();
        then.advance(goal, tuning, lead);
        Vec2 at = last.rootXZ();
        const int every = std::clamp(tuning.waypointFrames, 2, kGenerated);
        float travelled = 0;
        for (int f = 0; f < kGenerated; ++f) {
            then.advance(goal, tuning, kDt);
            const Vec2 velocity = Vec2{std::sin(then.angle), std::cos(then.angle)} * std::max(then.speed, 0.0f);
            at = at + velocity * kDt;
            travelled += velocity.length() * kDt;
            if (f % every != every - 1) continue;
            const float time = (f + 1) * kDt;
            // A turn is taken at a pace a body can turn at.
            const float ahead = input_.facing + turnRate_ * std::min(lead + time, 1.0f) * 0.7f;
            const float turn = std::clamp(wrapAngle(ahead - current), -3.5f * time, 3.5f * time);
            if (tuning.facePath) c.path(f, at, current + turn);
            else c.place(f, at);
        }
        request->velocity = velocityAfter(lead + kLookAhead);
        // Standing, the hips have no path to follow but the place they are in.
        if (travelled < 0.05f && goal.length() < 1e-3f) request->velocity = {};
    }
    request->kind = kind;
    request->textGuidance = tuning.textGuidance;
    request->constraintGuidance = pull;
    asked_ = request->velocity;
    askedKind_ = kind;
    askedFacing_ = input_.facing;
    pending_ = request->id;
    requested_ = now;
    moveFresh_ = false;
    stats_.lead = lead;
    stats_.kind = kind;
    stats_.constraints = c.count();
}

bool Walker::makeRequest(double now, Request* request) {
    waiting_ = "";
    if (pending_ || !input_.active) return false;
    std::array<Pose, kHistory> history;
    if (state_ == State::Native) {
        if (!input_.always && !reaching_ && inputVelocity().length() < 1e-3f) {
            waiting_ = "no movement input";
            return false;
        }
        // The game shows its pose after this is called each frame, so the
        // newest pose recorded is the previous frame's: continue from there.
        const double from = native_.empty() ? now : native_.back().first;
        if (now - from > 0.12 || !nativeHistory(from, history.data())) {
            waiting_ = "not enough of the game's own poses recorded yet";
            return false;
        }
        fill(now, 0, from, history.data(), true, request);
        state_ = State::Pending;
        pendingSince_ = now;
        return true;
    }
    if (state_ != State::Owning || stream_.empty()) return false;
    const bool urgent = moveFresh_ || (reaching_ && reachStage_ != 1) || (!reaching_ && reachStage_ == 1);
    if (!urgent && now - requested_ < kMinInterval) return false;
    const float remaining = static_cast<float>(stream_.end() - now);
    bool due = urgent || remaining < tuning.keepAhead;
    // Through a move the capsule is someone else's and may not go where the
    // record went: generated again often, from where it is.
    if (moving_ && now - requested_ > 0.4) due = true;
    if (!due && !moving_ && reachStage_ == 0) {
        // A new generation when the wanted speed has moved by three tenths
        // of the range left to it, and no less than a tenth of the top speed;
        // when the direction has turned; when the facing has; or when the
        // kind of movement is another.
        const Vec2 wanted = wantedVelocity();
        const float a = wanted.length(), b = asked_.length();
        const float range = a > b ? std::max(kTopSpeed - b, 0.0f) : b;
        due = (a > 1e-3f && b <= 1e-3f) || std::fabs(a - b) > std::max(range * kSpeedChange, kTopSpeed * 0.1f) ||
              (a > 0.15f && b > 0.15f && wanted.dot(asked_) < kDirectionChange * a * b) ||
              std::fabs(wrapAngle(input_.facing - askedFacing_)) > kFacingChange || wantedKind() != askedKind_;
    }
    if (!due) return false;
    const double lead = std::clamp(stats_.latency * 1.25 + 0.03, 0.05, static_cast<double>(tuning.maxLead));
    const long long commit = std::clamp(stream_.indexAtOrAfter(now + lead), stream_.first, stream_.last());
    for (int i = 0; i < kHistory; ++i) history[i] = stream_.at(commit - (kHistory - 1 - i)).pose;
    fill(now, commit, stream_.timeOf(commit), history.data(), false, request);
    return true;
}

void Walker::deliver(const Request& request, const float* features, double now) {
    if (request.id != pending_) return;  // released or reset meanwhile
    pending_ = 0;
    std::vector<Frame> frames(kGenerated);
    bool ok = features != nullptr;
    // A generation that leaves the ground or bolts is not usable. One that
    // goes through poses may go as low or as high as they do.
    const bool posed = request.reach || request.rise || request.move;
    const float low = posed ? 0.1f : 0.45f, high = posed ? 2.6f : 1.35f;
    float travelled = 0;
    for (int f = 0; f < kGenerated && ok; ++f) {
        ok = decodeFrame(features + static_cast<size_t>(kHistory + f) * kFeatures, request.origin, &frames[f]);
        ok = ok && frames[f].pose.root.y > low && frames[f].pose.root.y < high;
        if (ok && f) travelled += (frames[f].pose.rootXZ() - frames[f - 1].pose.rootXZ()).length();
    }
    ok = ok && travelled / ((kGenerated - 1) * kDt) < 9.0f;
    if (!ok) {
        ++stats_.rejected;
        // What was generated before still plays; only with nothing to show is the body handed back.
        if (state_ == State::Pending) release("the model returned an unusable generation");
        return;
    }
    const Vec2 moved = shift_ - request.shift;
    for (Frame& frame : frames) frame.pose = translated(frame.pose, moved);
    ++stats_.generations;
    stats_.frames = kGenerated;
    const float took = static_cast<float>(now - request.asked);
    stats_.latency = stats_.generations == 1 ? took : stats_.latency + (took - stats_.latency) * 0.2f;
    if (state_ == State::Pending) {
        stream_.frames.clear();
        for (const Pose& pose : request.lead) stream_.frames.push_back({translated(pose, moved), frames.front().contacts});
        stream_.first = -(kHistory - 1);
        stream_.origin = request.start;
        stream_.frames.insert(stream_.frames.end(), frames.begin(), frames.end());
        state_ = State::Owning;
        stoodSince_ = -1;
        ++stats_.takeovers;
        ++splice_;
    } else if (state_ == State::Owning) {
        if (request.commit < stream_.first || request.commit > stream_.last()) {
            ++stats_.rejected;
            return;
        }
        if (now > request.start + kDt) {
            // What has been shown since is not what was generated: blend over the join.
            ++stats_.late;
            ++splice_;
        }
        // The new frames take the place of what was planned after the commit
        // frame; a record that runs on beyond them stays.
        const size_t from = static_cast<size_t>(request.commit - stream_.first) + 1;
        for (size_t i = 0; i < frames.size(); ++i) {
            if (from + i < stream_.frames.size()) stream_.frames[from + i] = frames[i];
            else stream_.frames.push_back(frames[i]);
        }
        if (!moving_) stream_.frames.resize(from + frames.size());
    } else {
        return;
    }
}

void Walker::failed(const Request& request, double) {
    if (request.id != pending_) return;
    pending_ = 0;
    ++stats_.rejected;
    if (state_ == State::Pending) release("generation failed");
}

void Walker::release(const char* why) {
    if (state_ == State::Native) return;
    state_ = State::Native;
    pending_ = 0;
    stream_ = {};
    reaching_ = false;
    reachStage_ = 0;
    moving_ = false;
    native_.clear();
    stoodSince_ = -1;
    lastRelease_ = why;
    ++splice_;
}

void Walker::shift(Vec2 by) {
    shift_ = shift_ + by;
    for (Frame& frame : stream_.frames) frame.pose = translated(frame.pose, by);
}

void Walker::reach(const Pose& target, const Pose& standing) {
    reach_ = target;
    rise_ = standing;
    reachShift_ = shift_;
    reaching_ = true;
}

void Walker::play(const Move& move, Kind kind, double start, Vec2 capsule, float facing) {
    if (state_ != State::Owning || !move.usable() || stream_.empty()) return;
    move_ = move;
    moveKind_ = kind;
    moveStart_ = moveSeen_ = start;
    moveAt_ = capsule;
    moveFacing_ = facing;
    moving_ = moveFresh_ = true;
    // The record itself from here on; the generations to come replace it.
    const long long from = std::clamp(stream_.indexAtOrAfter(start), stream_.first, stream_.last() + 1);
    const Contacts contacts = stream_.at(from).contacts;
    stream_.frames.resize(static_cast<size_t>(from - stream_.first));
    for (long long i = from;; ++i) {
        const double time = stream_.timeOf(i) - start;
        if (time > move.seconds() + kDt) break;
        stream_.frames.push_back({movePose(std::max(time, 0.0)), contacts});
    }
    ++splice_;
}

void Walker::followMove(double now, Vec2 capsule, float facing) {
    if (!moving_ || !move_.usable()) return;
    // How the record has the capsule move over this frame, turned as the
    // character is turned now; whatever else the capsule did, the body does too.
    const double a = moveSeen_ - moveStart_, b = now - moveStart_;
    const Vec2 step = move_.capsuleAt(b) - move_.capsuleAt(a);
    const Vec3 recorded = Quat::rotY(facing - move_.yawAt(b)).rotate({step.x, 0, step.z});
    const Vec2 by = (capsule - moveAt_) - Vec2{recorded.x, recorded.z};
    if (by.length() > 1e-5f && by.length() < 1.0f) shift(by);
    moveAt_ = capsule;
    moveFacing_ = facing;
    moveSeen_ = now;
}

float Walker::reachWeight(double now) const {
    auto eased = [](double t) {
        const float c = static_cast<float>(std::clamp(t, 0.0, 1.0));
        return c * c * (3 - 2 * c);
    };
    if (reachStage_ == 1) return eased((now - reachBegin_) / std::max(reachArrive_ - reachBegin_, 1e-3));
    if (reachStage_ == 2) return 1 - eased((now - riseBegin_) / std::max(riseEnd_ - riseBegin_, 1e-3));
    return 0;
}

Pose Walker::sample(double time) const { return stream_.empty() ? standPose() : stream_.sample(time); }

Contacts Walker::contacts(double time) const {
    if (stream_.empty()) return {1, 1, 1, 1};
    return stream_.at(static_cast<long long>(std::llround((time - stream_.origin) / kDt))).contacts;
}

Vec2 Walker::velocity(double time) const {
    if (stream_.frames.size() < 2 || time >= stream_.end()) return {};
    const double a = std::max(time - 0.5 * kDt, stream_.timeOf(stream_.first)), b = std::min(time + 0.5 * kDt, stream_.end());
    if (b - a < 1e-4) return {};
    return (stream_.sample(b).rootXZ() - stream_.sample(a).rootXZ()) * static_cast<float>(1.0 / (b - a));
}

}  // namespace iw
