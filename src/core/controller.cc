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
constexpr float kTurnRate = 3.5f;          // radians per second a body turns the way it is going at most
constexpr float kLookAhead = 0.25f;        // seconds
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
    const AnchorBank* bank = anchors;
    *this = {};
    tuning = keep;
    anchors = bank;
}

void Walker::observeNative(double now, const Pose& pose) {
    if (!native_.empty() && (now <= native_.back().first || now - native_.back().first > 0.12)) native_.clear();
    native_.push_back({now, pose});
    while (native_.size() > 2 && now - native_[1].first > kNativeKept) native_.pop_front();
}

// Moves the wanted speed and direction `dt` on toward the input's: the speed
// eases, more slowly up than down, and the direction turns.
void Walker::Wanted::advance(Vec2 goal, const Tuning& tuning, float dt) {
    float want = goal.length();
    const bool moving = speed >= 0.05f;
    const float to = want > 1e-3f ? std::atan2(goal.x, goal.z) : angle;
    // Facing the way it goes, a sharp change of direction is made as a body
    // makes one: slowed for, the more the sharper, and turned through no
    // faster than a body turns, so the way round is a short one and the body
    // is never carried sideways along it.
    if (tuning.faceTravel && moving) {
        const float half = std::cos(wrapAngle(to - angle) * 0.5f);
        want *= 0.25f + 0.75f * half * half;
    }
    springTo(&speed, &speedRate, want, want > speed ? tuning.accelHalflife : tuning.decelHalflife, dt);
    if (goal.length() <= 1e-3f) return;
    // From a stand there is no direction to turn from.
    if (!moving) {
        angle = to, angleRate = 0;
    } else {
        const float before = angle;
        springTo(&angle, &angleRate, angle + wrapAngle(to - angle), tuning.turnHalflife, dt);
        if (tuning.faceTravel) {
            angle = before + std::clamp(angle - before, -kTurnRate * dt, kTurnRate * dt);
            angleRate = std::clamp(angleRate, -kTurnRate, kTurnRate);
        }
    }
    angle = wrapAngle(angle);
}

Vec2 Walker::velocityAfter(float seconds) const {
    Wanted then = wanted_;
    then.advance(aimedVelocity(), tuning, seconds);
    return Vec2{std::sin(then.angle), std::cos(then.angle)} * std::max(then.speed, 0.0f);
}

// How fast the game has been moving the hips over the ground, over the last
// quarter second of its poses.
Vec2 Walker::nativeVelocity() const {
    if (native_.size() < 2) return {};
    const auto& newest = native_.back();
    for (auto it = native_.rbegin() + 1; it != native_.rend(); ++it) {
        const double span = newest.first - it->first;
        if (span < 0.25 && it + 1 != native_.rend()) continue;
        if (span < 0.1) return {};
        return (newest.second.rootXZ() - it->second.rootXZ()) * static_cast<float>(1.0 / span);
    }
    return {};
}

Vec2 Walker::wantedVelocity() const { return velocityAfter(kLookAhead); }

Vec2 Walker::inputVelocity() const {
    Vec2 move = input_.move;
    if (!input_.active || move.length() < kMoveThreshold) return {};
    if (move.length() > 1) move = move.normalized();
    const Vec2 forward = headingDir(input_.facing);
    const Vec2 right{-forward.z, forward.x};
    if (tuning.faceTravel) return (forward * move.z + right * move.x) * tuning.forwardSpeed;
    const float along = move.z * (move.z > 0 ? tuning.forwardSpeed : tuning.backSpeed);
    return forward * along + right * (move.x * tuning.strafeSpeed);
}

// The velocity the input is on its way to: its own, turned to where it is aimed.
Vec2 Walker::aimedVelocity() const {
    const Vec2 now = inputVelocity();
    if (!input_.aimed || now.length() < 1e-3f) return now;
    return headingDir(input_.aim) * now.length();
}

Kind Walker::wantedKind() const {
    // What the input is asking for, not what the springs have got to: the
    // sentence should already say "walks" on the first step.
    const Vec2 goal = inputVelocity();
    const float speed = goal.length();
    const bool sneak = input_.crouched;
    if (speed < 0.15f) {
        const bool turning = !tuning.faceTravel && !stream_.empty() && std::fabs(wrapAngle(input_.facing - headingOf(stream_.at(stream_.last()).pose))) > 0.6f;
        if (turning) return sneak ? Kind::SneakTurn : Kind::Turn;
        return sneak ? Kind::SneakStand : Kind::Stand;
    }
    const Vec2 forward = headingDir(input_.facing);
    // Facing the way it goes, every way is forwards.
    const float along = tuning.faceTravel ? speed : goal.dot(forward);
    const float aside = tuning.faceTravel ? 0.0f : goal.dot(Vec2{-forward.z, forward.x});  // + to the right
    // A sneak has speeds of its own, so its pace is the game's mode, not a speed.
    const bool run = sneak ? input_.fast : speed >= tuning.runAt;
    if (std::fabs(along) >= std::fabs(aside)) {
        if (along >= 0 && !sneak && !run && stairs_ != 0) return stairs_ > 0 ? Kind::StairsUp : Kind::StairsDown;
        if (along >= 0) return sneak ? (run ? Kind::SneakRun : Kind::Sneak) : (run ? Kind::Run : Kind::Walk);
        return sneak ? Kind::SneakBack : (run ? Kind::RunBack : Kind::WalkBack);
    }
    if (aside < 0) return sneak ? Kind::SneakLeft : (run ? Kind::RunLeft : Kind::WalkLeft);
    return sneak ? Kind::SneakRight : (run ? Kind::RunRight : Kind::WalkRight);
}

void Walker::update(double now) {
    const float dt = last_ < 0 ? 0.0f : static_cast<float>(std::clamp(now - last_, 0.0, 0.1));
    last_ = now;
    const Vec2 goal = aimedVelocity();
    // While the game owns the body the springs start from how it is moving
    // the body: out of a sprint, a roll or a jump the walk carries on at that
    // pace and eases to what is asked, instead of starting from a stand.
    if (state_ == State::Native) {
        wanted_.speedRate = wanted_.angleRate = 0;
        const Vec2 carried = nativeVelocity();
        wanted_.speed = carried.length() < 0.3f ? 0.0f : std::min(carried.length(), kTopSpeed);
        if (wanted_.speed > 0) wanted_.angle = std::atan2(carried.x, carried.z);
    }
    wanted_.advance(goal, tuning, dt);
    // How fast the facing is being turned, so a steady turn (steering with
    // the mouse) can be led instead of followed. A snap of the camera is not a rate.
    const float turned = wrapAngle(input_.facing - lastFacing_);
    lastFacing_ = input_.facing;
    const float rate = dt > 1e-4f && std::fabs(turned) < 0.35f ? std::clamp(turned / dt, -2.5f, 2.5f) : 0.0f;
    turnRate_ = rate + (turnRate_ - rate) * decay(dt, 0.12f);
    stats_.turnRate = turnRate_;
    stats_.asked = goal.length();
    // Stairs: taken for them at one steepness and let go of at a gentler one,
    // so the sentence does not change with every step.
    const float steep = tuning.stairsAt > 0 && goal.length() > 0.15f ? input_.slope / tuning.stairsAt : 0.0f;
    if (std::fabs(steep) >= 1) stairs_ = steep > 0 ? 1 : -1;
    else if (std::fabs(steep) < 0.6f || steep * static_cast<float>(stairs_) < 0) stairs_ = 0;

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
        } else if (now > stream_.end() + 0.75) {
            release("the model did not answer in time");
        } else if (goal.length() < 1e-3f && stats_.generated < 0.15f) {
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

// Starts holding the body to the kind's clip from `start`, at the moment of
// the clip whose feet are most nearly where the body's are now: the steps
// carry on, and it is the rest of the body that is brought back.
void Walker::beginAnchor(Kind kind, const Anchor& anchor, double start, const Pose& from) {
    anchorKind_ = kind;
    anchorFrom_ = start;
    anchorOffset_ = 0;
    ++stats_.holds;
    const int size = static_cast<int>(anchor.poses.size());
    if (size < 2) return;
    auto feet = [](const Pose& pose) {
        const Positions p = positionsOf(pose);
        const Quat back = Quat::rotY(-headingOf(p));
        return std::array<Vec3, 2>{back.rotate(p[kLeftFoot] - p[kHips]), back.rotate(p[kRightFoot] - p[kHips])};
    };
    const auto now = feet(from);
    // Not so late in the clip that the hold would run off its end.
    const int latest = std::max(size - static_cast<int>(tuning.anchorSeconds * kFps) - 2, 1);
    float best = 1e9f;
    for (int k = 0; k < latest; ++k) {
        const auto then = feet(anchor.poses[static_cast<size_t>(k)]);
        const float d = (then[0] - now[0]).dot(then[0] - now[0]) + (then[1] - now[1]).dot(then[1] - now[1]);
        if (d < best) best = d, anchorOffset_ = k;
    }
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
    stats_.held = 0;

    // The path: from where the hips are, along the velocity the springs
    // will take the input to, facing where the character should face by then.
    Wanted then = wanted_;
    const Vec2 goal = aimedVelocity();
    then.advance(goal, tuning, lead);
    // The kind's own clip, to be held to for a while when the kind has
    // just changed or has gone long without.
    const std::shared_ptr<const Anchor> anchor = anchors && tuning.anchorSeconds > 0 ? anchors->get(kind) : nullptr;
    if (!anchor || anchor->poses.empty()) {
        anchorKind_ = Kind::Count;
    } else if (kind != anchorKind_ || (anchor->poses.size() > 1 && tuning.anchorEvery > 0 && start - anchorFrom_ > tuning.anchorEvery)) {
        beginAnchor(kind, *anchor, start, last);
    }
    const bool holding = anchorKind_ == kind && anchor;
    const int size = holding ? static_cast<int>(anchor->poses.size()) : 0;
    const int between = std::max(tuning.anchorFrames, 4);
    Vec2 at = last.rootXZ();
    const int every = std::clamp(tuning.waypointFrames, 2, kGenerated);
    float travelled = 0;
    for (int f = 0; f < kGenerated; ++f) {
        then.advance(goal, tuning, kDt);
        float speed = std::max(then.speed, 0.0f);
        Vec2 velocity = Vec2{std::sin(then.angle), std::cos(then.angle)} * speed;
        const float time = (f + 1) * kDt;
        if (tuning.faceTravel && goal.length() > 0.15f) {
            // The body goes the way it faces, and it can only turn so fast
            // from how it faces now: the way round is the body's own turn,
            // not one begun while the model was still being asked, which the
            // hips would be sent along with the body still facing the old way.
            // What is left of the turn is slowed for.
            const float to = std::atan2(goal.x, goal.z);
            const float way = current + std::clamp(wrapAngle(to - current), -kTurnRate * time, kTurnRate * time);
            const float half = std::cos(wrapAngle(to - way) * 0.5f);
            speed = std::min(speed, goal.length() * std::max(half * half, 0.1f));
            velocity = headingDir(way) * speed;
        }
        at = at + velocity * kDt;
        travelled += velocity.length() * kDt;
        // A turn is taken at a pace a body can turn at.
        // Only a slow, steady turn is led: a quick look somewhere else
        // ends where it ends, and leading it carries the body past.
        const float steady = 1.0f - std::clamp((std::fabs(turnRate_) - 1.0f) / 0.6f, 0.0f, 1.0f);
        // Facing the way it goes: the way the path runs at this point, and
        // standing, the way the body already faces.
        const float ahead = tuning.faceTravel ? (goal.length() > 0.15f ? std::atan2(goal.x, goal.z) : current)
                                              : input_.facing + turnRate_ * std::min(lead + time, 1.0f) * tuning.turnLead * steady;
        const float turn = std::clamp(wrapAngle(ahead - current), -3.5f * time, 3.5f * time);
        // A whole pose of the clip: only once the body is going at the
        // clip's speed, and never in the next half second, which is the
        // model's to get there in.
        const long long n = std::llround((start - anchorFrom_) * kFps) + f + 1;
        if (holding && f >= 9 && n >= 0 && n < static_cast<long long>(tuning.anchorSeconds * kFps) && n % between == between - 1 &&
            std::fabs(speed - anchor->speed) <= std::max(0.25f * anchor->speed, 0.1f)) {
            c.body(f, turned(anchor->poses[static_cast<size_t>((anchorOffset_ + n) % size)], current + turn, at));
            pull = std::max(pull, tuning.anchorGuidance);
            ++stats_.held;
            continue;
        }
        // The model climbs the stairs it is told of, and the ground under
        // the body is the game's: the hips are kept at walking height on
        // every frame, and the real steps are added by the feet's own layer.
        if (kind == Kind::StairsUp || kind == Kind::StairsDown) {
            c.height(f, std::clamp(last.root.y, 0.86f, 0.96f));
            pull = std::max(pull, tuning.anchorGuidance);
        }
        if (f % every != every - 1) continue;
        if (tuning.facePath) c.path(f, at, current + turn);
        else c.place(f, at);
    }
    request->velocity = velocityAfter(lead + kLookAhead);
    // Standing, the hips have no path to follow but the place they are in.
    if (travelled < 0.05f && goal.length() < 1e-3f) request->velocity = {};
    request->kind = kind;
    request->textGuidance = tuning.textGuidance;
    request->constraintGuidance = pull;
    asked_ = request->velocity;
    askedKind_ = kind;
    askedFacing_ = input_.facing;
    askedAim_ = input_.aimed ? input_.aim : input_.facing;
    pending_ = request->id;
    requested_ = now;
    stats_.lead = lead;
    stats_.kind = kind;
    stats_.constraints = c.count();
}

bool Walker::makeRequest(double now, Request* request) {
    waiting_ = "";
    if (pending_ || !input_.active) return false;
    std::array<Pose, kHistory> history;
    if (state_ == State::Native) {
        if (!input_.always && inputVelocity().length() < 1e-3f) {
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
    if (now - requested_ < kMinInterval) return false;
    const float remaining = static_cast<float>(stream_.end() - now);
    bool due = remaining < tuning.keepAhead;
    if (!due) {
        // A new generation when the wanted speed has moved by three tenths
        // of the range left to it, and no less than a tenth of the top speed;
        // when the direction has turned; when the facing has; or when the
        // kind of movement is another.
        const Vec2 wanted = wantedVelocity();
        const float a = wanted.length(), b = asked_.length();
        const float range = a > b ? std::max(kTopSpeed - b, 0.0f) : b;
        due = (a > 1e-3f && b <= 1e-3f) || std::fabs(a - b) > std::max(range * kSpeedChange, kTopSpeed * 0.1f) ||
              (a > 0.15f && b > 0.15f && wanted.dot(asked_) < kDirectionChange * a * b) ||
              (!tuning.faceTravel && std::fabs(wrapAngle(input_.facing - askedFacing_)) > kFacingChange) ||
              (input_.aimed && std::fabs(wrapAngle(input_.aim - askedAim_)) > kFacingChange) || wantedKind() != askedKind_;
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
    // A generation that leaves the ground or bolts is not usable.
    const float low = 0.45f, high = 1.35f;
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
        // The new frames take the place of what was planned after the commit frame.
        const size_t from = static_cast<size_t>(request.commit - stream_.first) + 1;
        for (size_t i = 0; i < frames.size(); ++i) {
            if (from + i < stream_.frames.size()) stream_.frames[from + i] = frames[i];
            else stream_.frames.push_back(frames[i]);
        }
        stream_.frames.resize(from + frames.size());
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
    native_.clear();
    stoodSince_ = -1;
    anchorKind_ = Kind::Count;
    lastRelease_ = why;
    ++splice_;
}

void Walker::shift(Vec2 by) {
    shift_ = shift_ + by;
    for (Frame& frame : stream_.frames) frame.pose = translated(frame.pose, by);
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
