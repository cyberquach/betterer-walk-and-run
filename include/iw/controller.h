// The walk controller: turns movement input into a stream of generated poses.
//
// It works the way NVIDIA's MotionBricks Scene Preview does. The input is
// smoothed by a spring into a wanted velocity; a target is placed a
// second ahead along that velocity; the model generates the motion from the
// last four poses shown to that target; and before the generated clip runs
// out, or as soon as the input has changed enough, the next one is generated
// from wherever the body then is.
//
// Generation runs on another thread and takes time, so a request is made for
// a moment slightly in the future: its context is what the current clip will
// show then, and the new clip takes over exactly at that moment.
#pragma once
#include <deque>

#include "iw/model.h"

namespace iw {

struct Tuning {
    float forwardSpeed = 1.3f;   // metres per second asked for
    float backSpeed = 0.9f;
    float strafeSpeed = 1.0f;
    float horizon = 1.0f;        // seconds ahead the target is placed
    // How the wanted velocity follows the input, as in NVIDIA's demo: the
    // speed eases up and down, the direction turns, each on its own spring.
    float accelHalflife = 0.6f, decelHalflife = 0.4f;
    float velocityHalflife = 0.2f;  // direction
    // Targets are set this share of the wanted travel ahead (the demo's
    // velocity scale): the model overshoots a little. Sideways and backward
    // it overshoots more.
    float pace = 0.97f, paceAside = 0.86f;
    bool adaptPace = false;      // instead correct the pace from each clip that comes back
    int earlyFrames = 10;        // frames before a clip's end at which the next takes over
    int minTokens = 8, maxTokens = 14;
    float standSeconds = 4.0f;   // hand back to the game after standing this long; 0 never
    float maxLead = 0.45f;       // longest model delay planned for, seconds
    // The pose each clip is generated to arrive in is the one the game's own
    // animation shows for what the character is doing (see Walker::guide).
    bool guided = true;
    // The fastest the model is asked to go each way. Anything faster is the
    // same motion played quicker, up to `maxRate` times.
    float topForward = 4.5f, topBack = 2.5f, topStrafe = 3.0f;
    float maxRate = 1.0f;
    // As NVIDIA's demo aims every clip of a gait at the same frames of a
    // sample clip, aim at the same moment of the game's animation each time
    // (the left foot furthest forward) rather than whichever frame it is on.
    bool keyPose = true;
};

struct Input {
    Vec2 move;         // x to the character's right, z forward, each -1..1
    float facing = 0;  // model heading the character should face
    bool active = false;
    float speed = 0;      // metres per second the game moves the character at; 0: the speeds in Tuning
    bool always = false;  // generated standing too: taken over without input, never handed back for standing
    bool guide = true;    // the game's animation is to be arrived in for what the character is doing now
    int kind = 0;         // what the game's animation is of (walk, run, sneak, fall...): a change asks for a new clip
};

struct Request {
    std::uint64_t id = 0;
    Tensors tensors;
    Alignment alignment;
    std::array<Pose, kContext> context;
    double start = 0;  // when the generated clip begins: the time of the last context pose
    double asked = 0;
    Vec2 shift;        // total leash shift when asked
    Vec2 velocity;     // what the clip is generated for
    float facing = 0;
    int gait = -1;     // which pace it was generated with, -1 while the input was still changing
    bool first = false;
    bool reach = false;  // generated to arrive in `target`, a whole pose
    bool rise = false;   // coming back up from a reach, to `target`
    Pose target;
    bool guided = false; // `target` is the game's own animation pose, placed ahead
    int kind = 0;
    float rate = 1;      // the clip is shown this much quicker than generated
    std::array<Pose, kContext - 1> lead;  // what was shown on the frames before `start`
};

class Walker {
public:
    enum class State { Native, Pending, Owning };
    Tuning tuning;

    void reset();
    // The pose the game shows while the body is its own; the first clip continues it.
    void observeNative(double now, const Pose& pose);
    // The pose the game's animation would show now, every frame whoever owns
    // the body, in the actor's frame: hips over the origin, facing along +z.
    // It is what the next clip is generated to arrive in.
    void guide(double now, const Pose& pose);
    bool guided(double now) const { return tuning.guided && input_.guide && !guide_.empty() && now - guide_.back().first < 0.12; }
    void setInput(const Input& input) { input_ = input; }
    // Once per frame, after setInput.
    void update(double now);
    bool makeRequest(double now, Request* request);
    // `motions` is the model's [64][366] output. May be called from another
    // thread as long as calls into this object are serialised.
    void deliver(const Request& request, const float* motions, int tokens, double now);
    void failed(const Request& request, double now);
    void release(const char* why);
    // Reaching for something: while set, the next clip is generated to arrive
    // in `target` (a whole pose, standing where the body stands) and is held
    // there. Cleared, the body is generated back up into `standing`, and
    // walks on from that.
    void reach(const Pose& target, const Pose& standing) {
        reach_ = target;
        rise_ = standing;
        reachShift_ = shift_;
        reaching_ = true;
    }
    void endReach() { reaching_ = false; }
    bool reaching() const { return reaching_ || clip_.reach || queued_.reach || clip_.rise || queued_.rise; }
    // 0 standing, 1 arrived: how far into the reach the body is shown.
    float reachWeight(double now) const;
    // True once the pose asked for has been arrived at.
    bool reached(double now) const { return clip_.reach && now >= clip_.end() - kDt; }
    // Moves everything generated so far; keeps the body near the capsule.
    void shift(Vec2 by);

    State state() const { return state_; }
    bool owning() const { return state_ == State::Owning; }
    Pose sample(double time) const;
    Contacts contacts(double time) const;
    Vec2 velocity(double time) const;

    // For the status page and the log.
    struct Stats {
        std::uint64_t generations = 0, rejected = 0, late = 0, takeovers = 0;
        int tokens = 0, frames = 0;
        float latency = 0;     // seconds from request to delivery, smoothed
        float lead = 0;        // seconds ahead the last request was made for
        float remaining = 0;   // seconds of clip left
        float asked = 0;       // speed wanted, m/s
        float generated = 0;   // speed of the clip now playing, m/s
        float pace[6] = {1, 1, 1, 1, 1, 1};  // forward, backward, sideways, then the same running: how far ahead targets are set to get the speed asked
        bool keyed = false;    // the last clip asked for arrives in a key pose of the game's animation
        float rate = 1;        // how much quicker than generated the last clip asked for is shown
        float turnRate = 0;    // radians per second the facing is turning at
    };
    const Stats& stats() const { return stats_; }
    const char* lastRelease() const { return lastRelease_; }
    const char* waiting() const { return waiting_; }
    // Bumped whenever the source of the pose changes; the caller blends over it.
    std::uint32_t spliceSerial() const { return splice_; }
    // The velocity the next clip would be generated for.
    Vec2 wantedVelocity() const;

private:
    struct Clip {
        double start = 0;  // time of frames[0]
        std::vector<Pose> frames;
        std::vector<Contacts> contacts;
        Vec2 velocity;
        float facing = 0;
        bool reach = false, rise = false;
        int kind = 0;
        bool valid() const { return frames.size() >= 2; }
        double end() const { return start + (static_cast<double>(frames.size()) - 1) * kDt; }
        Pose sample(double time) const;
    };
    Vec2 inputVelocity() const;
    bool history(double now, double spacing, Pose* context) const;
    using Track = std::deque<std::pair<double, Pose>>;
    static Pose guideAt(const Track& track, double time);
    static constexpr int kKinds = 8;
    Track keys_[kKinds];
    int bucket_ = -1;
    double bucketSince_ = 0;
    float stepNow_ = 0, stepBefore_ = 0;
    float rateFor(Vec2 wanted) const;
    void fill(double now, double start, const Pose* context, bool first, Request* request);

    State state_ = State::Native;
    Input input_;
    Clip clip_, queued_;
    std::deque<std::pair<double, Pose>> native_, guide_;
    float speed_ = 0, speedRate_ = 0, angle_ = 0, angleRate_ = 0;
    Vec2 asked_;  // the velocity the clip last asked for was generated for
    Vec2 velocityAfter(float seconds) const;
    float pace_[6] = {0.97f, 1.25f, 1.25f, 1.0f, 1.1f, 1.1f}, lastFacing_ = 0, turnRate_ = 0;
    double last_ = -1, requested_ = -1e9, stoodSince_ = -1, pendingSince_ = 0;
    std::uint64_t nextId_ = 1, pending_ = 0;
    Vec2 shift_, reachShift_;
    Pose reach_, rise_;
    bool reaching_ = false;
    std::uint32_t splice_ = 0;
    Stats stats_;
    const char* lastRelease_ = "";
    const char* waiting_ = "";
};

}  // namespace iw
