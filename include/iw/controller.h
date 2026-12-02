// The walk controller: turns movement input into a stream of generated poses.
//
// The body is a stream of poses on a 20 Hz grid. NVIDIA's ARDY model continues
// the last two seconds of it, whatever they were (the game's own animation
// at first, its own output afterwards), with two seconds more, steered by a
// sentence for the kind of movement and by a path: where the hips should be
// and which way they should face every half second, laid along the velocity
// the input asks for. Before what has been generated runs short, or as soon
// as the input has changed enough, the stream is generated again from a
// moment slightly ahead.
//
// Generation runs on another thread and takes time (a third of a second on a
// CPU), so a request is made for a frame slightly in the future: its history
// is what the stream will have shown by then, and the new frames replace
// what was planned after that frame.
//
// What is shown is read off a smooth curve through the grid's poses (spline
// in iw/skeleton.h), at whatever rate the game draws: sixty frames a second
// of it move as evenly as the twenty they are made from.
#pragma once
#include <deque>

#include "iw/anchors.h"
#include "iw/ardy.h"
#include "iw/prompts.h"

namespace iw {

struct Tuning {
    float forwardSpeed = 2.0f;   // metres per second asked for
    float backSpeed = 0.9f;
    float strafeSpeed = 1.0f;
    // How the wanted velocity follows the input: the speed eases up and down,
    // the direction turns, each on its own spring.
    float accelHalflife = 0.35f, decelHalflife = 0.35f;
    // Facing the way it goes, this is also how the path ahead bends from the
    // way the body is going on to a new one: longer, a wider and gentler bend.
    float turnHalflife = 0.35f;
    float runAt = 2.2f;          // metres per second from which the run sentences are used
    // Rise per metre along the way from which a walk forward is generated
    // under the stairs sentences; back on the walk's own below six tenths of it. 0 never.
    float stairsAt = 0.0f;
    float keepAhead = 1.2f;      // seconds of generated motion kept ahead before generating again
    float standSeconds = 2.0f;   // hand back to the game after standing this long; 0 never
    // Coming to a stand, the body is generated into the pose the game's idle
    // is showing underneath and handed back as it arrives there, instead of
    // after standSeconds of a stand of the model's own.
    bool idleInto = true;
    float maxLead = 0.8f;        // longest model delay planned for, seconds
    // How strongly the sentence and the constraints pull (classifier-free guidance).
    float textGuidance = 3.5f, pathGuidance = 1.5f;
    int waypointFrames = 10;     // frames between the points of the path
    bool facePath = true;        // the path also says which way to face
    // The body turns to face the way it is going, and walks or runs there
    // forwards: a change of direction is a turn, which the model does well,
    // not a change from a walk to a sidestep under a body that looks ahead.
    // Off, the body faces where the input's facing says and steps sideways or back.
    bool faceTravel = true;
    // From a stand, a walk that is to go far from the way the body faces
    // begins with a turn on the spot, under the turning sentence, and steps
    // off once the body faces the way. A run leans round as it goes.
    bool turnFirst = true;
    float turnLead = 0.35f;      // seconds a slow, steady turn of the facing is led by
    // After every change of the kind of movement, and every so often within
    // one, the body is held this long to whole poses of the kind's own clip
    // (iw/anchors.h): what the last movement left in the arms and the back
    // does not carry on into this one.
    float anchorSeconds = 2.0f;  // 0: never held
    float anchorEvery = 3.0f;    // seconds from one hold to the next while the movement stays the same; 0: only at a change
    float anchorGuidance = 2.0f; // the constraints' pull while held
    int anchorFrames = 20;       // frames between the poses held to
};

struct Input {
    Vec2 move;         // x to the character's right, z forward, each -1..1
    float facing = 0;  // model heading the character should face
    bool active = false;
    bool always = false;  // generated standing too: taken over without input, never handed back for standing
    bool crouched = false;  // sneaking: the sneak sentences are used
    // Where the way of going is being turned to, when that is known ahead of
    // the turn itself: the path ahead bends on to it.
    bool aimed = false;
    float aim = 0;  // model heading
    bool fast = false;      // run mode: while sneaking, the fast sneak's sentence rather than the creep's
    float slope = 0;        // rise per metre of the ground along `move`: + uphill
    // The game has an animation of its own for this ground playing underneath
    // (the stairs or slope animation Open Animation Replacer picked): the body
    // is generated into that animation as it will be a moment on, handed back
    // there, and not taken again while this lasts.
    bool yield = false;
};

struct Request {
    std::uint64_t id = 0;
    std::vector<float> history;  // [40][330]
    float heading = 0;
    Constraints constraints;
    Kind kind = Kind::Stand;
    float textGuidance = 0, constraintGuidance = 0;
    Vec3 origin;
    long long commit = 0;  // the stream frame the new ones follow
    double start = 0;      // its time
    double asked = 0;
    Vec2 shift;            // total leash shift when asked
    Vec2 velocity;         // what was asked for
    float facing = 0;
    bool first = false;
    std::vector<Pose> lead;  // on a first request, the history itself
    double landing = -1;     // when these frames arrive in the game's idle pose, if they do
    double yielding = -1;    // when they arrive in the game's own moving animation, if they do
    std::vector<float> way;  // the heading the path runs at on every frame generated, not wrapped
};

// The game's poses underneath as they were recorded, oldest first, each with
// its time: in the character's own frame, the capsule at the origin.
using PoseRecord = std::deque<std::pair<double, Pose>>;
// How long the cycle is that a record of a walk, a climb or any other
// repeating movement goes round in: the time back from its newest pose to
// the pose most like it, between four tenths of a second and two seconds.
// 0 where the record is too short to say or nothing in it comes round again.
double cycleOf(const PoseRecord& record);
// The pose the record's movement will be in at `time`, at or after its
// newest pose: the pose it was in a whole number of cycles earlier. Without
// a cycle, its newest pose.
Pose cycleAt(const PoseRecord& record, double cycle, double time);

class Walker {
public:
    enum class State { Native, Pending, Owning };
    Tuning tuning;
    const AnchorBank* anchors = nullptr;  // each kind's clip, when there is one; outlives the walker

    void reset();
    // The pose the game shows while the body is its own; generation continues it.
    void observeNative(double now, const Pose& pose);
    // The pose the game's own animation is in underneath while the body is
    // generated: in the character's own frame, the capsule at the origin,
    // facing +Z. At a stand it is the idle the body will be handed back to.
    void observeRest(double now, const Pose& pose);
    void setInput(const Input& input) { input_ = input; }
    // Once per frame, after setInput.
    void update(double now);
    bool makeRequest(double now, Request* request);
    // `features` is the model's [80][330] output. May be called from another
    // thread as long as calls into this object are serialised.
    void deliver(const Request& request, const float* features, double now);
    void failed(const Request& request, double now);
    void release(const char* why);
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
        int frames = 0;        // frames taken from the last generation
        int constraints = 0;   // values the last request fixed
        int held = 0;          // whole poses of the kind's clip in the last request
        std::uint64_t holds = 0;  // times the body has been held to a clip
        std::uint64_t landings = 0;  // times it was handed back in the game's idle pose
        float landingIn = -1;     // seconds until it arrives there; below 0, not on its way
        std::uint64_t yields = 0;    // times it was handed to the game's own animation for the ground, in that animation's pose
        float yieldIn = -1;          // seconds until it arrives there; below 0, not on its way
        std::uint64_t spins = 0;  // walks begun with a turn on the spot
        bool spinning = false;
        Kind kind = Kind::Stand;  // the sentence the last request was made under
        float latency = 0;     // seconds from request to delivery, smoothed
        float lead = 0;        // seconds ahead the last request was made for
        float remaining = 0;   // seconds generated ahead
        float asked = 0;       // speed wanted, m/s
        float generated = 0;   // speed of the motion now playing, m/s
        float turnRate = 0;    // radians per second the facing is turning at
    };
    const Stats& stats() const { return stats_; }
    const char* lastRelease() const { return lastRelease_; }
    const char* waiting() const { return waiting_; }
    // Bumped whenever what is shown jumps; the caller blends over it.
    std::uint32_t spliceSerial() const { return splice_; }
    // The velocity the next generation would be asked for.
    Vec2 wantedVelocity() const;
    // The sentence the input asks for now.
    Kind wantedKind() const;

private:
    // The poses on the grid: frame i is at origin + i * kDt.
    struct Stream {
        std::deque<Frame> frames;
        long long first = 0;
        double origin = 0;
        bool empty() const { return frames.empty(); }
        long long last() const { return first + static_cast<long long>(frames.size()) - 1; }
        double timeOf(long long index) const { return origin + static_cast<double>(index) * kDt; }
        double end() const { return timeOf(last()); }
        long long indexAtOrAfter(double time) const;
        const Frame& at(long long index) const;
        Pose sample(double time) const;
    };
    struct Wanted {
        float speed = 0, speedRate = 0, angle = 0, angleRate = 0;
        void advance(Vec2 goal, const Tuning& tuning, float dt);
    };
    Vec2 inputVelocity() const;
    Vec2 aimedVelocity() const;
    Vec2 nativeVelocity() const;
    Vec2 velocityAfter(float seconds) const;
    bool nativeHistory(double from, Pose* history) const;
    void fill(double now, long long commit, double start, const Pose* history, bool first, Request* request);
    void beginAnchor(Kind kind, const Anchor& anchor, double start, const Pose& from);
    bool landable(double now) const;
    bool yieldable(double now) const;
    float spinTo(float from, float to) const;

    State state_ = State::Native;
    Input input_;
    Stream stream_;
    std::deque<std::pair<double, Pose>> native_;
    Wanted wanted_;
    Vec2 asked_;
    Kind askedKind_ = Kind::Stand;
    float askedFacing_ = 0, askedAim_ = 0, lastFacing_ = 0, turnRate_ = 0;
    double last_ = -1, requested_ = -1e9, stoodSince_ = -1, pendingSince_ = 0;
    std::uint64_t nextId_ = 1, pending_ = 0;
    Vec2 shift_;
    int stairs_ = 0;  // +1 going up stairs, -1 down
    bool spinning_ = false;  // turning on the spot before a walk
    float spinSign_ = 1;     // the way round it began
    std::uint64_t spins_ = 0;
    Kind anchorKind_ = Kind::Count;  // the kind the body was last held to
    double anchorFrom_ = 0;
    int anchorOffset_ = 0;           // the clip's frame at anchorFrom_
    // The game's pose underneath, and since when it has been keeping still.
    Pose rest_;
    Positions restJoints_{};
    double restAt_ = -1e9, restSince_ = 0;
    // When the body is to arrive in it, and the arrival the stream holds.
    double landAt_ = -1, landedAt_ = -1;
    // The game's poses underneath over the last seconds, for where its
    // animation will be; since when the body is to be given up to it; when
    // it is to arrive in it, and the arrival the stream holds.
    PoseRecord under_;
    double yieldSince_ = -1, yieldAt_ = -1, yieldedAt_ = -1;
    // The heading the last path ran at: at planFrom_, and after each of its frames.
    std::array<float, kGenerated + 1> planWay_{};
    double planFrom_ = -1e9;
    std::uint32_t splice_ = 0;
    Stats stats_;
    const char* lastRelease_ = "";
    const char* waiting_ = "";
};

}  // namespace iw
