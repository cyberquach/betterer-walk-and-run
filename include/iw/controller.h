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
#pragma once
#include <deque>

#include "iw/ardy.h"
#include "iw/moves.h"
#include "iw/prompts.h"

namespace iw {

struct Tuning {
    float forwardSpeed = 1.3f;   // metres per second asked for
    float backSpeed = 0.9f;
    float strafeSpeed = 1.0f;
    // How the wanted velocity follows the input: the speed eases up and down,
    // the direction turns, each on its own spring.
    float accelHalflife = 0.14f, decelHalflife = 0.4f;
    float turnHalflife = 0.2f;
    float runAt = 2.2f;          // metres per second from which the run sentences are used
    float keepAhead = 1.1f;      // seconds of generated motion kept ahead before generating again
    float standSeconds = 4.0f;   // hand back to the game after standing this long; 0 never
    float maxLead = 0.8f;        // longest model delay planned for, seconds
    // How strongly the sentence and the constraints pull (classifier-free guidance).
    float textGuidance = 3.5f, pathGuidance = 1.5f;
    float poseGuidance = 2.5f;   // the constraints' pull through a recorded move or into a reach
    int waypointFrames = 10;     // frames between the points of the path
    int keyframeFrames = 4;      // frames between whole poses of a recorded move
    bool facePath = true;        // the path also says which way to face
};

struct Input {
    Vec2 move;         // x to the character's right, z forward, each -1..1
    float facing = 0;  // model heading the character should face
    bool active = false;
    bool always = false;  // generated standing too: taken over without input, never handed back for standing
    bool crouched = false;  // sneaking: the sneak sentences are used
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
    bool first = false, reach = false, rise = false, move = false;
    std::vector<Pose> lead;  // on a first request, the history itself
};

class Walker {
public:
    enum class State { Native, Pending, Owning };
    Tuning tuning;

    void reset();
    // The pose the game shows while the body is its own; generation continues it.
    void observeNative(double now, const Pose& pose);
    void setInput(const Input& input) { input_ = input; }
    // Once per frame, after setInput.
    void update(double now);
    bool makeRequest(double now, Request* request);
    // `features` is the model's [80][330] output. May be called from another
    // thread as long as calls into this object are serialised.
    void deliver(const Request& request, const float* features, double now);
    void failed(const Request& request, double now);
    void release(const char* why);
    // Reaching for something: while set, the body is generated into `target`
    // (a whole pose, standing where the body stands) and held there.
    // Cleared, it is generated back up into `standing` and walks on from that.
    void reach(const Pose& target, const Pose& standing);
    void endReach() { reaching_ = false; }
    bool reaching() const { return reaching_ || reachStage_ != 0; }
    // 0 standing, 1 arrived: how far into the reach the body is shown.
    float reachWeight(double now) const;
    // True once the pose asked for has been arrived at.
    bool reached(double now) const { return reachStage_ == 1 && now >= reachArrive_; }
    // A recorded move, begun where the capsule stands and the character
    // faces at `start`. The record itself is put in the stream at once, so
    // the body follows the move from its first frame; then the model
    // generates through it, constrained to the record's path and to whole
    // poses of it, under the sentence for `kind`, and what it generates
    // replaces the record as it arrives. Only while owning.
    void play(const Move& move, Kind kind, double start, Vec2 capsule, float facing);
    void endMove() { moving_ = false; }
    bool moving() const { return moving_; }
    // Every frame of a move, where the capsule really is and faces: the
    // other mod moves it, not always as it did when the move was recorded.
    // The stream is carried along by the difference.
    void followMove(double now, Vec2 capsule, float facing);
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
    Vec2 velocityAfter(float seconds) const;
    bool nativeHistory(double from, Pose* history) const;
    void fill(double now, long long commit, double start, const Pose* history, bool first, Request* request);
    Pose movePose(double time) const;

    State state_ = State::Native;
    Input input_;
    Stream stream_;
    std::deque<std::pair<double, Pose>> native_;
    Wanted wanted_;
    Vec2 asked_;
    Kind askedKind_ = Kind::Stand;
    float askedFacing_ = 0, lastFacing_ = 0, turnRate_ = 0;
    double last_ = -1, requested_ = -1e9, stoodSince_ = -1, pendingSince_ = 0;
    std::uint64_t nextId_ = 1, pending_ = 0;
    Vec2 shift_, reachShift_;
    Pose reach_, rise_;
    bool reaching_ = false;
    int reachStage_ = 0;  // 0 none, 1 going down or held, 2 coming back up
    double reachBegin_ = 0, reachArrive_ = 0, riseBegin_ = 0, riseEnd_ = 0;
    Move move_;
    Kind moveKind_ = Kind::ParkourOther;
    bool moving_ = false, moveFresh_ = false;
    double moveStart_ = 0, moveSeen_ = 0;
    Vec2 moveAt_;
    float moveFacing_ = 0;
    std::uint32_t splice_ = 0;
    Stats stats_;
    const char* lastRelease_ = "";
    const char* waiting_ = "";
};

}  // namespace iw
