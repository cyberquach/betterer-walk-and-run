// Moves another mod animates: a climb, a vault, a step up. The model is led
// through one by constraints: the path the hips took and, every few frames,
// the whole pose, with a sentence saying what the move is. What lies between
// it generates, from whatever the body was doing.
//
// The poses come from the game. The first time a move plays it is left to
// the game and recorded; from then on it is generated through that record.
#pragma once
#include <filesystem>
#include <string>
#include <vector>

#include "iw/skeleton.h"

namespace iw {

// One move as the game showed it, twenty poses a second, seen from where
// the capsule stood when it began, facing the way the character faced (+Z).
struct Move {
    std::vector<Pose> poses;
    std::vector<Vec2> capsule;  // where the capsule had got to on each frame
    std::vector<float> yaw;     // and how far the character had turned

    bool usable() const { return poses.size() >= 14 && poses.size() == capsule.size() && poses.size() == yaw.size(); }
    double seconds() const { return poses.empty() ? 0 : (static_cast<double>(poses.size()) - 1) * kDt; }
    Pose pose(double time) const;
    Vec2 capsuleAt(double time) const;
    float yawAt(double time) const;
    bool save(const std::filesystem::path& path) const;
    bool load(const std::filesystem::path& path, std::string* error = nullptr);
};

class MoveRecorder {
public:
    bool recording() const { return on_; }
    void begin(double now, Vec2 capsule, float yaw);
    // The pose the game shows, in the world, and where the capsule is and faces.
    void add(double now, const Pose& pose, Vec2 capsule, float yaw);
    // Ends the recording. False when too little was seen, or with gaps.
    bool finish(Move* move);
    void cancel() { on_ = false; }

private:
    struct Sample {
        double time;
        Pose pose;
        Vec2 capsule;
        float yaw;
    };
    std::vector<Sample> samples_;
    Vec2 origin_;
    float yaw_ = 0;
    double start_ = 0;
    bool on_ = false, gap_ = false;
};

}  // namespace iw
