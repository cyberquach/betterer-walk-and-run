// What each kind of movement looks like when the model generates it from a
// clean start: a few seconds of its walk, its run, its stand.
//
// The model continues whatever the last two seconds were, and a sentence
// does not undo them: arms left bent by a landing or a run stay bent through
// the walk that follows, and each change of movement leaves a little more
// behind. So after every change, and every so often within one, the body is
// held for a moment to whole poses of the clip kept here, as it was held to
// the poses of recorded gaits before. From there the model carries on by
// itself, clean.
//
// A clip is generated once per sentence, by the model itself, and kept on disk.
#pragma once
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "iw/prompts.h"
#include "iw/skeleton.h"

namespace iw {

struct Tuning;
struct Request;

struct Anchor {
    // Twenty a second, the hips over the origin, the character facing +Z.
    // A stand is a single pose.
    std::vector<Pose> poses;
    float speed = 0;  // metres per second it was generated at
    bool save(const std::filesystem::path& path) const;
    bool load(const std::filesystem::path& path);
};

class AnchorBank {
public:
    std::shared_ptr<const Anchor> get(Kind kind) const;
    void set(Kind kind, Anchor anchor);
    void drop(Kind kind);
    int count() const;

private:
    mutable std::mutex mutex_;
    std::array<std::shared_ptr<const Anchor>, kKinds> anchors_;
};

// Whether the kind has a clip at all: the gaits and the stands do, a turn on
// the spot and another mod's moves do not.
bool anchored(Kind kind);
// The settings of a run: the plugin's and the simulator's.
Tuning runTuning(const Tuning& walking, float runSpeed);
// The settings of a sneak in walk mode: the walk's, at the sneak's speed.
Tuning sneakTuning(const Tuning& walking, float sneakSpeed);
// The speeds the game's gaits are walked at.
struct Gaits {
    const Tuning* walking = nullptr;
    float runSpeed = 3.0f;   // forward, metres per second
    float sneakSpeed = 1.3f;     // sneaking in walk mode, forward
    float sneakRunSpeed = 2.6f;  // sneaking in run mode, forward
};
// The settings the kind is generated under, and the speed that comes to.
Tuning anchorTuning(Kind kind, const Gaits& gaits);
float anchorSpeed(Kind kind, const Gaits& gaits);

// The name of the file a kind's clip is kept in: another sentence, another clip.
std::string anchorFile(Kind kind, const std::string& sentence);

// Generates the clip: a walker of its own is started from a stand and asked
// for the kind of movement for some seconds, and what it settles into is kept.
// `generate` answers each of its requests ([80][330]); false gives up.
using Generate = std::function<bool(const Request&, std::vector<float>*)>;
// `progress` is told how far through the clip the generating is, 0..1.
bool bakeAnchor(Kind kind, const Gaits& gaits, const Generate& generate, Anchor* out, const std::function<void(float)>& progress = {});

}  // namespace iw
