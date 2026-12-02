// What NVIDIA's ARDY model (ARDY-Core-RP-20FPS-Horizon40) reads and writes.
//
// One generation continues forty frames of history, two seconds at 20 Hz, with
// forty more. It is steered by a sentence, given as a 4096-value embedding,
// and by constraints: values of the frames to come that are fixed beforehand.
// A frame is 330 features:
//   0-2     hips, relative to the origin (the ground under the last history hips)
//   3-4     cos and sin of the heading
//   5-82    the other 26 joints, relative to the ground point under the hips
//   83-244  global joint rotations, six values each
//   245-325 joint velocities
//   326-329 foot contacts: left heel, left toe, right heel, right toe
#pragma once
#include <vector>

#include "iw/skeleton.h"

namespace iw {

inline constexpr int kFeatures = 330;
inline constexpr int kHistory = 40, kGenerated = 40, kWindow = kHistory + kGenerated;
inline constexpr int kTextWidth = 4096;
inline constexpr int kNoiseValues = 10 * 148;

struct Frame {
    Pose pose;
    Contacts contacts{};
};

// Forty history poses -> normalised [40][330]. `origin` is the ground point
// under the last pose's hips. `firstHeading` is the heading input of the model.
void encodeHistory(const Pose* history, Vec3 origin, float* out, float* firstHeading);
bool decodeFrame(const float* normalized, Vec3 origin, Frame* frame);

// Constraints on the forty frames to come, as the model's mask and values
// over the whole window of eighty.
struct Constraints {
    std::vector<float> mask, observed;
    Vec3 origin;
    void clear(Vec3 origin);
    // `frame` counts the generated frames, 0 to 39.
    // Where the hips are over the ground and which way they face.
    void path(int frame, Vec2 at, float heading);
    // Only where they are.
    void place(int frame, Vec2 at);
    // How high the hips are over the ground.
    void height(int frame, float hips);
    // The whole body: hips, heading and every joint's position.
    void body(int frame, const Pose& pose);
    int count() const;

private:
    void set(int frame, int feature, float value);
};

}  // namespace iw
