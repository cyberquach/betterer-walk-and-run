// The tensors of the MotionBricks SOMA model (MotionBricks-SOMA-RP-v1) and
// the rules for filling and reading them, after NVIDIA's reference
// (motionbricks/model/soma/kernels.py, Apache-2.0).
//
// One generation continues four context poses toward up to four target poses
// and returns 24 to 64 frames at 30 Hz, of which three at each end are
// boundary frames.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "iw/soma.h"

namespace iw {

inline constexpr int kSlots = 8, kContext = 4, kTargets = 4;
inline constexpr int kPoseValues = 267;                  // 29 positions, then 30 rotations as 6 values
inline constexpr int kMotionFrames = 64, kMotionValues = 366;
inline constexpr int kBoundary = 3;
inline constexpr int kMinTokens = 6, kMaxTokens = 16;    // four frames per token

struct Tensors {
    std::array<float, kSlots * 5> globalRoot{};          // x, y, z, cos heading, sin heading
    std::array<float, kSlots * 4> localRoot{};           // heading rate, velocity x, velocity z, height
    std::array<float, kSlots * kPoseValues> poses{};
    std::array<std::int32_t, kSlots> hasGlobalRoot{}, hasLocalRoot{}, hasPoses{};
    std::array<std::int32_t, kMaxTokens - kMinTokens + 1> allowedTokens{};
};

// The frame the model works in: the last context pose's ground point at the
// origin, facing +X.
struct Alignment {
    Vec3 origin;
    Quat turn;
};

using Contacts = std::array<float, 4>;  // left heel, left toe, right heel, right toe

// `targets` holds `targetCount` poses (1..4). With `fullPose` off only their
// hip position, heading and velocity guide the model, and it is free to
// choose the body pose it arrives in.
void encode(const Pose* context, const Pose* targets, int targetCount, bool fullPose, int minTokens, int maxTokens,
            Tensors* tensors, Alignment* alignment);

// Reads the valid frames (boundary frames dropped) of one generation.
// `motions` is [64][366]. Returns false on anything that is not a pose.
bool decode(const float* motions, int tokens, const Alignment& alignment, std::vector<Pose>* poses,
            std::vector<Contacts>* contacts);

// Spreads the small difference between the first generated frame and `start`
// over the clip so it begins exactly there; with `end`, likewise ends on it.
void correctEndpoints(std::vector<Pose>* poses, const Pose& start, const Pose* end);

}  // namespace iw
