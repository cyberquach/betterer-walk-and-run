// SKSE layer of Immersive Walk: while walk mode is on for the player in third
// person, the body is posed by the walk controller (include/iw/controller.h)
// instead of the game's animation graph, and the character controller is
// moved along the generated walk.
//
// Every hook is a vtable patch through CommonLibSSE-NG; nothing here depends
// on a runtime-specific code address.
#include <SKSE/SKSE.h>
#include <windows.h>
#include <dxgi.h>
#include <xmmintrin.h>

#include <atomic>
#include <filesystem>
#include <mutex>

#include "iw/controller.h"
#include "iw/ground.h"
#include "iw/posture.h"
#include "iw/retarget.h"
#include "iw/style.h"
#include "iw/worker.h"

using namespace std::literals;

namespace iw {
namespace {

// ---------------------------------------------------------------- settings
enum Trigger : int { kWalkToggle = 0, kHotkey = 1, kAlways = 2 };

struct Settings {
    bool enabled = true;
    int trigger = kAlways;
    std::uint32_t hotkey = 0x43;  // DIK_F9
    bool driveCapsule = true;
    bool keepNativeHead = true;
    bool footRays = true;
    bool sneak = true;           // also generated while sneaking
    bool pickUp = true;          // reach down for things picked up
    bool sprint = true;          // also generated while sprinting
    bool air = true;             // stays generated through jumps and falls
    bool gameSpeed = true;       // moves as fast as the game does, rather than at the speeds below
    // Which of the game's animations give the pose clips arrive in.
    bool guideIdle = true, guideWalk = true, guideRun = true, guideSprint = true, guideSneak = true, guideAir = false;
    float topSpeed = 4.5f;       // the fastest the model is asked to run, as in NVIDIA's demo
    float runRate = 1.0f, sprintRate = 1.0f;  // clips shown this much quicker at most
    float keepSpeed = 1.0f;      // share of the game's speed above the model's that the character still moves at (feet slide)
    float airGame = 1.0f;        // share of the game's own animation shown in the air
    float armsGame = 0.0f, backGame = 0.0f;  // share of the game's animation on the arms and the back
    float straighten = 0.3f;     // share of the back's arch taken out
    float armsDown = 0.0f;       // share of the way the upper arms are brought down
    float runSpeed = 3.7f;       // metres per second when the game is in run mode
    float sneakPace = 0.6f;      // sneaking speed as a share of walking speed
    float blendSeconds = 0.3f;
    float ground = 1.0f;  // how much of the measured ground the feet and hips follow
    bool useDirectML = true;
    bool allowCpu = true;
    int adapter = 0;
    int cpuThreads = 4;
    Tuning tuning;
    StyleTuning style;
    PostureTuning posture;
} g_settings;
std::atomic<bool> g_hotkeyOn{false};
std::filesystem::path g_directory, g_ini;

float ReadFloat(const wchar_t* key, float fallback, float low, float high) {
    wchar_t text[64];
    GetPrivateProfileStringW(L"General", key, L"", text, 64, g_ini.c_str());
    wchar_t* end = nullptr;
    const float value = std::wcstof(text, &end);
    return std::clamp(end != text && std::isfinite(value) ? value : fallback, low, high);
}
int ReadInt(const wchar_t* key, int fallback) {
    return static_cast<int>(GetPrivateProfileIntW(L"General", key, fallback, g_ini.c_str()));
}
void LoadSettings() {
    auto& s = g_settings;
    s.enabled = ReadInt(L"Enabled", 1) != 0;
    s.trigger = std::clamp(ReadInt(L"Trigger", s.trigger), 0, 2);
    s.hotkey = static_cast<std::uint32_t>(ReadInt(L"Hotkey", static_cast<int>(s.hotkey)));
    s.driveCapsule = ReadInt(L"DriveCapsule", 1) != 0;
    s.keepNativeHead = ReadInt(L"KeepNativeHead", 1) != 0;
    s.footRays = ReadInt(L"FootRaycasts", 1) != 0;
    s.sneak = ReadInt(L"Sneaking", 1) != 0;
    s.pickUp = ReadInt(L"PickUpReach", 1) != 0;
    s.sprint = ReadInt(L"Sprinting", 1) != 0;
    s.air = ReadInt(L"InTheAir", 1) != 0;
    s.gameSpeed = ReadInt(L"GameSpeed", 1) != 0;
    s.tuning.guided = ReadInt(L"PoseFromGame", 1) != 0;
    s.tuning.keyPose = ReadInt(L"KeyPose", 1) != 0;
    s.guideIdle = ReadInt(L"PoseFromGameIdle", 1) != 0;
    s.guideWalk = ReadInt(L"PoseFromGameWalk", 1) != 0;
    s.guideRun = ReadInt(L"PoseFromGameRun", 1) != 0;
    s.guideSprint = ReadInt(L"PoseFromGameSprint", 1) != 0;
    s.guideSneak = ReadInt(L"PoseFromGameSneak", 1) != 0;
    s.guideAir = ReadInt(L"PoseFromGameAir", 0) != 0;
    s.topSpeed = ReadFloat(L"TopSpeed", s.topSpeed, 2.5f, 5.5f);
    s.runRate = ReadFloat(L"RunPlayback", s.runRate, 1.0f, 1.6f);
    s.sprintRate = ReadFloat(L"SprintPlayback", s.sprintRate, 1.0f, 2.0f);
    s.keepSpeed = ReadFloat(L"KeepGameSpeed", s.keepSpeed, 0.0f, 1.0f);
    s.airGame = ReadFloat(L"AirGameAnimation", s.airGame, 0.0f, 1.0f);
    s.armsGame = ReadFloat(L"ArmsGameAnimation", s.armsGame, 0.0f, 1.0f);
    s.backGame = ReadFloat(L"BackGameAnimation", s.backGame, 0.0f, 1.0f);
    s.straighten = ReadFloat(L"BackStraighten", s.straighten, 0.0f, 1.0f);
    s.armsDown = ReadFloat(L"ArmsDown", s.armsDown, 0.0f, 1.0f);
    s.tuning.accelHalflife = ReadFloat(L"SpeedUpHalflife", s.tuning.accelHalflife, 0.05f, 1.5f);
    s.tuning.decelHalflife = ReadFloat(L"SlowDownHalflife", s.tuning.decelHalflife, 0.05f, 1.5f);
    s.tuning.velocityHalflife = ReadFloat(L"TurnHalflife", s.tuning.velocityHalflife, 0.05f, 1.0f);
    s.tuning.horizon = ReadFloat(L"TargetSeconds", s.tuning.horizon, 0.6f, 1.6f);
    s.tuning.pace = ReadFloat(L"TargetPace", s.tuning.pace, 0.7f, 1.3f);
    s.tuning.earlyFrames = std::clamp(ReadInt(L"EarlyFrames", s.tuning.earlyFrames), 0, 20);
    s.tuning.minTokens = std::clamp(ReadInt(L"MinTokens", s.tuning.minTokens), 6, 16);
    s.tuning.maxTokens = std::clamp(ReadInt(L"MaxTokens", s.tuning.maxTokens), s.tuning.minTokens, 16);
    s.runSpeed = ReadFloat(L"RunSpeed", s.runSpeed, 2.2f, 4.2f);
    s.sneakPace = ReadFloat(L"SneakPace", s.sneakPace, 0.3f, 1.0f);
    s.posture.lean = ReadFloat(L"BackLean", s.posture.lean, 0.0f, 10.0f);
    s.posture.shoulderTurn = ReadFloat(L"ShoulderTurn", s.posture.shoulderTurn, 0.0f, 10.0f);
    s.posture.shoulderTilt = ReadFloat(L"ShoulderTilt", s.posture.shoulderTilt, 0.0f, 5.0f);
    s.posture.slope = ReadFloat(L"SlopeEffort", s.posture.slope, 0.0f, 2.0f);
    s.posture.crouchDepth = ReadFloat(L"SneakDepth", s.posture.crouchDepth, 0.05f, 0.35f);
    s.posture.crouchLean = ReadFloat(L"SneakLean", s.posture.crouchLean, 0.0f, 45.0f);
    s.blendSeconds = ReadFloat(L"BlendSeconds", s.blendSeconds, 0.05f, 1.0f);
    s.ground = ReadFloat(L"GroundAdapt", s.ground, 0.0f, 1.5f);
    s.useDirectML = ReadInt(L"UseDirectML", 1) != 0;
    s.allowCpu = ReadInt(L"AllowCpuFallback", 1) != 0;
    s.adapter = ReadInt(L"Adapter", 0);
    s.cpuThreads = std::clamp(ReadInt(L"CpuThreads", s.cpuThreads), 1, 16);
    s.tuning.forwardSpeed = ReadFloat(L"ForwardSpeed", s.tuning.forwardSpeed, 0.5f, 2.2f);
    s.tuning.backSpeed = ReadFloat(L"BackSpeed", s.tuning.backSpeed, 0.3f, 1.6f);
    s.tuning.strafeSpeed = ReadFloat(L"StrafeSpeed", s.tuning.strafeSpeed, 0.3f, 1.6f);
    s.tuning.standSeconds = ReadFloat(L"StandSeconds", s.tuning.standSeconds, 0.0f, 30.0f);
    s.style.amount = ReadFloat(L"Style", s.style.amount, 0.0f, 1.5f);
    s.style.trackWalk = ReadFloat(L"StyleNarrowWalk", s.style.trackWalk, 0.0f, 0.1f);
    s.style.trackStand = ReadFloat(L"StyleNarrowStand", s.style.trackStand, 0.0f, 0.12f);
    s.style.hipDrop = ReadFloat(L"StyleHipDrop", s.style.hipDrop, 0.0f, 6.0f);
    s.style.hipTurn = ReadFloat(L"StyleHipTurn", s.style.hipTurn, 0.0f, 10.0f);
    s.style.hipShift = ReadFloat(L"StyleHipShift", s.style.hipShift, 0.0f, 0.04f);
    s.style.hipLower = ReadFloat(L"StyleHipLower", s.style.hipLower, 0.0f, 0.04f);
    s.style.chestCounter = ReadFloat(L"StyleChestCounter", s.style.chestCounter, 0.0f, 1.0f);
    s.style.armsIn = ReadFloat(L"StyleArmsIn", s.style.armsIn, 0.0f, 10.0f);
    g_hotkeyOn = ReadInt(L"HotkeyStartsOn", 0) != 0;
}

// ------------------------------------------------------------------- state
constexpr int kTracked = kJoints + 1;  // rotations + one translation

// The difference between what was on screen and a new source, decaying as a
// critically damped spring so position and velocity stay continuous.
struct Inertia {
    std::array<Vec3, kTracked> offset{}, velocity{};
    double start = -1e9;
    bool active = false;

    // Offset left at `now`; switches itself off when it has run out.
    bool running(double now, bool continuous) {
        if (!active) return false;
        if (now - start > 2.0 * g_settings.blendSeconds || !continuous) active = false;
        return active;
    }
    Vec3 at(int i, double now) const {
        const float t = static_cast<float>(now - start);
        const float rate = 4.74f / g_settings.blendSeconds;  // 5% left after BlendSeconds
        return (offset[i] + (velocity[i] + offset[i] * rate) * t) * std::exp(-rate * t);
    }
    void set(int i, Vec3 x0, Vec3 x1, float span, float limit) {
        Vec3 v = (x0 - x1) * (1.0f / span);
        if (v.length() > limit) v = v * (limit / v.length());
        offset[i] = x0;
        velocity[i] = v;
    }
};

struct Channels {
    std::array<Quat, kJoints> rotation{};
    Vec3 root;
};

// The player. Hooks run on several threads; everything here is under `mutex`.
struct State {
    std::mutex mutex;
    const RE::hkbCharacter* character = nullptr;
    const RE::hkaSkeleton* skeleton = nullptr;
    RE::bhkCharacterController* controller = nullptr;
    Rig rig;
    bool rigFailed = false;
    Walker walker;
    Stylist stylist;
    FootGround feet;
    Posture posture;
    GroundSlope slope;
    double clock = 0;
    std::uint64_t lastTick = 0;

    // Actor frame, refreshed on every graph update.
    RE::NiPoint3 anchor;     // world origin of the metric space the walk happens in
    Vec2 capsule;            // metres, model axes
    float height = 0;        // the capsule's height in that space
    float yaw = 0;           // model heading of the actor reference
    float unitsToModel = 0;  // game units -> metres at this actor's scale
    float modelPerHavok = 0;
    bool haveFrame = false;

    // From the player's update on the main thread.
    Vec2 move;
    bool modeOn = false;
    const char* modeWhy = "not checked yet";
    std::uint64_t modeTick = 0;
    bool running = false, sneaking = false, sprinting = false, midair = false;
    double airSince = -1;      // on the clock, since the feet left the ground
    float airWeight = 0;       // 0 on the ground, 1 well into a fall
    float gameSpeed = 0;       // metres per second the game asks the capsule to move at
    Vec2 boost;                // velocity added to the generated motion to keep the game's speed
    std::uint64_t speedTick = 0;

    // Something being picked up: the game's own pick-up waits until the hand is there.
    RE::ObjectRefHandle pickUp;
    std::int32_t pickUpCount = 0;
    bool pickUpArg = false, pickUpSound = true;
    enum class Reach { None, Asked, Down, Take } reach = Reach::None;
    RE::NiPoint3 reachAt;      // the thing, world
    Vec3 reachObject;          // the thing, metric space, height above the floor
    int reachHand = 1;
    double reachSince = 0;
    std::uint64_t reaches = 0;
    FootPoints footPoints;        // where the feet were last shown, metric space
    bool haveFootPoints = false;
    FootHeights rayHeights;       // ground under them, metres above the capsule plane
    bool rayHit[4] = {false, false, false, false};  // left ankle, left toe, right ankle, right toe
    std::uint64_t rayTick = 0;

    // Blend bookkeeping.
    Pose lastRaw, prevRaw;  // model space, before styling
    Inertia modelInertia;   // one generated clip to the next
    std::array<Quat, kJoints> lastOut{}, prevOut{}, lastNative{}, prevNative{};
    Vec3 lastOutRoot, prevOutRoot, lastNativeRoot, prevNativeRoot;
    double lastOutTime = -1e9, prevOutTime = -1e9;
    Inertia inertia;        // game animation to generated and back, bone-local
    std::uint32_t seenSplice = 0;
    bool wasOwning = false, lastWrote = false;
    const char* poseSkip = "";

    // For the status page.
    float bodyOff = 0;            // generated hips from the capsule, metres
    std::uint64_t leashed = 0, written = 0, releases = 0;
    float kneeLow = 180, kneeHigh = 0;
    double ownedSince = -1;
    float walked = 0;
    Vec2 lastCapsule;
} g_state;

std::atomic<Worker*> g_worker{nullptr};
std::atomic<std::uint64_t> g_nextReport{0};
std::string g_device = "not started";

// ------------------------------------------------------------ engine access
using Generate = void (*)(RE::hkbGenerator*, const RE::hkbContext*, const void*, RE::hkbGeneratorOutput*, float);
using Update = void (*)(RE::hkbBehaviorGraph*, const RE::hkbContext*, float);
using SetVelocity = void (*)(RE::bhkCharacterController*, const RE::hkVector4&);
using PlayerUpdate = void (*)(RE::PlayerCharacter*, float);
using PickUp = void (*)(RE::PlayerCharacter*, RE::TESObjectREFR*, std::int32_t, bool, bool);

constexpr std::array g_rootVtables = {
    RE::VTABLE_hkbBehaviorGraph[0],
    RE::VTABLE_hkbModifierGenerator[0],
    RE::VTABLE_hkbStateMachine[0],
    RE::VTABLE_hkbBlenderGenerator[0],
    RE::VTABLE_hkbManualSelectorGenerator[0],
    RE::VTABLE_hkbBehaviorReferenceGenerator[0],
    RE::VTABLE_hkbReferencePoseGenerator[0],
    RE::VTABLE_hkbPoseMatchingGenerator[0],
    RE::VTABLE_BSBoneSwitchGenerator[0],
    RE::VTABLE_BSCyclicBlendTransitionGenerator[0],
    RE::VTABLE_BSOffsetAnimationGenerator[0],
    RE::VTABLE_BSiStateTaggingGenerator[0]};
std::array<Generate, g_rootVtables.size()> g_originalGenerate{};
Update g_originalUpdate = nullptr;
SetVelocity g_originalProxy = nullptr, g_originalRigid = nullptr;
PlayerUpdate g_originalPlayerUpdate = nullptr;
PickUp g_originalPickUp = nullptr;

Xform ReadTransform(const RE::hkQsTransform& t) {
    alignas(16) float p[4], r[4], s[4];
    _mm_store_ps(p, t.translation.quad);
    _mm_store_ps(r, t.rotation.vec.quad);
    _mm_store_ps(s, t.scale.quad);
    return {{p[0], p[1], p[2]}, {r[3], r[0], r[1], r[2]}, {s[0], s[1], s[2]}};
}

RE::BShkbAnimationGraph* GraphOf(const RE::hkbContext* context) {
    if (!context || !context->character) return nullptr;
    return SKSE::stl::adjust_pointer<RE::BShkbAnimationGraph>(
        context->character, -static_cast<std::ptrdiff_t>(offsetof(RE::BShkbAnimationGraph, characterInstance)));
}

bool MakeRig(const RE::hkaSkeleton* skeleton, Rig* rig) {
    if (!skeleton || !skeleton->bones.data() || !skeleton->parentIndices.data() || !skeleton->referencePose.data())
        return false;
    const int count = skeleton->bones.size();
    if (count < 20 || count > kMaxBones || skeleton->parentIndices.size() != count ||
        skeleton->referencePose.size() != count)
        return false;
    std::array<std::string_view, kMaxBones> names;
    std::array<int, kMaxBones> parents;
    std::array<Xform, kMaxBones> rest;
    for (int i = 0; i < count; ++i) {
        const char* name = skeleton->bones[i].name.c_str();
        if (!name) return false;
        names[i] = name;
        parents[i] = skeleton->parentIndices[i];
        rest[i] = ReadTransform(skeleton->referencePose[i]);
    }
    return configureRig(names.data(), parents.data(), rest.data(), count, rig);
}

// The finished pose of this evaluation: bone-local hkQsTransforms.
RE::hkQsTransform* PoseTrack(RE::hkbGeneratorOutput* output, int* count) {
    if (!output || !output->tracks) return nullptr;
    auto* tracks = output->tracks;
    const auto& master = tracks->masterHeader;
    using Header = RE::hkbGeneratorOutput::TrackHeader;
    const int headerBytes = static_cast<int>(sizeof(master)) + master.numTracks * static_cast<int>(sizeof(Header));
    if (master.numTracks < 3 || master.numTracks > 25 || master.numBytes < headerBytes) return nullptr;
    const auto* headers = reinterpret_cast<const Header*>(reinterpret_cast<const std::byte*>(tracks) + sizeof(master));
    const auto& t = headers[static_cast<int>(RE::hkbGeneratorOutput::StandardTracks::kPose)];
    if (static_cast<int>(t.flags) != 0 || t.type != RE::hkbGeneratorOutput::TrackType::kQsTransform ||
        t.onFraction != 1.0f || t.numData <= 0 || t.capacity < t.numData ||
        t.elementSizeBytes != sizeof(RE::hkQsTransform) || t.dataOffset < headerBytes ||
        static_cast<std::int64_t>(t.dataOffset) + t.numData * static_cast<std::int64_t>(sizeof(RE::hkQsTransform)) >
            master.numBytes)
        return nullptr;
    *count = t.numData;
    return reinterpret_cast<RE::hkQsTransform*>(reinterpret_cast<std::byte*>(tracks) + t.dataOffset);
}

// The node whose Generate produces the final pose of the top-level graph.
const RE::hkbNode* ActiveRoot(const RE::hkbBehaviorGraph& graph) {
    const auto* root = graph.rootGenerator.get();
    const auto* nodes = graph.activeNodes;
    if (!root || !nodes || !nodes->data() || nodes->size() <= 0 || nodes->size() > 4096) return nullptr;
    for (int i = nodes->size() - 1; i >= 0; --i) {
        const auto& node = (*nodes)[i];
        if (node.behavior == &graph && (node.nodeTemplate == root || node.nodeClone == root))
            return node.nodeClone ? node.nodeClone : node.nodeTemplate;
    }
    return nullptr;
}

// Why the body belongs to the game right now, or null when it is free:
// anything but plain upright standing and walking stays the game's.
const char* BodyBusy(RE::Actor* actor) {
    auto* state = actor->AsActorState();
    if (actor->IsDead()) return "dead";
    if (actor->IsInKillMove()) return "in a kill move";
    if (actor->IsOnMount()) return "mounted";
    if (actor->IsInRagdollState() || state->GetKnockState() != RE::KNOCK_STATE_ENUM::kNormal) return "knocked down";
    if (state->GetSitSleepState() != RE::SIT_SLEEP_STATE::kNormal || actor->GetOccupiedFurniture()) return "sitting or using furniture";
    if (state->IsSwimming()) return "swimming";
    if (state->IsSneaking() && !g_settings.sneak) return "sneaking (off in the settings)";
    if (state->IsSprinting() && !g_settings.sprint) return "sprinting (off in the settings)";
    if (state->IsWeaponDrawn()) return "weapon or spell drawn";
    if (actor->IsInCombat()) return "in combat";
    if (actor->IsStaggering()) return "staggering";
    return nullptr;
}

void EnsureWorker();

void LogRelease(State& s) {
    ++s.releases;
    if (s.ownedSince < 0) {
        SKSE::log::info("handed back to the game: {}", s.walker.lastRelease());
        return;
    }
    const auto& w = s.walker.stats();
    SKSE::log::info("handed back to the game: {} after {:.1f} s and {:.1f} m; knees {:.0f}..{:.0f} degrees; {} generations "
                    "so far, {} unusable, {} late; model delay {:.0f} ms; body pulled back to the capsule {} times",
                    s.walker.lastRelease(), s.clock - s.ownedSince, s.walked, s.kneeLow, s.kneeHigh, w.generations,
                    w.rejected, w.late, w.latency * 1000, s.leashed);
    s.ownedSince = -1;
}

// ------------------------------------------------------- player, main thread
// Reads the movement keys, decides whether walk mode applies, and measures
// the ground under the feet. Runs where the game's own code casts rays.
bool CastDown(RE::bhkWorld* world, RE::Actor* actor, RE::NiPoint3 at, float up, float down, float* height) {
    const float scale = RE::bhkWorld::GetWorldScale();
    RE::bhkPickData pick;
    pick.rayInput.from.quad = _mm_setr_ps(at.x * scale, at.y * scale, (at.z + up) * scale, 0);
    pick.rayInput.to.quad = _mm_setr_ps(at.x * scale, at.y * scale, (at.z - down) * scale, 0);
    // What the character controller collides with, in the actor's own
    // collision group so it never hits itself.
    RE::CFilter filter;
    filter.filter = 0;
    actor->GetCollisionFilterInfo(filter);
    filter.filter = (filter.filter & 0xFFFF0000u) | static_cast<std::uint32_t>(RE::COL_LAYER::kCharController);
    pick.rayInput.filterInfo = filter;
    if (!world->PickObject(pick) || !pick.rayOutput.HasHit()) return false;
    const float fraction = pick.rayOutput.hitFraction;
    if (!(fraction >= 0.0f && fraction < 1.0f)) return false;
    *height = up - (up + down) * fraction;  // above `at`, game units
    return true;
}

void OnPlayerUpdate(RE::PlayerCharacter* player, float delta) {
    g_originalPlayerUpdate(player, delta);
    if (!player) return;
    Vec2 move;
    const char* why = nullptr;
    auto* worker = g_worker.load();
    auto* controls = RE::PlayerControls::GetSingleton();
    auto* camera = RE::PlayerCamera::GetSingleton();
    auto* map = RE::ControlMap::GetSingleton();
    if (!g_settings.enabled) why = "the mod is switched off";
    else if (!worker) why = "the model has not been started";
    else if (worker->failed()) why = "the model failed to load";
    else if (!worker->ready()) why = "the model is still loading";
    else if (!controls || !camera) why = "the game is not ready";
    else if (camera->IsInFirstPerson()) why = "first person";
    else if (map && !map->IsMovementControlsEnabled()) why = "movement controls are disabled";
    else if (const char* busy = BodyBusy(player)) why = busy;
    if (!why) {
        move = {controls->data.moveInputVec.x, controls->data.moveInputVec.y};
        if (controls->data.autoMove) move = {0, 1};
        auto* state = player->AsActorState();
        if (g_settings.trigger == kHotkey) {
            if (!g_hotkeyOn) why = "the hotkey toggle is off";
        } else if (g_settings.trigger == kWalkToggle) {
            // The game's own walk mode: while moving the actor says which it
            // is doing; while standing, the toggle says which it would do.
            const bool walking = player->IsMoving() ? !state->IsRunning() : !controls->data.running;
            if (!walking || state->IsSprinting()) why = "the game is in run mode (walk mode is the trigger)";
        }
    }
    // Outside the walk-mode trigger the body is generated whatever the pace:
    // running when the game would run.
    bool running = false, sneaking = false, sprinting = false;
    const bool midair = player->IsInMidair();
    if (!why) {
        auto* state = player->AsActorState();
        sneaking = state->IsSneaking();
        sprinting = state->IsSprinting();
        running = g_settings.trigger != kWalkToggle && (player->IsMoving() ? state->IsRunning() : controls->data.running);
    }
    // A moment off the ground, as running down a hill has all the time, is
    // not a fall; a real one stays generated only if that is wanted.
    static std::uint64_t leftGround = 0;
    if (!midair) leftGround = 0;
    else if (!leftGround) leftGround = GetTickCount64();
    if (!why && midair && !g_settings.air && GetTickCount64() - leftGround > 250) why = "in the air (off in the settings)";

    // Ground under where the feet were last shown.
    State& s = g_state;
    FootPoints points;
    RE::NiPoint3 anchor;
    float unitsToModel = 0;
    bool measure = false;
    RE::ObjectRefHandle take;
    std::int32_t takeCount = 0;
    bool takeArg = false, takeSound = true;
    {
        std::lock_guard lock(s.mutex);
        s.move = move;
        s.modeOn = !why;
        s.modeWhy = why ? why : "";
        s.modeTick = GetTickCount64();
        s.running = running;
        s.sneaking = sneaking;
        s.sprinting = sprinting;
        s.midair = midair;
        // The hand has arrived, or the reach was given up: now the thing is taken.
        if (s.reach == State::Reach::Take) {
            take = s.pickUp;
            takeCount = s.pickUpCount;
            takeArg = s.pickUpArg;
            takeSound = s.pickUpSound;
            s.pickUp = {};
            s.reach = State::Reach::None;
        }
        measure = g_settings.footRays && s.haveFootPoints && s.haveFrame && s.walker.owning() && s.unitsToModel > 0;
        points = s.footPoints;
        anchor = s.anchor;
        unitsToModel = s.unitsToModel;
    }
    if (take) {
        if (auto object = take.get(); object && !object->IsDisabled() && !object->IsMarkedForDeletion())
            g_originalPickUp(player, object.get(), takeCount, takeArg, takeSound);
    }
    if (!measure) return;
    auto* cell = player->GetParentCell();
    auto* world = cell ? cell->GetbhkWorld() : nullptr;
    if (!world) return;
    const RE::NiPoint3 position = player->GetPosition();
    const Vec2 at[4] = {points.ankle[0], points.toe[0], points.ankle[1], points.toe[1]};
    float heights[4] = {0, 0, 0, 0};
    bool hit[4] = {false, false, false, false};
    {
        RE::BSReadLockGuard guard(world->worldLock);
        for (int i = 0; i < 4; ++i) {
            const Vec3 offset = modelToSkyrim({at[i].x, 0, at[i].z}) * (1.0f / unitsToModel);
            const RE::NiPoint3 foot{anchor.x + offset.x, anchor.y + offset.y, position.z};
            float units = 0;
            // From knee height down to a deep step below.
            hit[i] = CastDown(world, player, foot, 0.5f / unitsToModel, 0.7f / unitsToModel, &units);
            heights[i] = units * unitsToModel;
        }
    }
    std::lock_guard lock(s.mutex);
    s.rayHeights.ankle[0] = heights[0];
    s.rayHeights.toe[0] = heights[1];
    s.rayHeights.ankle[1] = heights[2];
    s.rayHeights.toe[1] = heights[3];
    for (int i = 0; i < 4; ++i) s.rayHit[i] = hit[i];
    s.rayTick = GetTickCount64();
}

// Picking something up: the body reaches for it. Called with the state locked.
// Starts a reach for a thing at `at` and returns true, or says why not.
bool StartReach(State& s, RE::PlayerCharacter* player, RE::NiPoint3 at, const char* how) {
    const RE::NiPoint3 from = player->GetPosition();
    const float reach = s.unitsToModel > 0 ? std::hypot(at.x - from.x, at.y - from.y) * s.unitsToModel : 1e9f;
    // Only what is within a step and no higher than the chest; anything
    // else is taken as the game always takes it.
    const float height = (at.z - from.z) * s.unitsToModel;
    // The body need not be generated yet: the reach itself takes it over.
    const char* no = s.reach != State::Reach::None || s.walker.reaching() ? "already reaching for something"
                     : !s.modeOn || GetTickCount64() - s.modeTick > 500  ? "the body is the game's"
                     : !s.haveFrame || GetTickCount64() - s.lastTick > 200 ? "the body is not being animated"
                     : s.midair                                            ? "in the air"
                     : reach >= 1.1f                                       ? "too far away"
                     : height <= -0.4f || height >= 1.3f                   ? "too high or too low"
                                                                           : nullptr;
    SKSE::log::info("pick-up ({}): {:.2f} m away, {:+.2f} m up: {}{}", how, reach, height, no ? "no reach, " : "reaching for it", no ? no : "");
    if (no) return false;
    s.pickUp = {};
    s.reachAt = at;
    s.reach = State::Reach::Asked;
    s.reachSince = s.clock;
    return true;
}

// The game's pick-up of a thing in the world. When this is called, the game's
// own pick-up waits until the hand is there.
void OnPickUp(RE::PlayerCharacter* player, RE::TESObjectREFR* object, std::int32_t count, bool arg, bool sound) {
    State& s = g_state;
    bool held = false;
    if (g_settings.enabled && g_settings.pickUp && player && object) {
        std::lock_guard lock(s.mutex);
        // A reach begun a moment ago by the activation of this same thing is that reach.
        const bool begun = (s.reach == State::Reach::Asked || s.reach == State::Reach::Down) && !s.pickUp && s.clock - s.reachSince < 0.3;
        if (begun || StartReach(s, player, object->GetPosition(), "taken")) {
            s.pickUp = object->GetHandle();
            s.pickUpCount = count;
            s.pickUpArg = arg;
            s.pickUpSound = sound;
            held = true;
        }
    }
    if (!held) g_originalPickUp(player, object, count, arg, sound);
}

// The player activating something that is picked up or harvested. Not every
// game version takes things through the function above, so the reach is also
// started from here; then the thing is gone at once and the reach follows.
class ActivateSink : public RE::BSTEventSink<RE::TESActivateEvent> {
public:
    RE::BSEventNotifyControl ProcessEvent(const RE::TESActivateEvent* event, RE::BSTEventSource<RE::TESActivateEvent>*) override {
        auto* player = RE::PlayerCharacter::GetSingleton();
        if (!event || !player || !g_settings.enabled || !g_settings.pickUp || event->actionRef.get() != player || !event->objectActivated)
            return RE::BSEventNotifyControl::kContinue;
        auto* object = event->objectActivated.get();
        auto* base = object->GetBaseObject();
        if (!base) return RE::BSEventNotifyControl::kContinue;
        switch (base->GetFormType()) {
        case RE::FormType::Misc: case RE::FormType::Weapon: case RE::FormType::Armor: case RE::FormType::Ammo:
        case RE::FormType::Ingredient: case RE::FormType::AlchemyItem: case RE::FormType::Book: case RE::FormType::KeyMaster:
        case RE::FormType::SoulGem: case RE::FormType::Scroll: case RE::FormType::Flora: case RE::FormType::Tree:
            break;
        default:
            return RE::BSEventNotifyControl::kContinue;
        }
        State& s = g_state;
        std::lock_guard lock(s.mutex);
        StartReach(s, player, object->GetPosition(), "activated");
        return RE::BSEventNotifyControl::kContinue;
    }
};

// ------------------------------------------------------------ graph update
void OnGraphUpdate(RE::hkbBehaviorGraph* graph, const RE::hkbContext* context, float dt) {
    g_originalUpdate(graph, context, dt);
    if (!context || !context->character || graph != context->character->behaviorGraph.get() || !context->character->setup)
        return;
    auto* owner = GraphOf(context);
    RE::Actor* actor = owner ? owner->holder : nullptr;
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (!actor || actor != player) return;
    auto* object = actor->Get3D();
    if (!object) return;
    const std::uint64_t tick = GetTickCount64();

    State& s = g_state;
    std::lock_guard lock(s.mutex);
    // The player runs more than one graph (first and third person). Only the
    // fullest skeleton is the body.
    auto* skeleton = context->character->setup->animationSkeleton.get();
    if (s.character && s.character != context->character && s.skeleton && skeleton && tick - s.lastTick < 500 &&
        skeleton->bones.size() <= s.skeleton->bones.size())
        return;
    s.clock += std::clamp(dt, 0.0f, 0.1f);
    s.lastTick = tick;

    auto drop = [&](const char* why) {
        const bool held = s.walker.state() != Walker::State::Native;
        s.walker.release(why);
        if (held) LogRelease(s);
    };
    if (s.character != context->character || s.skeleton != skeleton) {
        s.character = context->character;
        s.skeleton = skeleton;
        s.rigFailed = !MakeRig(s.skeleton, &s.rig);
        drop("the skeleton changed");
        s.walker.reset();
        s.slope.reset();
        s.haveFrame = false;
        s.haveFootPoints = false;
        if (s.rigFailed) {
            SKSE::log::info("the player's skeleton is not a supported humanoid: walking stays the game's");
        } else {
            const auto& rest = s.rig.restGlobal;
            SKSE::log::info("player rig: {} bones, body root '{}', {:.5f} m per unit, rest hip height {:.1f}, rest ankle "
                            "height {:.1f}, actor scale {:.3f}",
                            s.rig.count, s.skeleton->bones[s.rig.bodyRoot].name.c_str(), s.rig.metresPerUnit,
                            rest[s.rig.bones[kRightLeg]].pos.z, s.rig.ankleRest, object->world.scale);
        }
    }
    if (s.rigFailed) return;
    s.controller = actor->GetCharController();

    const float scale = object->world.scale;
    if (!(scale > 0.05f)) return;
    s.unitsToModel = s.rig.metresPerUnit / scale;
    s.modelPerHavok = s.rig.metresPerUnit / (scale * RE::bhkWorld::GetWorldScale());
    const RE::NiPoint3 position = actor->GetPosition();
    if (!s.haveFrame) s.anchor = position;
    const Vec3 world = skyrimToModel({position.x - s.anchor.x, position.y - s.anchor.y, position.z - s.anchor.z}) * s.unitsToModel;
    const Vec2 capsule{world.x, world.z};
    if (s.haveFrame && (capsule - s.capsule).length() > 1.5f) {
        // Teleport or cell change: nothing recorded so far describes this place.
        drop("moved somewhere else");
        s.walker.reset();
        s.slope.reset();
        s.anchor = position;
        s.capsule = {};
        s.haveFrame = false;
        s.haveFootPoints = false;
        return;
    }
    s.capsule = capsule;
    s.height = world.y;
    s.slope.add(capsule, world.y, dt);
    // Game forward (sin a, cos a) is model (-sin a, cos a): heading -a.
    s.yaw = -actor->data.angle.z;
    s.haveFrame = true;

    auto* worker = g_worker.load();
    const bool active = g_settings.enabled && worker && worker->ready() && s.modeOn && tick - s.modeTick < 500;
    Input input;
    input.move = s.move;
    input.facing = s.yaw;
    input.active = active;
    // With the hotkey or always, the body is generated standing too.
    input.always = g_settings.trigger != kWalkToggle;
    // A fall is one from a quarter of a second off the ground.
    if (!s.midair) s.airSince = -1;
    else if (s.airSince < 0) s.airSince = s.clock;
    const bool falling = s.midair && s.clock - s.airSince > 0.25;
    s.airWeight = std::clamp(s.airWeight + (falling ? dt / 0.15f : -dt / 0.3f), 0.0f, 1.0f);
    const bool fast = (s.running || s.sprinting) && !s.sneaking;
    // What the game's animation is of; when that changes, so does the pose
    // the next clip is generated to arrive in.
    input.kind = falling ? 2 : s.sneaking ? 1 : s.sprinting ? 3 : s.running ? 4 : 0;
    const bool moving = s.move.length() > 0.1f;
    input.guide = falling ? g_settings.guideAir : s.sneaking ? g_settings.guideSneak : !moving ? g_settings.guideIdle
                  : s.sprinting ? g_settings.guideSprint : s.running ? g_settings.guideRun : g_settings.guideWalk;
    // Speeds: as fast as the game moves the character. Where that is not
    // known, running when the game would run and slower sneaking. A walk is
    // slower up or down a slope; a run is not.
    Tuning tuning = g_settings.tuning;
    const float slope = fast ? 1.0f : slopePace(s.posture.slope(), g_settings.posture.slope);
    const float pace = slope * (s.sneaking ? g_settings.sneakPace : 1.0f);
    if (fast) {
        const float speed = g_settings.runSpeed * (s.sprinting ? 1.35f : 1.0f);
        tuning.forwardSpeed = speed;
        tuning.backSpeed = speed * 0.6f;
        tuning.strafeSpeed = speed * 0.75f;
    }
    tuning.forwardSpeed *= pace;
    tuning.backSpeed *= pace;
    tuning.strafeSpeed *= pace;
    tuning.topForward = g_settings.topSpeed;
    tuning.topBack = g_settings.topSpeed * 0.55f;
    tuning.topStrafe = g_settings.topSpeed * 0.67f;
    tuning.maxRate = s.sprinting ? g_settings.sprintRate : g_settings.runRate;
    if (g_settings.gameSpeed && tick - s.speedTick < 200 && s.gameSpeed > 0.5f) input.speed = s.gameSpeed * slope;
    s.walker.tuning = tuning;

    // A pick-up: stand, go down to the thing, let the game take it, come up.
    if (s.reach == State::Reach::Asked || s.reach == State::Reach::Down) {
        input.move = {};
        // Given up when the body cannot be had, or was lost on the way down.
        const bool lost = !active || s.clock - s.reachSince > 3.0 ||
                          (s.reach == State::Reach::Down && s.walker.state() == Walker::State::Native);
        if (lost || (s.reach == State::Reach::Down && s.walker.reached(s.clock))) {
            s.walker.endReach();
            s.reach = State::Reach::Take;
        } else if (s.reach == State::Reach::Asked) {
            const Pose here = s.walker.owning() ? s.walker.sample(s.clock) : placed(standPose(), s.yaw, s.capsule);
            const Pose standing = placed(standPose(), headingOf(here), here.rootXZ());
            const Vec3 at = skyrimToModel({s.reachAt.x - s.anchor.x, s.reachAt.y - s.anchor.y, s.reachAt.z - position.z}) * s.unitsToModel;
            // No further than the arm goes without a step.
            Vec2 out = Vec2{at.x, at.z} - here.rootXZ();
            if (out.length() > 0.5f) out = out * (0.5f / out.length());
            s.reachObject = {here.root.x + out.x, std::max(at.y, 0.0f), here.root.z + out.z};
            s.walker.reach(reachPose(standing, s.reachObject, &s.reachHand), standing);
            s.reach = State::Reach::Down;
            ++s.reaches;
            SKSE::log::info("pick-up: reaching {:.2f} m out and down to {:.2f} m with the {} hand", out.length(), s.reachObject.y,
                            s.reachHand ? "right" : "left");
        }
    }
    s.walker.setInput(input);

    const bool was = s.walker.owning();
    if (was) {
        if (s.ownedSince < 0) {
            s.ownedSince = s.clock;
            s.walked = 0;
            s.kneeLow = 180;
            s.kneeHigh = 0;
            s.lastCapsule = s.capsule;
        }
        s.walked += (s.capsule - s.lastCapsule).length();
        s.lastCapsule = s.capsule;
        // The body stays within reach of the capsule: against a wall the
        // capsule stops and the walk is pulled back to it.
        const Vec2 off = s.walker.sample(s.clock).rootXZ() - s.capsule;
        s.bodyOff = off.length();
        if (s.bodyOff > 0.3f) {
            s.walker.shift(off * (-(s.bodyOff - 0.3f) / s.bodyOff));
            ++s.leashed;
        }
    }
    // Faster than the model runs, the game's speed is kept by carrying the
    // generated motion along: the stride stays the model's and the feet
    // slide by the difference.
    s.boost = {};
    if (was && input.speed > 0 && g_settings.keepSpeed > 0 && !falling) {
        const Vec2 going = s.walker.velocity(s.clock);
        const float speed = going.length(), short_ = input.speed - s.walker.stats().asked;
        if (speed > 1.0f && short_ > 0.05f && moving) {
            s.boost = going * (short_ * g_settings.keepSpeed * std::min((speed - 1.0f) / 1.5f, 1.0f) / speed);
            s.walker.shift(s.boost * std::clamp(dt, 0.0f, 0.1f));
        }
    }
    s.walker.update(s.clock);
    if (was && !s.walker.owning()) LogRelease(s);
    if (!was && s.walker.owning())
        SKSE::log::info("body taken over: first clip {} frames, model answered in {:.0f} ms", s.walker.stats().frames,
                        s.walker.stats().latency * 1000);
    Request request;
    if (worker && s.walker.makeRequest(s.clock, &request)) worker->submit(request);

    std::uint64_t due = g_nextReport.load();
    if (worker && tick > due && g_nextReport.compare_exchange_strong(due, tick + 20000)) {
        const auto& w = s.walker.stats();
        SKSE::log::info("moving: {}{}{}{}; the game moves the capsule at {:.2f} m/s, asked of the model {:.2f} m/s shown {:.2f}x "
                        "quicker, generated {:.2f} m/s; poses from the game's animation: {}{}",
                        s.sprinting ? "sprinting" : s.running ? "running" : "walking", s.sneaking ? ", sneaking" : "",
                        s.midair ? ", in the air" : "", input.always ? ", generated standing too" : "", s.gameSpeed, w.asked, w.rate,
                        w.generated, s.walker.guided(s.clock) ? "yes" : "no", w.keyed ? ", key pose" : "");
        SKSE::log::info("status: walk mode {}{}{}, {}{}{}{}{}; input strafe {:+.2f} forward {:+.2f}; frames written {}, "
                        "model runs {} ({} failed), clips {} ({} unusable, {} late), model {:.0f} ms per run, takeovers {}, "
                        "hand-backs {}",
                        s.modeOn ? "on" : "off", s.modeOn ? "" : ": ", s.modeWhy,
                        s.walker.owning() ? "body generated" : "body is the game's", *s.walker.waiting() ? ", waiting: " : "",
                        s.walker.waiting(), *s.poseSkip ? ", pose: " : "", s.poseSkip, s.move.x, s.move.z, s.written,
                        worker->generated(), worker->failures(), w.generations, w.rejected, w.late, worker->averageMs(),
                        w.takeovers, s.releases);
    }
}

// --------------------------------------------------------------- pose write
Channels Collect(const Rig& rig, const Xform* local) {
    Channels c;
    for (int j = 0; j < kJoints; ++j)
        if (rig.bones[j] >= 0) c.rotation[j] = local[rig.bones[j]].rot;
    c.root = local[rig.bodyRoot].pos;
    return c;
}

// Generated pose (metric space) -> this skeleton's bone-local pose.
bool Retarget(const State& s, const Pose& worldPose, const Xform* native, Xform* out) {
    const Quat toActor = Quat::rotY(-s.yaw);
    Pose pose;
    pose.root = toActor.rotate(worldPose.root - Vec3{s.capsule.x, 0, s.capsule.z});
    for (int j = 0; j < kJoints; ++j) pose.rot[j] = toActor * worldPose.rot[j];
    std::copy(native, native + s.rig.count, out);
    if (!fromModel(s.rig, pose, out)) return false;
    if (g_settings.keepNativeHead)
        for (int j : {kNeck1, kHead})
            if (s.rig.bones[j] >= 0) out[s.rig.bones[j]].rot = native[s.rig.bones[j]].rot;
    return true;
}

void WritePose(const State& s, const Channels& shown, RE::hkQsTransform* track, int count) {
    for (int j = 0; j < kJoints; ++j) {
        const int b = s.rig.bones[j];
        if (b < 0 || b >= count || !shown.rotation[j].finite()) continue;
        const Quat& q = shown.rotation[j];
        track[b].rotation.vec.quad = _mm_setr_ps(q.x, q.y, q.z, q.w);
    }
    if (const int b = s.rig.bodyRoot; b < count && shown.root.finite()) {
        alignas(16) float p[4];
        _mm_store_ps(p, track[b].translation.quad);
        track[b].translation.quad = _mm_setr_ps(shown.root.x, shown.root.y, shown.root.z, p[3]);
    }
}

// The walk as it is shown at `now`: the generated pose, carried smoothly over
// clip changes, styled, and stood on the ground actually there.
Pose Shown(State& s, double now, float dt, bool continuous) {
    Pose raw = s.walker.sample(now);
    const std::uint32_t splice = s.walker.spliceSerial();
    if (s.wasOwning && splice != s.seenSplice && continuous) {
        // What the new clip would have shown on the last two frames.
        const Pose before = s.walker.sample(s.lastOutTime), earlier = s.walker.sample(s.prevOutTime);
        const float span = std::clamp(static_cast<float>(s.lastOutTime - s.prevOutTime), 1e-3f, 0.1f);
        for (int j = 0; j < kJoints; ++j)
            s.modelInertia.set(j, toRotVec(s.lastRaw.rot[j] * before.rot[j].conj()),
                               toRotVec(s.prevRaw.rot[j] * earlier.rot[j].conj()), span, 6.0f);
        s.modelInertia.set(kJoints, s.lastRaw.root - before.root, s.prevRaw.root - earlier.root, span, 2.0f);
        s.modelInertia.start = s.lastOutTime;
        s.modelInertia.active = true;
    }
    if (!s.wasOwning) s.modelInertia.active = false;
    if (s.modelInertia.running(now, continuous)) {
        for (int j = 0; j < kJoints; ++j) raw.rot[j] = (fromRotVec(s.modelInertia.at(j, now)) * raw.rot[j]).normalized();
        raw.root += s.modelInertia.at(kJoints, now);
    }
    s.prevRaw = s.wasOwning ? s.lastRaw : raw;
    s.lastRaw = raw;

    const Positions joints = positionsOf(raw);
    for (int side = 0; side < 2; ++side) {
        const float knee = kneeAngle(joints, side);
        s.kneeLow = std::min(s.kneeLow, knee);
        s.kneeHigh = std::max(s.kneeHigh, knee);
    }
    const Vec2 velocity = s.walker.velocity(now);
    // The look, as set in the menu: an arched back straightened (not the
    // sneak's bend), arms brought down.
    raw = straightened(raw, g_settings.straighten * (s.sneaking ? 0.0f : 1.0f));
    raw = armsLowered(raw, g_settings.armsDown);
    Pose styled = s.stylist.apply(raw, velocity, dt, g_settings.style);
    PostureInput carry;
    carry.velocity = velocity;
    // Sneaking, the crouch is the game's animation's; only without it is one made here.
    carry.crouch = s.sneaking && !s.walker.guided(now);
    // The slope as the body meets it: along the way it is going.
    if (const float speed = velocity.length(); speed > 0.05f && s.airWeight < 0.5f)
        carry.slope = s.slope.gradient().dot(velocity) / speed * std::min(speed / 0.5f, 1.0f);
    styled = s.posture.apply(styled, carry, dt, g_settings.posture);
    if (const float weight = s.walker.reachWeight(now); weight > 0) {
        // The styling moved the arm; the hand still has to arrive.
        Pose onIt = styled;
        solveArm(&onIt, s.reachHand, s.reachObject + Vec3{0, 0.04f, 0});
        styled = blend(styled, onIt, weight);
    }
    s.footPoints = footPoints(styled);
    s.haveFootPoints = true;
    // Ground under each foot: measured where a ray found it, otherwise the
    // slope the capsule has been climbing.
    FootHeights heights = s.slope.heights(s.footPoints, s.capsule);
    if (g_settings.footRays && GetTickCount64() - s.rayTick < 250) {
        if (s.rayHit[0]) heights.ankle[0] = s.rayHeights.ankle[0];
        if (s.rayHit[1]) heights.toe[0] = s.rayHeights.toe[0];
        if (s.rayHit[2]) heights.ankle[1] = s.rayHeights.ankle[1];
        if (s.rayHit[3]) heights.toe[1] = s.rayHeights.toe[1];
    }
    // In the air there is no ground to stand the feet on.
    return s.feet.apply(styled, heights, dt, g_settings.ground * (1.0f - s.airWeight), s.height);
}

void ApplyPose(RE::hkbGenerator* generator, const RE::hkbContext* context, RE::hkbGeneratorOutput* output, float offset) {
    if (!context || !context->character || offset != 0) return;
    State& s = g_state;
    // Root generator classes are shared with every other character and with
    // animated props; this cheap test turns all of them away.
    if (context->character != s.character) return;
    const auto* top = context->character->behaviorGraph.get();
    if (!top || context->behavior != top || generator != ActiveRoot(*top)) return;
    std::lock_guard lock(s.mutex);
    // A stale registration (3D unloaded, address reused) stops being
    // refreshed by the update hook and must never be written through.
    if (!s.haveFrame || s.rigFailed || s.character != context->character || GetTickCount64() - s.lastTick > 200) return;
    const bool owning = s.walker.owning();
    if (!owning && !s.wasOwning && !s.inertia.active && s.walker.state() == Walker::State::Native && !s.modeOn) return;
    int count = 0;
    auto* track = PoseTrack(output, &count);
    if (!track || !supportsPoseCount(s.rig, count)) {
        s.poseSkip = track ? "the pose has a different bone count" : "no pose track in the graph's output";
        if (s.walker.state() != Walker::State::Native) {
            s.walker.release("the game gave no pose to write over");
            LogRelease(s);
        }
        return;
    }
    std::array<Xform, kMaxBones> native, out;
    for (int b = 0; b < s.rig.count; ++b) native[b] = ReadTransform(b < count ? track[b] : s.skeleton->referencePose[b]);

    const double now = s.clock;
    if (now == s.lastOutTime) {
        // Second evaluation within one frame: show the same pose again.
        if (s.lastWrote) WritePose(s, {s.lastOut, s.lastOutRoot}, track, count);
        return;
    }
    const float since = static_cast<float>(now - s.lastOutTime);
    const bool continuous = since > 1e-4f && since < 0.12f;
    const float dt = continuous ? since : 1.0f / 60;
    const Channels nativeChannels = Collect(s.rig, native.data());

    // The game's animation, read every frame whoever owns the body: it is
    // what the game (and any animation replacer) would show for what the
    // character is doing, and the pose each generated clip is made to arrive in.
    Pose pose;
    const bool readable = toModel(s.rig, native.data(), &pose);
    if (readable) s.walker.guide(now, pose);
    if (!owning) {
        // History for a first request: the game's pose in the metric space.
        if (readable) {
            const Quat fromActor = Quat::rotY(s.yaw);
            pose.root = fromActor.rotate(pose.root) + Vec3{s.capsule.x, 0, s.capsule.z};
            for (int j = 0; j < kJoints; ++j) pose.rot[j] = fromActor * pose.rot[j];
            s.walker.observeNative(now, pose);
            s.poseSkip = "";
        } else {
            s.poseSkip = "the pose could not be read as a humanoid";
        }
        s.stylist.reset();
        s.feet.reset();
        s.posture.reset();
        s.haveFootPoints = false;
    }
    Channels target = nativeChannels;
    bool generated = false;
    if (owning) {
        if (Retarget(s, Shown(s, now, dt, continuous), native.data(), out.data())) {
            target = Collect(s.rig, out.data());
            generated = true;
            // Shares of the game's own animation, as set in the menu: all of
            // the body in the air, the arms, the back.
            const float air = s.airWeight * g_settings.airGame;
            auto share = [&](int j, float w) {
                w = std::max(w, air);
                if (w > 0 && s.rig.bones[j] >= 0) target.rotation[j] = nlerp(target.rotation[j], nativeChannels.rotation[j], w);
            };
            for (int j = 0; j < kJoints; ++j)
                share(j, j >= kLeftShoulder && j <= kRightMiddleEnd ? g_settings.armsGame
                         : j >= kSpine1 && j <= kChest              ? g_settings.backGame
                                                                     : 0.0f);
            if (air > 0) target.root = lerp(target.root, nativeChannels.root, air);
        } else {
            s.walker.release("the generated pose could not be put on this skeleton");
            LogRelease(s);
        }
    }
    s.seenSplice = s.walker.spliceSerial();

    // When the body changes hands, carry the on-screen pose over and let the
    // difference decay.
    if (generated != s.wasOwning && continuous) {
        const float span = std::clamp(static_cast<float>(s.lastOutTime - s.prevOutTime), 1e-3f, 0.1f);
        for (int i = 0; i < kTracked; ++i) {
            Vec3 x0, x1;
            if (generated) {
                // The first clip continues the game's pose, so the new source
                // moves as the screen did: only the offset is carried.
                x0 = x1 = i < kJoints ? toRotVec(s.lastOut[i] * target.rotation[i].conj()) : s.lastOutRoot - target.root;
            } else if (i < kJoints) {
                x0 = toRotVec(s.lastOut[i] * s.lastNative[i].conj());
                x1 = toRotVec(s.prevOut[i] * s.prevNative[i].conj());
            } else {
                x0 = s.lastOutRoot - s.lastNativeRoot;
                x1 = s.prevOutRoot - s.prevNativeRoot;
            }
            s.inertia.set(i, x0, x1, span, i < kJoints ? 6.0f : 150.0f);
        }
        s.inertia.start = s.lastOutTime;
        s.inertia.active = true;
    }
    s.wasOwning = generated;

    Channels shown = target;
    if (s.inertia.running(now, continuous)) {
        for (int i = 0; i < kJoints; ++i) shown.rotation[i] = (fromRotVec(s.inertia.at(i, now)) * target.rotation[i]).normalized();
        shown.root = target.root + s.inertia.at(kJoints, now);
    }

    s.prevOut = s.lastOut;
    s.prevOutRoot = s.lastOutRoot;
    s.prevOutTime = s.lastOutTime;
    s.prevNative = s.lastNative;
    s.prevNativeRoot = s.lastNativeRoot;
    s.lastOut = shown.rotation;
    s.lastOutRoot = shown.root;
    s.lastOutTime = now;
    s.lastNative = nativeChannels.rotation;
    s.lastNativeRoot = nativeChannels.root;
    s.lastWrote = generated || s.inertia.active;
    if (!s.lastWrote) return;  // plain game animation: nothing to write
    WritePose(s, shown, track, count);
    ++s.written;
}

template <std::size_t Index>
void OnGenerate(RE::hkbGenerator* generator, const RE::hkbContext* context, const void* children,
                RE::hkbGeneratorOutput* output, float offset) {
    g_originalGenerate[Index](generator, context, children, output, offset);
    ApplyPose(generator, context, output, offset);
}
template <std::size_t... Indices>
void InstallGenerate(std::index_sequence<Indices...>) {
    ((g_originalGenerate[Indices] = reinterpret_cast<Generate>(
          REL::Relocation<std::uintptr_t>{g_rootVtables[Indices]}.write_vfunc(0x17, OnGenerate<Indices>))),
     ...);
}

// ------------------------------------------------------- character controller
// While the body is generated, the capsule is moved along the generated walk
// instead of by the game's movement, so the feet decide where the character
// goes. Gravity and the vertical lane stay the game's.
RE::hkVector4 Steer(RE::bhkCharacterController* controller, const RE::hkVector4& native) {
    State& s = g_state;
    if (controller != s.controller || !g_settings.enabled || !g_settings.driveCapsule) return native;
    std::lock_guard lock(s.mutex);
    if (s.controller != controller || !s.haveFrame || s.modelPerHavok <= 0 || GetTickCount64() - s.lastTick > 200) return native;
    {
        // How fast the game wants the character moved: the generated walk goes at that.
        alignas(16) float asked[4];
        _mm_store_ps(asked, native.quad);
        const float speed = std::hypot(asked[0], asked[1]) * s.modelPerHavok;
        if (std::isfinite(speed)) {
            s.gameSpeed += (std::min(speed, 9.0f) - s.gameSpeed) * 0.35f;
            s.speedTick = GetTickCount64();
        }
    }
    if (!s.walker.owning()) return native;
    Vec2 drive = s.walker.velocity(s.clock) + s.boost + (s.walker.sample(s.clock).rootXZ() - s.capsule) * 4.0f;
    if (!std::isfinite(drive.x) || !std::isfinite(drive.z)) return native;
    if (drive.length() > 8.5f) drive = drive * (8.5f / drive.length());
    alignas(16) float v[4];
    _mm_store_ps(v, native.quad);
    RE::hkVector4 result = native;
    result.quad = _mm_setr_ps(-drive.x / s.modelPerHavok, drive.z / s.modelPerHavok, v[2], v[3]);
    return result;
}
void OnProxyVelocity(RE::bhkCharacterController* controller, const RE::hkVector4& v) {
    g_originalProxy(controller, Steer(controller, v));
}
void OnRigidVelocity(RE::bhkCharacterController* controller, const RE::hkVector4& v) {
    g_originalRigid(controller, Steer(controller, v));
}

// ------------------------------------------------------------------- input
class ToggleSink : public RE::BSTEventSink<RE::InputEvent*> {
public:
    RE::BSEventNotifyControl ProcessEvent(RE::InputEvent* const* events, RE::BSTEventSource<RE::InputEvent*>*) override {
        if (!events || !g_settings.hotkey || !g_settings.enabled || g_settings.trigger != kHotkey)
            return RE::BSEventNotifyControl::kContinue;
        if (auto* ui = RE::UI::GetSingleton(); ui && ui->GameIsPaused()) return RE::BSEventNotifyControl::kContinue;
        for (auto* event = *events; event; event = event->next) {
            const auto* button = event->AsButtonEvent();
            if (!button || event->GetDevice() != RE::INPUT_DEVICE::kKeyboard || !button->IsDown() ||
                button->GetIDCode() != g_settings.hotkey)
                continue;
            const bool on = !g_hotkeyOn.exchange(!g_hotkeyOn);
            RE::SendHUDMessage::ShowHUDMessage(on ? "Immersive walk: on" : "Immersive walk: off");
        }
        return RE::BSEventNotifyControl::kContinue;
    }
};

void Deliver(const Request& request, const float* motions, int tokens) {
    State& s = g_state;
    std::lock_guard lock(s.mutex);
    if (motions)
        s.walker.deliver(request, motions, tokens, s.clock);
    else
        s.walker.failed(request, s.clock);
}

// The model is loaded the first time the mod is on: at start-up, or when it
// is switched on in the menu.
void EnsureWorker() {
    static std::mutex once;
    std::lock_guard lock(once);
    if (g_worker.load()) return;
    Worker::Options options;
    options.model = g_directory / L"motionbricks_soma.onnx";
    options.library = g_directory / L"onnxruntime.dll";
    options.gpu = g_settings.useDirectML;
    options.allowCpu = g_settings.allowCpu;
    options.adapter = g_settings.adapter;
    options.cpuThreads = g_settings.cpuThreads;
    g_worker = new Worker(options, Deliver, [](const std::string& text) { SKSE::log::info("{}", text); });
    SKSE::log::info("loading the model from {}", g_directory.string());
}

void Install() {
    InstallGenerate(std::make_index_sequence<g_rootVtables.size()>{});
    REL::Relocation<std::uintptr_t> graphs{RE::VTABLE_hkbBehaviorGraph[0]};
    g_originalUpdate = reinterpret_cast<Update>(graphs.write_vfunc(5, OnGraphUpdate));
    REL::Relocation<std::uintptr_t> proxy{RE::VTABLE_bhkCharProxyController[1]};
    REL::Relocation<std::uintptr_t> rigid{RE::VTABLE_bhkCharRigidBodyController[0]};
    g_originalProxy = reinterpret_cast<SetVelocity>(proxy.write_vfunc(7, OnProxyVelocity));
    g_originalRigid = reinterpret_cast<SetVelocity>(rigid.write_vfunc(7, OnRigidVelocity));
    REL::Relocation<std::uintptr_t> player{RE::VTABLE_PlayerCharacter[0]};
    g_originalPlayerUpdate = reinterpret_cast<PlayerUpdate>(player.write_vfunc(0xAD, OnPlayerUpdate));
    g_originalPickUp = reinterpret_cast<PickUp>(player.write_vfunc(0xCC, OnPickUp));
    if (auto* events = RE::ScriptEventSourceHolder::GetSingleton()) {
        static ActivateSink activations;
        events->AddEventSink<RE::TESActivateEvent>(&activations);
    }
    if (auto* input = RE::BSInputDeviceManager::GetSingleton()) {
        static ToggleSink sink;
        input->AddEventSink(&sink);
    }
    SKSE::log::info("hooks installed");
    if (g_settings.enabled) EnsureWorker();
}

// -------------------------------------------------------------------- menu
// Pages in SKSE Menu Framework, when it is installed. Its DLL exports Dear
// ImGui's C API; only what the pages use is looked up.
struct ImVec2 {
    float x = 0, y = 0;
};
struct Gui {
    void (*addSectionItem)(const char*, void(__stdcall*)()) = nullptr;
    void (*text)(const char*, const char*) = nullptr;
    void (*separatorText)(const char*) = nullptr;
    bool (*checkbox)(const char*, bool*) = nullptr;
    bool (*sliderInt)(const char*, int*, int, int, const char*, int) = nullptr;
    bool (*sliderFloat)(const char*, float*, float, float, const char*, int) = nullptr;
    bool (*button)(const char*, ImVec2) = nullptr;
    void (*sameLine)(float, float) = nullptr;
} g_gui;
std::string g_saved;

void Line(const std::string& text) { g_gui.text(text.c_str(), nullptr); }

// The adapter DirectML was asked to run on.
std::string AdapterName(int index) {
    std::string name = std::format("adapter {}", index);
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) return name;
    IDXGIAdapter1* adapter = nullptr;
    if (SUCCEEDED(factory->EnumAdapters1(static_cast<UINT>(index), &adapter)) && adapter) {
        DXGI_ADAPTER_DESC1 description{};
        if (SUCCEEDED(adapter->GetDesc1(&description))) {
            char utf8[256] = {};
            WideCharToMultiByte(CP_UTF8, 0, description.Description, -1, utf8, sizeof(utf8) - 1, nullptr, nullptr);
            name = std::format("{} ({:.1f} GB, adapter {})", utf8,
                               static_cast<double>(description.DedicatedVideoMemory) / (1024.0 * 1024.0 * 1024.0), index);
        }
        adapter->Release();
    }
    factory->Release();
    return name;
}

const char* TriggerName(int trigger) {
    return trigger == kHotkey ? "the hotkey: standing, walking, running, sprinting" : trigger == kAlways ? "always outside combat: standing, walking, running, sprinting" : "the game's walk mode (Caps Lock by default)";
}

void __stdcall RenderStatus() {
    Line(std::format("Immersive Walk {}.{}.{}.{}", IW_VERSION_MAJOR, IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD));
    g_gui.separatorText("Compute device");
    auto* worker = g_worker.load();
    if (!worker) {
        Line(g_settings.enabled ? "Not started yet (starts when the game's data has loaded)."
                                : "The mod is switched off and the model has not been loaded.");
    } else if (worker->failed()) {
        Line("The model failed to load; all walking is the game's own.");
        Line(worker->loadStatus());
    } else if (!worker->ready()) {
        Line("Loading the model...");
        Line("Asked for: " + g_device);
    } else {
        Line(worker->usesGpu() ? "GPU (DirectML): " + g_device
                               : std::string("CPU, ") + std::to_string(g_settings.cpuThreads) + " threads. " +
                                     (g_settings.useDirectML ? "DirectML could not start on " + g_device : "UseDirectML=0 in the INI"));
        Line("Runtime: " + worker->loadStatus());
        Line(std::format("Model: {:.1f} ms last run, {:.1f} ms average, {:.0f} ms first run; loaded in {:.1f} s; {} runs, {} failed",
                         worker->lastMs(), worker->averageMs(), worker->warmupMs(), worker->loadSeconds(),
                         worker->generated(), worker->failures()));
    }

    State& s = g_state;
    std::lock_guard lock(s.mutex);
    const auto& w = s.walker.stats();
    const auto mode = s.walker.state();
    g_gui.separatorText("Walk mode");
    Line(std::format("Trigger: {}", TriggerName(g_settings.trigger)));
    const bool fresh = GetTickCount64() - s.modeTick < 1000;
    Line(!fresh ? "Walk mode: off (the player is not being updated)"
                : s.modeOn ? std::string("Walk mode: on") : std::format("Walk mode: off, because: {}", s.modeWhy));
    if (s.rigFailed) Line("The player's skeleton is not a supported humanoid.");
    Line(mode == Walker::State::Owning    ? std::format("Body: generated for {:.1f} s, {:.1f} m walked", s.clock - s.ownedSince, s.walked)
         : mode == Walker::State::Pending ? std::string("Body: the game's, waiting for the first generated clip")
                                          : std::string("Body: the game's animation"));
    if (mode == Walker::State::Native && s.modeOn && *s.walker.waiting()) Line(std::format("Waiting: {}", s.walker.waiting()));
    if (*s.poseSkip) Line(std::format("Pose: {}", s.poseSkip));
    Line(std::format("Last hand-back to the game: {}", *s.walker.lastRelease() ? s.walker.lastRelease() : "none"));

    g_gui.separatorText("Controller");
    Line(std::format("Input: strafe {:+.2f}, forward {:+.2f}; speed asked {:.2f} m/s, generated {:.2f} m/s", s.move.x, s.move.z,
                     w.asked, w.generated));
    Line(std::format("Clip: {} tokens, {} frames, {:.2f} s left; requested {:.0f} ms ahead; model answers in {:.0f} ms",
                     w.tokens, w.frames, w.remaining, w.lead * 1000, w.latency * 1000));
    Line(std::format("Generations {} ({} unusable, {} late); takeovers {}, hand-backs {}; frames written {}", w.generations,
                     w.rejected, w.late, w.takeovers, s.releases, s.written));
    Line(std::format("Pace correction: forward {:.2f}, backward {:.2f}, sideways {:.2f}, running {:.2f}; turning {:+.0f} degrees/s", w.pace[0],
                     w.pace[1], w.pace[2], w.pace[3], w.turnRate * 180 / kPi));
    Line(std::format("Generated hips {:.2f} m from the capsule; pulled back {} times", s.bodyOff, s.leashed));
    Line(std::format("The game moves the capsule at {:.2f} m/s; carried along at {:.2f} m/s beyond the model's stride; clips shown {:.2f}x quicker",
                     s.gameSpeed, s.boost.length(), w.rate));
    Line(std::format("Poses come from {}{}", !s.walker.guided(s.clock) ? "the model alone" : w.keyed ? "a key pose of the game's animation (left foot forward)"
                                                                                                : "the game's animation as it plays",
                     s.midair ? "; in the air" : ""));
    Line(std::format("Pace: {}{}; pick-ups reached for {}{}", s.sprinting ? "sprinting" : s.running && !s.sneaking ? "running" : "walking", s.sneaking ? ", sneaking" : "",
                     s.reaches, s.reach != State::Reach::None ? " (reaching now)" : ""));

    g_gui.separatorText("Styling and ground");
    Line(std::format("Style {:.2f}: pelvis drop {:+.1f} degrees, turn {:+.1f} degrees, ankles {:.0f} cm apart; knees {:.0f}..{:.0f} degrees",
                     g_settings.style.amount, s.stylist.lastDrop(), s.stylist.lastTurn(), s.stylist.ankleGap() * 100, s.kneeLow,
                     s.kneeHigh));
    Line(std::format("Carriage: leaning {:+.1f} degrees, hips lowered {:.1f} cm, slope along the way {:+.0f}%", s.posture.lastLean(),
                     s.posture.lastLower() * 100, s.posture.slope() * 100));
    const bool rays = g_settings.footRays && GetTickCount64() - s.rayTick < 250;
    const int hits = rays ? s.rayHit[0] + s.rayHit[1] + s.rayHit[2] + s.rayHit[3] : 0;
    Line(std::format("Ground: {}; slope under the capsule {:.0f}%", !g_settings.footRays ? "slope estimate only (foot rays are off)"
                                                                     : rays ? std::format("{} of 4 foot rays found ground", hits)
                                                                            : std::string("no foot rays cast (not walking)"),
                     s.slope.gradient().length() * 100));
    Line(std::format("Feet moved: left {:+.1f} cm, right {:+.1f} cm; hips {:+.1f} cm; foot tilt left {:+.0f}, right {:+.0f} degrees",
                     s.feet.footOffset(0) * 100, s.feet.footOffset(1) * 100, s.feet.hipOffset() * 100,
                     s.feet.footPitch(0) * 180 / kPi, s.feet.footPitch(1) * 180 / kPi));
}

void WriteSetting(const wchar_t* key, const std::string& value) {
    WritePrivateProfileStringW(L"General", key, std::wstring(value.begin(), value.end()).c_str(), g_ini.c_str());
}

void __stdcall RenderSettings() {
    auto& s = g_settings;
    Line("Changes apply at once. Save to keep them for the next launch.");
    g_gui.separatorText("Immersive walk");
    if (g_gui.checkbox("Enabled", &s.enabled) && s.enabled) EnsureWorker();
    g_gui.sliderInt("Trigger", &s.trigger, 0, 2, s.trigger == kHotkey ? "hotkey" : s.trigger == kAlways ? "always" : "walk mode", 0);
    Line(std::format("Walking is generated in third person when: {}", s.trigger == kHotkey
                                                                           ? std::format("toggled with the hotkey (scan code {}), walking and running; now {}", s.hotkey, g_hotkeyOn.load() ? "on" : "off")
                                                                           : s.trigger == kAlways ? std::string("always outside combat; running is generated too")
                                                                                                  : std::string("the game's walk mode is on (Caps Lock by default)")));
    g_gui.checkbox("Also while sprinting", &s.sprint);
    g_gui.checkbox("Also through jumps and falls", &s.air);

    g_gui.separatorText("Poses taken from the game's animations (and animation replacers)");
    g_gui.checkbox("Clips arrive in the game's pose (off: the model chooses every pose)", &s.tuning.guided);
    g_gui.checkbox("Always the same moment of the stride, as NVIDIA's demo does (off: whichever frame is playing)", &s.tuning.keyPose);
    g_gui.checkbox("Standing", &s.guideIdle);
    g_gui.sameLine(0, -1);
    g_gui.checkbox("Walking", &s.guideWalk);
    g_gui.sameLine(0, -1);
    g_gui.checkbox("Running", &s.guideRun);
    g_gui.sameLine(0, -1);
    g_gui.checkbox("Sprinting", &s.guideSprint);
    g_gui.sameLine(0, -1);
    g_gui.checkbox("Sneaking", &s.guideSneak);
    g_gui.sameLine(0, -1);
    g_gui.checkbox("In the air", &s.guideAir);
    g_gui.sliderFloat("In the air: share of the game's own jump and fall animation shown", &s.airGame, 0.0f, 1.0f, "%.2f", 0);
    g_gui.sliderFloat("Arms: share of the game's animation", &s.armsGame, 0.0f, 1.0f, "%.2f", 0);
    g_gui.sliderFloat("Back: share of the game's animation", &s.backGame, 0.0f, 1.0f, "%.2f", 0);

    g_gui.separatorText("Look");
    g_gui.sliderFloat("Back straightened (0 as generated, 1 no arch or bow)", &s.straighten, 0.0f, 1.0f, "%.2f", 0);
    g_gui.sliderFloat("Arms brought down (0 as generated, 1 hanging)", &s.armsDown, 0.0f, 1.0f, "%.2f", 0);

    g_gui.separatorText("Speed");
    g_gui.checkbox("Move as fast as the game does (off: the speeds below)", &s.gameSpeed);
    g_gui.sliderFloat("Fastest the model is asked to run (m/s; NVIDIA's demo: 4.5)", &s.topSpeed, 2.5f, 5.5f, "%.2f", 0);
    g_gui.sliderFloat("Faster than that: keep the game's speed, feet slide (0 slower but planted)", &s.keepSpeed, 0.0f, 1.0f, "%.2f", 0);
    g_gui.sliderFloat("Running: play clips quicker, at most (1 as generated; uneven strides above)", &s.runRate, 1.0f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Sprinting: play clips quicker, at most", &s.sprintRate, 1.0f, 2.0f, "%.2f", 0);
    g_gui.sliderFloat("Speeding up (half-life, s; demo 0.6)", &s.tuning.accelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Slowing down (half-life, s; demo 0.4)", &s.tuning.decelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Turning the way of travel (half-life, s; demo 0.2)", &s.tuning.velocityHalflife, 0.05f, 1.0f, "%.2f", 0);

    g_gui.separatorText("Generation");
    g_gui.sliderFloat("Target set this many seconds of travel ahead (demo 1.0)", &s.tuning.horizon, 0.6f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Target distance scale (demo 0.97)", &s.tuning.pace, 0.7f, 1.3f, "%.2f", 0);
    g_gui.sliderInt("Next clip takes over this many frames before the end (demo 10)", &s.tuning.earlyFrames, 0, 20, "%d", 0);
    g_gui.sliderInt("Shortest clip (tokens of 4 frames; demo 8)", &s.tuning.minTokens, 6, 16, "%d", 0);
    g_gui.sliderInt("Longest clip (tokens; demo 14)", &s.tuning.maxTokens, 6, 16, "%d", 0);
    if (s.tuning.maxTokens < s.tuning.minTokens) s.tuning.maxTokens = s.tuning.minTokens;

    g_gui.separatorText("Speeds without the game's");
    g_gui.sliderFloat("Forward speed (m/s)", &s.tuning.forwardSpeed, 0.5f, 2.2f, "%.2f", 0);
    g_gui.sliderFloat("Backward speed (m/s)", &s.tuning.backSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Sideways speed (m/s)", &s.tuning.strafeSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Running speed (m/s; hotkey and always triggers)", &s.runSpeed, 2.2f, 4.2f, "%.2f", 0);
    g_gui.checkbox("Also while sneaking", &s.sneak);
    g_gui.sliderFloat("Sneaking speed (share of walking)", &s.sneakPace, 0.3f, 1.0f, "%.2f", 0);
    g_gui.checkbox("Reach down for things picked up", &s.pickUp);
    g_gui.sliderFloat("Walk-mode trigger: hand back to the game's idle after standing (s, 0 never)", &s.tuning.standSeconds, 0.0f, 30.0f, "%.0f", 0);

    g_gui.separatorText("Feminine styling");
    g_gui.sliderFloat("Amount (0 is the model's own walk)", &s.style.amount, 0.0f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Feet toward the midline, walking (m)", &s.style.trackWalk, 0.0f, 0.1f, "%.3f", 0);
    g_gui.sliderFloat("Feet toward the midline, standing (m)", &s.style.trackStand, 0.0f, 0.12f, "%.3f", 0);
    g_gui.sliderFloat("Pelvis drop on the swinging side (degrees)", &s.style.hipDrop, 0.0f, 6.0f, "%.1f", 0);
    g_gui.sliderFloat("Pelvis turn into each step (degrees)", &s.style.hipTurn, 0.0f, 10.0f, "%.1f", 0);
    g_gui.sliderFloat("Pelvis shift over the standing foot (m)", &s.style.hipShift, 0.0f, 0.04f, "%.3f", 0);
    g_gui.sliderFloat("Hips lowered (m)", &s.style.hipLower, 0.0f, 0.04f, "%.3f", 0);
    g_gui.sliderFloat("Chest stays level (1 fully)", &s.style.chestCounter, 0.0f, 1.0f, "%.2f", 0);
    g_gui.sliderFloat("Arms toward the body (degrees)", &s.style.armsIn, 0.0f, 10.0f, "%.1f", 0);

    g_gui.separatorText("Carriage");
    g_gui.sliderFloat("Lean into the walk (degrees)", &s.posture.lean, 0.0f, 10.0f, "%.1f", 0);
    g_gui.sliderFloat("Shoulders turn against the hips (degrees)", &s.posture.shoulderTurn, 0.0f, 10.0f, "%.1f", 0);
    g_gui.sliderFloat("Shoulders dip toward the standing leg (degrees)", &s.posture.shoulderTilt, 0.0f, 5.0f, "%.1f", 0);
    g_gui.sliderFloat("Effort on slopes: lean, bent knees, slower (0 off)", &s.posture.slope, 0.0f, 2.0f, "%.2f", 0);
    g_gui.sliderFloat("Sneak: hips lowered (m)", &s.posture.crouchDepth, 0.05f, 0.35f, "%.2f", 0);
    g_gui.sliderFloat("Sneak: lean forward (degrees)", &s.posture.crouchLean, 0.0f, 45.0f, "%.0f", 0);

    g_gui.separatorText("Behaviour");
    g_gui.checkbox("Capsule follows the generated walk", &s.driveCapsule);
    g_gui.checkbox("Keep the game's head and neck animation", &s.keepNativeHead);
    g_gui.checkbox("Measure the ground under each foot with rays", &s.footRays);
    g_gui.sliderFloat("Feet and hips follow slopes and stairs (0 off)", &s.ground, 0.0f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Blend to and from the game's animation (s)", &s.blendSeconds, 0.05f, 1.0f, "%.2f", 0);

    if (g_gui.button("Save to ImmersiveWalk.ini", {})) {
        auto number = [](float v, int digits) { return std::format("{:.{}f}", v, digits); };
        WriteSetting(L"Enabled", s.enabled ? "1" : "0");
        WriteSetting(L"Trigger", std::to_string(s.trigger));
        WriteSetting(L"ForwardSpeed", number(s.tuning.forwardSpeed, 2));
        WriteSetting(L"BackSpeed", number(s.tuning.backSpeed, 2));
        WriteSetting(L"StrafeSpeed", number(s.tuning.strafeSpeed, 2));
        WriteSetting(L"StandSeconds", number(s.tuning.standSeconds, 0));
        WriteSetting(L"RunSpeed", number(s.runSpeed, 2));
        WriteSetting(L"Sneaking", s.sneak ? "1" : "0");
        WriteSetting(L"SneakPace", number(s.sneakPace, 2));
        WriteSetting(L"PickUpReach", s.pickUp ? "1" : "0");
        WriteSetting(L"Sprinting", s.sprint ? "1" : "0");
        WriteSetting(L"InTheAir", s.air ? "1" : "0");
        WriteSetting(L"GameSpeed", s.gameSpeed ? "1" : "0");
        WriteSetting(L"PoseFromGame", s.tuning.guided ? "1" : "0");
        WriteSetting(L"KeyPose", s.tuning.keyPose ? "1" : "0");
        WriteSetting(L"PoseFromGameIdle", s.guideIdle ? "1" : "0");
        WriteSetting(L"PoseFromGameWalk", s.guideWalk ? "1" : "0");
        WriteSetting(L"PoseFromGameRun", s.guideRun ? "1" : "0");
        WriteSetting(L"PoseFromGameSprint", s.guideSprint ? "1" : "0");
        WriteSetting(L"PoseFromGameSneak", s.guideSneak ? "1" : "0");
        WriteSetting(L"PoseFromGameAir", s.guideAir ? "1" : "0");
        WriteSetting(L"TopSpeed", number(s.topSpeed, 2));
        WriteSetting(L"RunPlayback", number(s.runRate, 2));
        WriteSetting(L"SprintPlayback", number(s.sprintRate, 2));
        WriteSetting(L"KeepGameSpeed", number(s.keepSpeed, 2));
        WriteSetting(L"AirGameAnimation", number(s.airGame, 2));
        WriteSetting(L"ArmsGameAnimation", number(s.armsGame, 2));
        WriteSetting(L"BackGameAnimation", number(s.backGame, 2));
        WriteSetting(L"BackStraighten", number(s.straighten, 2));
        WriteSetting(L"ArmsDown", number(s.armsDown, 2));
        WriteSetting(L"SpeedUpHalflife", number(s.tuning.accelHalflife, 2));
        WriteSetting(L"SlowDownHalflife", number(s.tuning.decelHalflife, 2));
        WriteSetting(L"TurnHalflife", number(s.tuning.velocityHalflife, 2));
        WriteSetting(L"TargetSeconds", number(s.tuning.horizon, 2));
        WriteSetting(L"TargetPace", number(s.tuning.pace, 2));
        WriteSetting(L"EarlyFrames", std::to_string(s.tuning.earlyFrames));
        WriteSetting(L"MinTokens", std::to_string(s.tuning.minTokens));
        WriteSetting(L"MaxTokens", std::to_string(s.tuning.maxTokens));
        WriteSetting(L"BackLean", number(s.posture.lean, 1));
        WriteSetting(L"ShoulderTurn", number(s.posture.shoulderTurn, 1));
        WriteSetting(L"ShoulderTilt", number(s.posture.shoulderTilt, 1));
        WriteSetting(L"SlopeEffort", number(s.posture.slope, 2));
        WriteSetting(L"SneakDepth", number(s.posture.crouchDepth, 2));
        WriteSetting(L"SneakLean", number(s.posture.crouchLean, 0));
        WriteSetting(L"Style", number(s.style.amount, 2));
        WriteSetting(L"StyleNarrowWalk", number(s.style.trackWalk, 3));
        WriteSetting(L"StyleNarrowStand", number(s.style.trackStand, 3));
        WriteSetting(L"StyleHipDrop", number(s.style.hipDrop, 1));
        WriteSetting(L"StyleHipTurn", number(s.style.hipTurn, 1));
        WriteSetting(L"StyleHipShift", number(s.style.hipShift, 3));
        WriteSetting(L"StyleHipLower", number(s.style.hipLower, 3));
        WriteSetting(L"StyleChestCounter", number(s.style.chestCounter, 2));
        WriteSetting(L"StyleArmsIn", number(s.style.armsIn, 1));
        WriteSetting(L"DriveCapsule", s.driveCapsule ? "1" : "0");
        WriteSetting(L"KeepNativeHead", s.keepNativeHead ? "1" : "0");
        WriteSetting(L"FootRaycasts", s.footRays ? "1" : "0");
        WriteSetting(L"GroundAdapt", number(s.ground, 2));
        WriteSetting(L"BlendSeconds", number(s.blendSeconds, 2));
        g_saved = "Saved.";
    }
    if (!g_saved.empty()) {
        g_gui.sameLine(0, -1);
        Line(g_saved);
    }
    g_gui.separatorText("Set in the INI, applied at launch");
    Line(std::format("UseDirectML={}  Adapter={}  AllowCpuFallback={}  CpuThreads={}  Hotkey={}", s.useDirectML ? 1 : 0, s.adapter,
                     s.allowCpu ? 1 : 0, s.cpuThreads, s.hotkey));
}

void RegisterMenu() {
    const HMODULE framework = GetModuleHandleW(L"SKSEMenuFramework");
    if (!framework) {
        SKSE::log::info("SKSE Menu Framework is not loaded: no in-game menu");
        return;
    }
    bool complete = true;
    auto find = [&](auto& target, const char* name) {
        target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(GetProcAddress(framework, name));
        complete = complete && target;
    };
    find(g_gui.addSectionItem, "AddSectionItem");
    find(g_gui.text, "igTextUnformatted");
    find(g_gui.separatorText, "igSeparatorText");
    find(g_gui.checkbox, "igCheckbox");
    find(g_gui.sliderInt, "igSliderInt");
    find(g_gui.sliderFloat, "igSliderFloat");
    find(g_gui.button, "igButton");
    find(g_gui.sameLine, "igSameLine");
    if (!complete) {
        SKSE::log::info("SKSE Menu Framework lacks a function the menu needs: no in-game menu");
        return;
    }
    g_device = AdapterName(g_settings.adapter);
    g_gui.addSectionItem("Immersive Walk/Status", RenderStatus);
    g_gui.addSectionItem("Immersive Walk/Settings", RenderSettings);
    SKSE::log::info("menu registered with SKSE Menu Framework");
}

void OnMessage(SKSE::MessagingInterface::Message* message) {
    using M = SKSE::MessagingInterface;
    if (message->type == M::kPreLoadGame || message->type == M::kPostLoadGame || message->type == M::kNewGame) {
        State& s = g_state;
        std::lock_guard lock(s.mutex);
        s.walker.release("a game was loaded");
        s.walker.reset();
        s.slope.reset();
        s.character = nullptr;
        s.skeleton = nullptr;
        s.controller = nullptr;
        s.haveFrame = s.haveFootPoints = s.wasOwning = s.lastWrote = false;
        s.inertia.active = s.modelInertia.active = false;
        s.pickUp = {};
        s.reach = State::Reach::None;
        s.ownedSince = -1;
    }
    // Skyrim VR has no third person, and its player vtable is laid out differently.
    if (REL::Module::IsVR()) {
        if (message->type == M::kDataLoaded) SKSE::log::info("Skyrim VR has no third-person body to walk: nothing installed");
        return;
    }
    if (message->type == M::kPostLoad) RegisterMenu();
    if (message->type == M::kDataLoaded) {
        static bool installed = false;
        if (!installed) Install();
        installed = true;
    }
}

}  // namespace
}  // namespace iw

SKSEPluginInfo(.Version = {IW_VERSION_MAJOR, IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD}, .Name = "ImmersiveWalk",
               .Author = "cyberquach", .RuntimeCompatibility = SKSE::VersionIndependence::AddressLibrary);

SKSE_PLUGIN_LOAD(const SKSE::LoadInterface* skse) {
    SKSE::Init(skse);
    SKSE::log::init();
    iw::g_directory = std::filesystem::absolute(L"Data\\SKSE\\Plugins\\ImmersiveWalk");
    iw::g_ini = iw::g_directory;
    iw::g_ini += L".ini";
    iw::LoadSettings();
    SKSE::log::info("Immersive Walk {}.{}.{}.{}: enabled={} trigger={} style={:.2f} DirectML={}", IW_VERSION_MAJOR,
                    IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD, iw::g_settings.enabled, iw::g_settings.trigger,
                    iw::g_settings.style.amount, iw::g_settings.useDirectML);
    auto* messages = SKSE::GetMessagingInterface();
    return messages && messages->RegisterListener(iw::OnMessage);
}
