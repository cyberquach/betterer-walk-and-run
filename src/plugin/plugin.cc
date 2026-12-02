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
#include <map>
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
    bool parkourMoves = true;    // climbs and vaults of SkyParkour are generated through its own poses, once seen
    bool sneakLower = true;      // sneaking also lowers the hips afterwards, whatever the sentence gives
    bool bakePrompts = true;     // new sentences are encoded in game, on the CPU
    int bakeThreads = 6;
    bool pickUp = true;          // reach down for things picked up
    float runSpeed = 4.2f;       // metres per second when the game is in run mode
    float sneakPace = 1.0f;      // sneaking speed as a share of walking speed
    float blendSeconds = 0.35f;
    float ground = 1.0f;  // how much of the measured ground the feet and hips follow
    bool useDirectML = true;
    bool allowCpu = false;  // generation is for the GPU; on a CPU it takes a third of a second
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
std::string Narrow(const wchar_t* text) {
    const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string out(size > 0 ? size - 1 : 0, '\0');
    if (size > 1) WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
    return out;
}
std::wstring Widen(const std::string& text) {
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    std::wstring out(size > 0 ? size - 1 : 0, L'\0');
    if (size > 1) MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), size);
    return out;
}
// The sentence each kind of movement is generated under: [Prompts] in the INI.
void LoadPrompts(PromptBank* bank) {
    for (int k = 0; k < kKinds; ++k) {
        const Kind kind = static_cast<Kind>(k);
        wchar_t text[600];
        GetPrivateProfileStringW(L"Prompts", Widen(kindInfo(kind).key).c_str(), L"", text, 600, g_ini.c_str());
        const std::string sentence = tidyPrompt(Narrow(text));
        if (!sentence.empty()) bank->setText(kind, sentence);
    }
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
    s.parkourMoves = ReadInt(L"ParkourMoves", 1) != 0;
    s.pickUp = ReadInt(L"PickUpReach", 1) != 0;
    s.tuning.accelHalflife = ReadFloat(L"SpeedUpHalflife", s.tuning.accelHalflife, 0.05f, 1.5f);
    s.tuning.decelHalflife = ReadFloat(L"SlowDownHalflife", s.tuning.decelHalflife, 0.05f, 1.5f);
    s.tuning.turnHalflife = ReadFloat(L"TurnHalflife", s.tuning.turnHalflife, 0.05f, 1.0f);
    s.tuning.textGuidance = ReadFloat(L"TextGuidance", s.tuning.textGuidance, 0.0f, 8.0f);
    s.tuning.pathGuidance = ReadFloat(L"PathGuidance", s.tuning.pathGuidance, 0.0f, 6.0f);
    s.tuning.poseGuidance = ReadFloat(L"PoseGuidance", s.tuning.poseGuidance, 0.0f, 6.0f);
    s.tuning.keepAhead = ReadFloat(L"KeepAhead", s.tuning.keepAhead, 0.5f, 1.6f);
    s.tuning.runAt = ReadFloat(L"RunSentenceFrom", s.tuning.runAt, 1.5f, 4.0f);
    s.sneakLower = ReadInt(L"SneakLower", 1) != 0;
    s.bakePrompts = ReadInt(L"BakePrompts", 1) != 0;
    s.bakeThreads = std::clamp(ReadInt(L"BakeThreads", s.bakeThreads), 1, 32);
    s.runSpeed = ReadFloat(L"RunSpeed", s.runSpeed, 2.2f, 4.2f);
    s.sneakPace = ReadFloat(L"SneakPace", s.sneakPace, 0.3f, 1.0f);
    s.posture.lean = ReadFloat(L"BackLean", s.posture.lean, 0.0f, 10.0f);
    s.posture.shoulderTurn = ReadFloat(L"ShoulderTurn", s.posture.shoulderTurn, 0.0f, 10.0f);
    s.posture.shoulderTilt = ReadFloat(L"ShoulderTilt", s.posture.shoulderTilt, 0.0f, 5.0f);
    s.posture.slope = ReadFloat(L"SlopeEffort", s.posture.slope, 0.0f, 2.0f);
    s.posture.crouchDepth = ReadFloat(L"SneakDepth", s.posture.crouchDepth, 0.05f, 0.35f);
    s.posture.crouchLean = ReadFloat(L"SneakLean", s.posture.crouchLean, 0.0f, 45.0f);
    s.posture.legsApart = ReadFloat(L"LegsApart", s.posture.legsApart, 0.0f, 0.08f);
    s.posture.runArms = ReadFloat(L"RunArmBend", s.posture.runArms, 0.0f, 1.5f);
    s.posture.sneakArms = ReadFloat(L"SneakArmBend", s.posture.sneakArms, 0.0f, 1.5f);
    s.blendSeconds = ReadFloat(L"BlendSeconds", s.blendSeconds, 0.05f, 1.0f);
    s.ground = ReadFloat(L"GroundAdapt", s.ground, 0.0f, 1.5f);
    s.useDirectML = ReadInt(L"UseDirectML", 1) != 0;
    s.allowCpu = ReadInt(L"AllowCpuFallback", 0) != 0;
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
    bool running = false, sneaking = false, midair = false;
    // Another mod's move (a climb, a vault): recorded the first time, then
    // generated through the record.
    bool parkour = false, parkourOurs = false;
    std::string parkourKey, parkourNote = "none seen yet";
    MoveRecorder recorder;
    int movesPlayed = 0, movesRecorded = 0;
    double parkourSince = 0;
    bool crouchClips = false;  // sneaking, and generated crouched (its sentence is baked) rather than lowered afterwards
    int parkourLedge = 0;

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
    float held = 0;  // 0..1: how far the held bones are at their rest places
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
std::map<std::string, Move> g_moves;  // recorded moves by name; main thread, under the state's lock
PromptBank g_bank;  // the sentences and their embeddings; has its own lock
std::atomic<Baker*> g_baker{nullptr};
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
// anything but standing, walking, running and sneaking stays the game's.
// A climb, vault or step of SkyParkour, and which: the same kind of ledge
// always plays the same animation.
bool Parkour(RE::Actor* actor, std::string* key, int* kind) {
    bool on = false;
    if (!actor->GetGraphVariableBool("SkyParkourOngoing", on) || !on) return false;
    std::int32_t ledge = 0, variant = 0;
    actor->GetGraphVariableInt("SkyParkourLedge", ledge);
    actor->GetGraphVariableInt("SkyParkourGrabVariant", variant);
    *key = std::format("skyparkour_{}_{}", ledge, variant);
    *kind = ledge;
    return true;
}

// `ours`: a SkyParkour move is being generated, so it is no reason to yield.
const char* BodyBusy(RE::Actor* actor, bool ours) {
    auto* state = actor->AsActorState();
    if (actor->IsDead()) return "dead";
    if (actor->IsInKillMove()) return "in a kill move";
    if (actor->IsOnMount()) return "mounted";
    if (actor->IsInRagdollState() || state->GetKnockState() != RE::KNOCK_STATE_ENUM::kNormal) return "knocked down";
    if (state->GetSitSleepState() != RE::SIT_SLEEP_STATE::kNormal || actor->GetOccupiedFurniture()) return "sitting or using furniture";
    if (state->IsSwimming()) return "swimming";
    if (state->IsSneaking() && !g_settings.sneak) return "sneaking (off in the settings)";
    if (state->IsSprinting()) return "sprinting";
    if (state->IsWeaponDrawn()) return "weapon or spell drawn";
    if (actor->IsInCombat()) return "in combat";
    if (actor->IsStaggering()) return "staggering";
    // Other mods' own movement: SkyParkour's climbs, vaults and slides, and
    // Beam Walking Assist's balancing along a beam or fence.
    bool on = false;
    if ((!ours && actor->GetGraphVariableBool("SkyParkourOngoing", on) && on) || (actor->GetGraphVariableBool("SkyParkourSliding", on) && on))
        return "climbing, vaulting or sliding (SkyParkour)";
    static RE::TESGlobal* beam[2] = {nullptr, nullptr};
    static bool looked = false;
    if (!looked) {
        looked = true;
        if (auto* data = RE::TESDataHandler::GetSingleton())
            for (int i = 0; i < 2; ++i) beam[i] = data->LookupForm<RE::TESGlobal>(0x800 + i, "Beam Walk.esp");
    }
    for (auto* global : beam)
        if (global && global->value == 1.0f) return "balancing along a beam (Beam Walking Assist)";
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

// Follows another mod's move from its first frame to its last. The first
// time a move is seen it is the game's, and recorded; after that the body is
// generated through the record. True while it is being generated.
bool FollowParkour(State& s, bool on, const std::string& key, int ledge) {
    if (on && !s.parkour) {
        s.parkour = true;
        s.parkourOurs = false;
        s.parkourSince = s.clock;
        s.parkourKey = key;
        s.parkourLedge = ledge;
        const std::filesystem::path file = g_directory / L"moves" / (key + ".iwm");
        auto found = g_moves.find(key);
        if (found == g_moves.end()) {
            Move move;
            std::string why;
            if (move.load(file, &why)) found = g_moves.emplace(key, std::move(move)).first;
            else if (std::filesystem::exists(file)) SKSE::log::info("move {}: the record could not be read ({})", key, why);
        }
        if (found != g_moves.end()) {
            if (g_settings.parkourMoves && s.haveFrame && s.walker.owning()) {
                s.walker.play(found->second, parkourKind(ledge), s.clock, s.capsule, s.yaw);
                s.parkourOurs = s.walker.moving();
            }
            if (s.parkourOurs) {
                ++s.movesPlayed;
                s.parkourNote = std::format("{} generated through its record ({:.2f} s) as \"{}\"", key, found->second.seconds(), g_bank.text(parkourKind(ledge)));
            } else {
                s.parkourNote = std::format("{} left to the game: {}", key, !g_settings.parkourMoves ? "generating moves is switched off" : "the body was the game's when it began");
            }
        } else if (s.haveFrame) {
            s.recorder.begin(s.clock, s.capsule, s.yaw);
            s.parkourNote = std::format("{} seen for the first time: recording it", key);
        }
        SKSE::log::info("move: {}", s.parkourNote);
    } else if (!on && s.parkour) {
        s.parkour = false;
        if (s.recorder.recording()) {
            Move move;
            const std::filesystem::path file = g_directory / L"moves" / (s.parkourKey + ".iwm");
            if (!s.recorder.finish(&move)) s.parkourNote = std::format("{} could not be recorded (too short, or frames were missed); it will be tried again", s.parkourKey);
            else if (!move.save(file)) s.parkourNote = std::format("{} was recorded but could not be saved to {}", s.parkourKey, file.string());
            else {
                s.parkourNote = std::format("{} recorded ({:.2f} s); it is generated from the next time on", s.parkourKey, move.seconds());
                g_moves[s.parkourKey] = std::move(move);
                ++s.movesRecorded;
            }
            SKSE::log::info("move: {}", s.parkourNote);
        }
        if (s.parkourOurs) {
            s.walker.endMove();
            SKSE::log::info("move: {} over after {:.2f} s{}", s.parkourKey, s.clock - s.parkourSince,
                            s.walker.owning() ? "" : "; the body had been handed back on the way");
        }
        s.parkourOurs = false;
    }
    if (on && s.parkour && key != s.parkourKey && s.recorder.recording()) {
        // It turned into another move on the way: not a record of either.
        s.recorder.cancel();
        s.parkourNote = std::format("{} changed into {} while recording; neither is kept", s.parkourKey, key);
        SKSE::log::info("move: {}", s.parkourNote);
    }
    // The record ran out before the move did, or the body was lost: the
    // rest is the game's.
    if (s.parkourOurs && !(s.walker.owning() && s.walker.moving())) {
        s.parkourOurs = false;
        SKSE::log::info("move: {} went on after its record ended, or the body was lost; the rest is the game's", s.parkourKey);
    }
    return s.parkourOurs;
}

void OnPlayerUpdate(RE::PlayerCharacter* player, float delta) {
    g_originalPlayerUpdate(player, delta);
    if (!player) return;
    bool parkourOurs = false;
    {
        std::string key;
        int ledge = 0;
        const bool on = Parkour(player, &key, &ledge);
        std::lock_guard lock(g_state.mutex);
        parkourOurs = FollowParkour(g_state, on, key, ledge);
    }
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
    else if (const char* busy = BodyBusy(player, parkourOurs)) why = busy;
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
    bool running = false, sneaking = false;
    const bool midair = player->IsInMidair();
    if (!why) {
        auto* state = player->AsActorState();
        sneaking = state->IsSneaking();
        running = g_settings.trigger != kWalkToggle && (player->IsMoving() ? state->IsRunning() : controls->data.running);
    }
    // Jumps and falls are the game's. A moment off the ground, as running
    // down a hill has all the time, is not one.
    static std::uint64_t leftGround = 0;
    if (!midair) leftGround = 0;
    else if (!leftGround) leftGround = GetTickCount64();
    if (!why && midair && GetTickCount64() - leftGround > 250 && !parkourOurs) why = "in the air";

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
    // Speeds: running when the game would run. A walk is slower up or down a
    // slope; a run is not.
    const bool fast = s.running && !s.sneaking;
    Tuning tuning = g_settings.tuning;
    if (fast) {
        tuning.forwardSpeed = g_settings.runSpeed;
        tuning.backSpeed = g_settings.runSpeed * 0.6f;
        tuning.strafeSpeed = g_settings.runSpeed * 0.75f;
    }
    const float pace = (fast ? 1.0f : slopePace(s.posture.slope(), g_settings.posture.slope)) * (s.sneaking ? g_settings.sneakPace : 1.0f);
    tuning.forwardSpeed *= pace;
    tuning.backSpeed *= pace;
    tuning.strafeSpeed *= pace;
    s.walker.tuning = tuning;
    // Sneaking is asked of the model by its sentences. Until those are
    // baked the walk is generated upright and lowered afterwards.
    input.crouched = s.sneaking;
    // The sentences alone crouch by fits and starts, so by default the hips are lowered as well.
    s.crouchClips = s.sneaking && !g_settings.sneakLower && g_bank.state(Kind::Sneak) == PromptBank::State::Ready;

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
        // In another mod's move the capsule is moved by that mod: the body
        // goes with it, and keeps the place the record gives it.
        const bool moving = s.parkourOurs && s.walker.moving();
        if (moving) s.walker.followMove(s.clock, s.capsule, s.yaw);
        const float reach = moving ? 1.2f : 0.3f;
        const Vec2 off = s.walker.sample(s.clock).rootXZ() - s.capsule;
        s.bodyOff = off.length();
        if (s.bodyOff > reach) {
            s.walker.shift(off * (-(s.bodyOff - reach) / s.bodyOff));
            ++s.leashed;
        }
    }
    s.walker.update(s.clock);
    if (was && !s.walker.owning()) LogRelease(s);
    if (!was && s.walker.owning())
        SKSE::log::info("body taken over: first generation {} frames, model answered in {:.0f} ms", s.walker.stats().frames,
                        s.walker.stats().latency * 1000);
    Request request;
    if (worker && s.walker.makeRequest(s.clock, &request)) worker->submit(request);

    std::uint64_t due = g_nextReport.load();
    if (worker && tick > due && g_nextReport.compare_exchange_strong(due, tick + 20000)) {
        const auto& w = s.walker.stats();
        SKSE::log::info("moving: {}{}{}; asked of the model {:.2f} m/s, generated {:.2f} m/s", s.running ? "running" : "walking",
                        s.sneaking ? ", sneaking" : "", input.always ? ", generated standing too" : "", w.asked, w.generated);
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
        for (int j : {kNeck, kHead})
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

// The bones the body hangs from sit where they do at rest while it is
// generated, eased there and back with the hand-over.
void WriteHeld(const State& s, const Xform* native, RE::hkQsTransform* track, int count) {
    for (int b = 0; b < s.rig.count && b < count; ++b) {
        if (!s.rig.held(b)) continue;
        const Vec3 at = lerp(native[b].pos, s.rig.restPos[b], s.held);
        if (!at.finite()) continue;
        alignas(16) float p[4];
        _mm_store_ps(p, track[b].translation.quad);
        track[b].translation.quad = _mm_setr_ps(at.x, at.y, at.z, p[3]);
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
    if (s.walker.moving()) {
        // A climb or a vault is shown as generated: no gait to style, and
        // no ground under the feet to stand them on.
        s.stylist.reset();
        s.posture.reset();
        s.feet.reset();
        s.haveFootPoints = false;
        return raw;
    }
    const Vec2 velocity = s.walker.velocity(now);
    Pose styled = s.stylist.apply(raw, velocity, dt, g_settings.style);
    PostureInput carry;
    carry.velocity = velocity;
    carry.crouch = s.sneaking && !s.crouchClips;
    carry.crouched = s.crouchClips;
    // The slope as the body meets it: along the way it is going.
    if (const float speed = velocity.length(); speed > 0.05f)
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
    return s.feet.apply(styled, heights, dt, g_settings.ground, s.height);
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
    if (!owning && !s.wasOwning && !s.inertia.active && s.walker.state() == Walker::State::Native && !s.modeOn && !s.recorder.recording()) return;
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
        if (s.lastWrote) {
            WritePose(s, {s.lastOut, s.lastOutRoot}, track, count);
            WriteHeld(s, native.data(), track, count);
        }
        return;
    }
    const float since = static_cast<float>(now - s.lastOutTime);
    const bool continuous = since > 1e-4f && since < 0.12f;
    const float dt = continuous ? since : 1.0f / 60;
    const Channels nativeChannels = Collect(s.rig, native.data());

    if (!owning) {
        // History for a first request: the game's pose in the metric space.
        Pose pose;
        if (toModel(s.rig, native.data(), &pose)) {
            const Quat fromActor = Quat::rotY(s.yaw);
            pose.root = fromActor.rotate(pose.root) + Vec3{s.capsule.x, 0, s.capsule.z};
            for (int j = 0; j < kJoints; ++j) pose.rot[j] = fromActor * pose.rot[j];
            s.walker.observeNative(now, pose);
            s.recorder.add(now, pose, s.capsule, s.yaw);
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
    if (!s.lastWrote) {  // plain game animation: nothing to write
        s.held = 0;
        return;
    }
    const float held = generated ? 1.0f : 0.0f;
    s.held = continuous ? held + (s.held - held) * decay(dt, g_settings.blendSeconds * 0.25f) : held;
    WritePose(s, shown, track, count);
    WriteHeld(s, native.data(), track, count);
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
    if (!s.walker.owning()) return native;  // the game's body moves as the game moves it
    if (s.walker.moving()) return native;   // so does a climb or a vault: the mod that plays it moves the capsule
    Vec2 drive = s.walker.velocity(s.clock) + (s.walker.sample(s.clock).rootXZ() - s.capsule) * 4.0f;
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

void Deliver(const Request& request, const float* motions) {
    State& s = g_state;
    std::lock_guard lock(s.mutex);
    if (motions)
        s.walker.deliver(request, motions, s.clock);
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
    options.directory = g_directory;
    options.library = g_directory / L"onnxruntime.dll";
    options.gpu = g_settings.useDirectML;
    options.allowCpu = g_settings.allowCpu;
    options.adapter = g_settings.adapter;
    options.cpuThreads = g_settings.cpuThreads;
    // The sentences first: the worker reads their embeddings from its first run.
    g_bank.setDirectories(g_directory / L"prompts", g_directory / L"prompt_cache");
    LoadPrompts(&g_bank);
    int ready = 0;
    for (int k = 0; k < kKinds; ++k) ready += g_bank.state(static_cast<Kind>(k)) == PromptBank::State::Ready;
    SKSE::log::info("sentences: {} of {} kinds of movement have their own embedding; {} wait to be baked", ready, kKinds, g_bank.pendingCount());
    auto log = [](const std::string& text) { SKSE::log::info("{}", text); };
    g_worker = new Worker(options, &g_bank, Deliver, log);
    SKSE::log::info("loading ARDY from {}", g_directory.string());
    if (g_settings.bakePrompts) {
        Baker::Options baking;
        baking.model = g_directory / L"text_encoder" / L"llm2vec.onnx";
        baking.tokenizer = g_directory / L"text_encoder" / L"tokenizer.bin";
        baking.library = options.library;
        baking.cpuThreads = g_settings.bakeThreads;
        auto* baker = new Baker(baking, &g_bank, log);
        g_baker = baker;
        baker->wake();
    }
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
    bool (*inputText)(const char*, char*, size_t, int, void*, void*) = nullptr;  // optional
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
    return trigger == kHotkey ? "the hotkey: standing, walking, running" : trigger == kAlways ? "always outside combat: standing, walking, running" : "the game's walk mode (Caps Lock by default)";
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
        Line("Loading ARDY...");
        Line("Asked for: " + g_device);
    } else {
        Line(worker->usesGpu() ? "GPU (DirectML): " + g_device
                               : std::string("CPU, ") + std::to_string(g_settings.cpuThreads) + " threads (slow: a third of a second a generation). " +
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
    Line(std::format("Sentence: {} - \"{}\"", kindInfo(w.kind).label, g_bank.text(w.kind)));
    {
        const auto state = g_bank.state(w.kind);
        Line(state == PromptBank::State::Ready      ? "Its embedding is baked."
             : state == PromptBank::State::Missing ? "No embedding for it or anything like it: generated without a sentence."
             : state == PromptBank::State::Waiting ? "Waiting to be baked; generated under the sentence before it until then."
                                                   : "Not baked: generated under the nearest sentence that is (walking's or standing's).");
        auto* baker = g_baker.load();
        Line(!g_settings.bakePrompts ? "Baking in game: off (BakePrompts=0)"
             : !baker                ? "Baking in game: not started"
                                     : std::format("Baking in game (CPU, {} threads): {}; {} baked this session, the last in {:.1f} s; {} waiting",
                                                   g_settings.bakeThreads, baker->status(), baker->baked(), baker->lastSeconds(), g_bank.pendingCount()));
    }
    Line(std::format("Input: strafe {:+.2f}, forward {:+.2f}; speed asked {:.2f} m/s, generated {:.2f} m/s", s.move.x, s.move.z,
                     w.asked, w.generated));
    Line(std::format("Generation: {} frames taken, {} values fixed, {:.2f} s left; requested {:.0f} ms ahead; model answers in {:.0f} ms",
                     w.frames, w.constraints, w.remaining, w.lead * 1000, w.latency * 1000));
    Line(std::format("Generations {} ({} unusable, {} late); takeovers {}, hand-backs {}; frames written {}", w.generations,
                     w.rejected, w.late, w.takeovers, s.releases, s.written));
    Line(std::format("Turning {:+.0f} degrees/s", w.turnRate * 180 / kPi));
    Line(std::format("Generated hips {:.2f} m from the capsule; pulled back {} times", s.bodyOff, s.leashed));
    Line(std::format("Pace: {}{}; pick-ups reached for {}{}", s.running && !s.sneaking ? "running" : "walking", s.sneaking ? ", sneaking" : "",
                     s.reaches, s.reach != State::Reach::None ? " (reaching now)" : ""));

    g_gui.separatorText("Styling and ground");
    Line(std::format("Style {:.2f}: pelvis drop {:+.1f} degrees, turn {:+.1f} degrees, ankles {:.0f} cm apart; knees {:.0f}..{:.0f} degrees",
                     g_settings.style.amount, s.stylist.lastDrop(), s.stylist.lastTurn(), s.stylist.ankleGap() * 100, s.kneeLow,
                     s.kneeHigh));
    Line(std::format("Moves of other mods: {}; {} recorded and {} generated this session", s.parkourNote, s.movesRecorded, s.movesPlayed));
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
    Line("Sprinting, jumping, falling, swimming and combat stay the game's own animation.");

    g_gui.separatorText("Speed");
    g_gui.sliderFloat("Forward speed (m/s)", &s.tuning.forwardSpeed, 0.5f, 2.2f, "%.2f", 0);
    g_gui.sliderFloat("Backward speed (m/s)", &s.tuning.backSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Sideways speed (m/s)", &s.tuning.strafeSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Running speed (m/s; hotkey and always triggers)", &s.runSpeed, 2.2f, 4.2f, "%.2f", 0);
    g_gui.sliderFloat("Speeding up (half-life, s)", &s.tuning.accelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Slowing down (half-life, s)", &s.tuning.decelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Turning the way of travel (half-life, s)", &s.tuning.turnHalflife, 0.05f, 1.0f, "%.2f", 0);

    g_gui.separatorText("Generation");
    g_gui.sliderFloat("How strongly the sentence pulls (ARDY 3.5)", &s.tuning.textGuidance, 0.0f, 8.0f, "%.1f", 0);
    g_gui.sliderFloat("How strongly the path pulls (ARDY 1.5)", &s.tuning.pathGuidance, 0.0f, 6.0f, "%.1f", 0);
    g_gui.sliderFloat("How strongly a climb's or a reach's poses pull", &s.tuning.poseGuidance, 0.0f, 6.0f, "%.1f", 0);
    g_gui.sliderFloat("Generate again with this much left (s, of 2)", &s.tuning.keepAhead, 0.5f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Running sentences from this speed (m/s)", &s.tuning.runAt, 1.5f, 4.0f, "%.1f", 0);
    Line("The sentences themselves are on the Prompts page.");

    g_gui.separatorText("Sneaking, pick-ups, standing");
    g_gui.checkbox("Also while sneaking", &s.sneak);
    g_gui.checkbox("Generate SkyParkour's climbs and vaults through its own poses (each is recorded the first time)", &s.parkourMoves);
    g_gui.checkbox("Sneaking lowers the hips as well (off: the crouch is the sneak sentences' alone)", &s.sneakLower);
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
    g_gui.sliderFloat("Legs kept apart: each foot out from the midline (m)", &s.posture.legsApart, 0.0f, 0.08f, "%.3f", 0);
    g_gui.sliderFloat("Running: how bent the arms are (1 the model's, 0 straight)", &s.posture.runArms, 0.0f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Sneaking: how bent the arms are (1 the model's, 0 straight)", &s.posture.sneakArms, 0.0f, 1.5f, "%.2f", 0);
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
        WriteSetting(L"ParkourMoves", s.parkourMoves ? "1" : "0");
        WriteSetting(L"SneakLower", s.sneakLower ? "1" : "0");
        WriteSetting(L"SneakPace", number(s.sneakPace, 2));
        WriteSetting(L"PickUpReach", s.pickUp ? "1" : "0");
        WriteSetting(L"SpeedUpHalflife", number(s.tuning.accelHalflife, 2));
        WriteSetting(L"SlowDownHalflife", number(s.tuning.decelHalflife, 2));
        WriteSetting(L"TurnHalflife", number(s.tuning.turnHalflife, 2));
        WriteSetting(L"TextGuidance", number(s.tuning.textGuidance, 1));
        WriteSetting(L"PathGuidance", number(s.tuning.pathGuidance, 1));
        WriteSetting(L"PoseGuidance", number(s.tuning.poseGuidance, 1));
        WriteSetting(L"KeepAhead", number(s.tuning.keepAhead, 2));
        WriteSetting(L"RunSentenceFrom", number(s.tuning.runAt, 1));
        WriteSetting(L"BackLean", number(s.posture.lean, 1));
        WriteSetting(L"ShoulderTurn", number(s.posture.shoulderTurn, 1));
        WriteSetting(L"ShoulderTilt", number(s.posture.shoulderTilt, 1));
        WriteSetting(L"SlopeEffort", number(s.posture.slope, 2));
        WriteSetting(L"LegsApart", number(s.posture.legsApart, 3));
        WriteSetting(L"RunArmBend", number(s.posture.runArms, 2));
        WriteSetting(L"SneakArmBend", number(s.posture.sneakArms, 2));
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
    Line(std::format("UseDirectML={}  Adapter={}  AllowCpuFallback={}  CpuThreads={}  BakePrompts={}  BakeThreads={}  Hotkey={}",
                     s.useDirectML ? 1 : 0, s.adapter, s.allowCpu ? 1 : 0, s.cpuThreads, s.bakePrompts ? 1 : 0, s.bakeThreads, s.hotkey));
}

// One sentence for every kind of movement. A sentence that is changed is
// encoded on the CPU, in the background, and used from then on.
void __stdcall RenderPrompts() {
    static std::array<std::array<char, 512>, kKinds> edits{};
    static bool filled = false;
    static std::string note;
    auto fill = [&] {
        for (int k = 0; k < kKinds; ++k) {
            const std::string text = g_bank.text(static_cast<Kind>(k));
            std::snprintf(edits[k].data(), edits[k].size(), "%s", text.c_str());
        }
        filled = true;
    };
    if (!filled) fill();
    auto* baker = g_baker.load();
    const bool canBake = baker && baker->available();
    Line("Every kind of movement is generated under a sentence. Describe a person and what they do,");
    Line("as in \"a person walks forward with a relaxed, graceful stride\".");
    Line(!g_settings.bakePrompts ? "Baking in game is off (BakePrompts=0): a changed sentence is used once tools/bake_prompts.py has baked it."
         : canBake               ? std::format("Text encoder (CPU, {} threads): {}; {} waiting", g_settings.bakeThreads, baker->status(), g_bank.pendingCount())
         : baker                 ? std::format("Text encoder: {}", baker->status())
                                 : std::string("Text encoder: starts with the model"));
    if (!g_gui.inputText) Line("This version of SKSE Menu Framework has no text box: edit [Prompts] in ImmersiveWalk.ini instead.");
    const char* section = "";
    for (int k = 0; k < kKinds; ++k) {
        const Kind kind = static_cast<Kind>(k);
        const char* now = k >= static_cast<int>(Kind::ParkourFailed) ? "SkyParkour" : k >= static_cast<int>(Kind::PickUp) ? "Picking things up"
                          : k >= static_cast<int>(Kind::SneakStand) ? "Sneaking" : k >= static_cast<int>(Kind::Run) ? "Running" : "Standing and walking";
        if (std::strcmp(now, section) != 0) g_gui.separatorText(section = now);
        const auto state = g_bank.state(kind);
        const bool changed = g_bank.text(kind) != tidyPrompt(edits[k].data());
        const char* mark = changed ? "edited" : state == PromptBank::State::Ready ? "baked" : state == PromptBank::State::Waiting ? "waiting to be baked"
                           : state == PromptBank::State::Fallback ? "not baked: borrows walking's or standing's" : "no embedding";
        if (g_gui.inputText) g_gui.inputText(std::format("{}##iw{}", kindInfo(kind).label, k).c_str(), edits[k].data(), edits[k].size(), 0, nullptr, nullptr);
        else Line(std::format("{}: {}", kindInfo(kind).label, edits[k].data()));
        g_gui.sameLine(0, -1);
        Line(std::format("[{}]", mark));
    }
    g_gui.separatorText("Apply");
    if (g_gui.button("Use these sentences", {})) {
        int changed = 0;
        for (int k = 0; k < kKinds; ++k) {
            const Kind kind = static_cast<Kind>(k);
            const std::string text = tidyPrompt(edits[k].data());
            if (text.empty() || text == g_bank.text(kind)) continue;
            g_bank.setText(kind, text);
            ++changed;
        }
        if (baker) baker->wake();
        fill();
        note = std::format("{} changed; {} to bake{}", changed, g_bank.pendingCount(), canBake ? " (in the background, some seconds each)" : "");
    }
    g_gui.sameLine(0, -1);
    if (g_gui.button("Save to ImmersiveWalk.ini##prompts", {})) {
        for (int k = 0; k < kKinds; ++k) {
            const Kind kind = static_cast<Kind>(k);
            WritePrivateProfileStringW(L"Prompts", Widen(kindInfo(kind).key).c_str(), Widen(g_bank.text(kind)).c_str(), g_ini.c_str());
        }
        note = "Saved the sentences in use.";
    }
    g_gui.sameLine(0, -1);
    if (g_gui.button("Back to the mod's own sentences", {})) {
        for (int k = 0; k < kKinds; ++k) g_bank.setText(static_cast<Kind>(k), kindInfo(static_cast<Kind>(k)).prompt);
        if (baker) baker->wake();
        fill();
        note = "The mod's own sentences are in use.";
    }
    if (!note.empty()) Line(note);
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
    g_gui.inputText = reinterpret_cast<decltype(g_gui.inputText)>(GetProcAddress(framework, "igInputText"));
    g_device = AdapterName(g_settings.adapter);
    g_gui.addSectionItem("Immersive Walk/Status", RenderStatus);
    g_gui.addSectionItem("Immersive Walk/Settings", RenderSettings);
    g_gui.addSectionItem("Immersive Walk/Prompts", RenderPrompts);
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
