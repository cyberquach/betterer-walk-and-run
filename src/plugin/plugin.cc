// SKSE layer of Betterer Walk and Run: while walk mode is on for the player in third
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
#include <cctype>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

#include "iw/controller.h"
#include "iw/ground.h"
#include "iw/posture.h"
#include "iw/retarget.h"
#include "iw/worker.h"

using namespace std::literals;

namespace iw {
namespace {

// ---------------------------------------------------------------- settings
struct Settings {
    bool enabled = true;
    bool walkOnly = false;  // only while the game's walk mode is on; otherwise always outside combat
    bool vanillaIdle = true;  // standing still goes back to the game's idles (its own, or OAR's)
    // Where Open Animation Replacer plays a stairs or slope animation, the
    // walk is generated into it and the body left to it while it lasts.
    bool oarGround = true;
    std::vector<std::string> oarWords{"stair", "slope"};  // INI only: what names such an animation, lower case
    std::uint32_t hotkey = 0x43;  // DIK_F9
    bool driveCapsule = true;
    bool keepNativeHead = false;
    bool footRays = true;
    bool sneak = true;           // also generated while sneaking
    bool sneakLower = true;      // sneaking also lowers the hips afterwards, whatever the sentence gives
    bool quietFootIk = true;     // the game's own foot placement is off while the body is generated
    bool bakePrompts = true;     // new sentences are encoded in game, on the CPU
    int bakeThreads = 6;
    float runSpeed = 4.2f;       // metres per second when the game is in run mode
    float sneakSpeed = 1.3f;     // metres per second sneaking in walk mode
    float sneakRunSpeed = 2.6f;  // metres per second sneaking in run mode
    float blendSeconds = 0.35f;
    float ground = 1.0f;  // how much of the measured ground the feet and hips follow
    bool useDirectML = true;
    bool allowCpu = false;  // generation is for the GPU; on a CPU it takes a third of a second
    int adapter = 0;
    bool ownDevice = true;  // INI only: a graphics device of the model's own, not the one graphics mods share
    int cpuThreads = 4;
    Tuning tuning;
    PostureTuning posture;
} g_settings;
std::atomic<bool> g_rawKeys[4];  // forward, back, left, right
std::atomic<float> g_rawStickX{0}, g_rawStickY{0};
std::atomic<bool> g_steady{false};  // the game has been playing for a while with no loading screen
std::atomic<bool> g_hotkeyCapture{false};  // the menu is waiting for the key that is to be the hotkey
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
    s.vanillaIdle = ReadInt(L"UseVanillaIdle", s.vanillaIdle ? 1 : 0) != 0;
    s.oarGround = ReadInt(L"OarStairsAndSlopes", s.oarGround ? 1 : 0) != 0;
    {
        wchar_t text[400];
        GetPrivateProfileStringW(L"General", L"OarStairsAndSlopesWords", L"", text, 400, g_ini.c_str());
        std::vector<std::string> words;
        std::string word;
        for (char c : Narrow(text) + ",") {
            if (c != ',') {
                if (c != ' ' || !word.empty()) word += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                continue;
            }
            while (!word.empty() && word.back() == ' ') word.pop_back();
            if (!word.empty()) words.push_back(word);
            word.clear();
        }
        if (!words.empty()) s.oarWords = words;
    }
    s.walkOnly = ReadInt(L"OnlyWalkMode", s.walkOnly ? 1 : 0) != 0;
    s.hotkey = static_cast<std::uint32_t>(ReadInt(L"Hotkey", static_cast<int>(s.hotkey)));
    s.driveCapsule = ReadInt(L"DriveCapsule", 1) != 0;
    s.tuning.faceTravel = ReadInt(L"FaceTravel", 1) != 0;
    s.tuning.turnFirst = ReadInt(L"TurnOnTheSpot", s.tuning.turnFirst ? 1 : 0) != 0;
    s.keepNativeHead = ReadInt(L"KeepNativeHead", 0) != 0;
    s.footRays = ReadInt(L"FootRaycasts", 1) != 0;
    s.quietFootIk = ReadInt(L"GameFootIkOff", 1) != 0;
    s.sneak = ReadInt(L"Sneaking", 1) != 0;
    s.tuning.accelHalflife = ReadFloat(L"SpeedUpHalflife", s.tuning.accelHalflife, 0.05f, 1.5f);
    s.tuning.decelHalflife = ReadFloat(L"SlowDownHalflife", s.tuning.decelHalflife, 0.05f, 1.5f);
    s.tuning.turnHalflife = ReadFloat(L"TurnHalflife", s.tuning.turnHalflife, 0.05f, 1.0f);
    s.tuning.textGuidance = ReadFloat(L"TextGuidance", s.tuning.textGuidance, 0.0f, 8.0f);
    s.tuning.pathGuidance = ReadFloat(L"PathGuidance", s.tuning.pathGuidance, 0.0f, 6.0f);
    s.tuning.keepAhead = ReadFloat(L"KeepAhead", s.tuning.keepAhead, 0.5f, 1.6f);
    s.tuning.stairsAt = ReadFloat(L"StairsFrom", s.tuning.stairsAt, 0.0f, 1.0f);
    s.tuning.anchorSeconds = ReadFloat(L"HoldSeconds", s.tuning.anchorSeconds, 0.0f, 4.0f);
    s.tuning.anchorEvery = ReadFloat(L"HoldEvery", s.tuning.anchorEvery, 0.0f, 60.0f);
    s.tuning.anchorGuidance = ReadFloat(L"HoldGuidance", s.tuning.anchorGuidance, 0.0f, 6.0f);
    s.tuning.runAt = ReadFloat(L"RunSentenceFrom", s.tuning.runAt, 1.5f, 4.0f);
    s.sneakLower = ReadInt(L"SneakLower", 1) != 0;
    s.bakePrompts = ReadInt(L"BakePrompts", 1) != 0;
    s.bakeThreads = std::clamp(ReadInt(L"BakeThreads", s.bakeThreads), 1, 32);
    s.runSpeed = ReadFloat(L"RunSpeed", s.runSpeed, 2.2f, 4.2f);
    s.sneakSpeed = ReadFloat(L"SneakSpeed", s.sneakSpeed, 0.4f, 2.0f);
    s.sneakRunSpeed = ReadFloat(L"SneakRunSpeed", s.sneakRunSpeed, 1.0f, 4.2f);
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
    s.ownDevice = ReadInt(L"IndependentGpuDevice", 1) != 0;
    s.cpuThreads = std::clamp(ReadInt(L"CpuThreads", s.cpuThreads), 1, 16);
    s.tuning.forwardSpeed = ReadFloat(L"ForwardSpeed", s.tuning.forwardSpeed, 0.5f, 2.2f);
    s.tuning.backSpeed = ReadFloat(L"BackSpeed", s.tuning.backSpeed, 0.3f, 1.6f);
    s.tuning.strafeSpeed = ReadFloat(L"StrafeSpeed", s.tuning.strafeSpeed, 0.3f, 1.6f);
    s.tuning.standSeconds = ReadFloat(L"StandSeconds", s.tuning.standSeconds, 0.0f, 30.0f);
    s.tuning.idleInto = ReadInt(L"StopIntoIdle", s.tuning.idleInto ? 1 : 0) != 0;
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
    bool steered = false;  // the way to go is the keys' against the camera, not the actor's own facing
    float steerYaw = 0;    // model heading of that way
    bool crouchClips = false;  // sneaking, and generated crouched (its sentence is baked) rather than lowered afterwards

    // Open Animation Replacer's stairs or slope animation in the graph:
    // when it was last seen there, and since when without a break.
    double oarSeen = -1e9, oarFrom = -1;
    bool oarYield = false;
    std::string oarName;  // the one last seen, for the status page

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

bool StateLockFree() {
    if (!g_state.mutex.try_lock()) return false;
    g_state.mutex.unlock();
    return true;
}

std::atomic<Worker*> g_worker{nullptr};
PromptBank g_bank;  // the sentences and their embeddings; has its own lock
AnchorBank g_anchors;  // each kind of movement's own clip, made by the worker; has its own lock
std::atomic<Baker*> g_baker{nullptr};
bool g_smallEncoder = false;  // which text encoder the baker runs: set once, before it starts
std::atomic<std::uint64_t> g_nextReport{0};
std::string g_device = "not started";

// ------------------------------------------------------------ engine access
using Generate = void (*)(RE::hkbGenerator*, const RE::hkbContext*, const void*, RE::hkbGeneratorOutput*, float);
using Update = void (*)(RE::hkbBehaviorGraph*, const RE::hkbContext*, float);
using SetVelocity = void (*)(RE::bhkCharacterController*, const RE::hkVector4&);
using PlayerUpdate = void (*)(RE::PlayerCharacter*, float);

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

// The game's own foot placement runs after the graph, on whatever pose came
// out of it, and by the foot timing of the animation the graph is playing
// underneath: on a generated pose it pins feet that are stepping and
// stretches the legs after them. This turns it down for this evaluation, to
// `share` of what the graph asked for.
void QuietFootIk(RE::hkbGeneratorOutput* output, float share) {
    if (!output || !output->tracks) return;
    auto* tracks = output->tracks;
    const auto& master = tracks->masterHeader;
    using Header = RE::hkbGeneratorOutput::TrackHeader;
    const int index = static_cast<int>(RE::hkbGeneratorOutput::StandardTracks::kFootIkControls);
    const int headerBytes = static_cast<int>(sizeof(master)) + master.numTracks * static_cast<int>(sizeof(Header));
    if (master.numTracks <= index || master.numTracks > 25 || master.numBytes < headerBytes) return;
    auto* headers = reinterpret_cast<Header*>(reinterpret_cast<std::byte*>(tracks) + sizeof(master));
    Header& t = headers[index];
    if (std::isfinite(t.onFraction) && t.onFraction > 0) t.onFraction *= std::clamp(share, 0.0f, 1.0f);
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

// ------------------------------------------------- Open Animation Replacer
// Its API for other plugins (OpenAnimationReplacerAPI-Animations.h there):
// which replacement animation a clip of the graph is playing. A stairs or
// slope animation is known by its name: its file's, its mod's or its submod's.
namespace oar {
struct ReplacementAnimationInfo {
    RE::BSString animationPath, projectName, variantFilename, subModName, modName;
};
class Animations {
public:
    virtual ReplacementAnimationInfo GetCurrentReplacementAnimationInfo(RE::hkbClipGenerator* clip) noexcept = 0;
    virtual void ClearConditionStateData(RE::hkbClipGenerator* clip) noexcept = 0;
    virtual void ClearConditionStateData(RE::TESObjectREFR* reference) noexcept = 0;
};
using Request = Animations* (*)(std::uint8_t version, const char* plugin, REL::Version pluginVersion);
}  // namespace oar
std::atomic<oar::Animations*> g_oar{nullptr};

void FindOar() {
    const HMODULE module = GetModuleHandleW(L"OpenAnimationReplacer.dll");
    const auto request = module ? reinterpret_cast<oar::Request>(GetProcAddress(module, "RequestPluginAPI_Animations")) : nullptr;
    if (request) g_oar = request(0, "BettererWalkAndRun", REL::Version{IW_VERSION_MAJOR, IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD});
    SKSE::log::info("Open Animation Replacer: {}", g_oar.load() ? "found; its stairs and slope animations can be handed to"
                                                                : module ? "loaded, but without the API to ask it what it plays" : "not loaded");
}

// Whether any clip active in the graph is a replacement of OAR's that is
// named for stairs or slopes; `name` is then what it is called. Clips are
// asked about when their binding changes, which is how OAR gives a clip
// another animation, and twice a second besides.
bool OarGroundClip(const RE::hkbBehaviorGraph& graph, std::string* name) {
    auto* api = g_oar.load();
    const auto* nodes = graph.activeNodes;
    if (!api || !nodes || !nodes->data() || nodes->size() <= 0 || nodes->size() > 4096) return false;
    struct Known {
        std::uint16_t binding = 0;
        std::uint64_t asked = 0;
        std::string name;  // empty: not one of them
    };
    static std::mutex mutex;
    static std::map<const RE::hkbNode*, Known> known;
    static const std::uintptr_t clipVtable = REL::Relocation<std::uintptr_t>{RE::VTABLE_hkbClipGenerator[0]}.address();
    std::lock_guard lock(mutex);
    if (known.size() > 512) known.clear();
    const std::uint64_t tick = GetTickCount64();
    for (int i = 0; i < nodes->size(); ++i) {
        RE::hkbNode* node = (*nodes)[i].nodeClone;
        if (!node || *reinterpret_cast<const std::uintptr_t*>(node) != clipVtable) continue;
        auto* clip = static_cast<RE::hkbClipGenerator*>(node);
        auto [it, fresh] = known.try_emplace(node);
        if (fresh || it->second.binding != clip->animationBindingIndex || tick - it->second.asked > 500) {
            it->second = {clip->animationBindingIndex, tick, {}};
            const oar::ReplacementAnimationInfo info = api->GetCurrentReplacementAnimationInfo(clip);
            std::string text;
            for (const RE::BSString* part : {&info.modName, &info.subModName, &info.animationPath, &info.variantFilename})
                if (part->c_str() && !part->empty()) text += std::string(part->c_str()) + '\n';
            for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            for (const std::string& word : g_settings.oarWords)
                if (text.find(word) != std::string::npos) {
                    it->second.name = std::format("{} / {}", info.modName.c_str() ? info.modName.c_str() : "", info.subModName.c_str() ? info.subModName.c_str() : "");
                    break;
                }
        }
        if (!it->second.name.empty()) {
            *name = it->second.name;
            return true;
        }
    }
    return false;
}

// Why the body belongs to the game right now, or null when it is free:
// anything but standing, walking, running and sneaking stays the game's.
const char* BodyBusy(RE::Actor* actor) {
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
    // Other mods' own movement is theirs: SkyParkour's climbs, vaults and slides, and
    // Beam Walking Assist's balancing along a beam or fence.
    bool on = false;
    if ((actor->GetGraphVariableBool("SkyParkourOngoing", on) && on) || (actor->GetGraphVariableBool("SkyParkourSliding", on) && on))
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

// ---------------------------------------------------------------- watchdog
// When the game's main thread stops coming round, what it is doing is
// written to the log: which of this mod's hooks it is in, if any, and its
// call stack by module, so a freeze names whose code it is in.
std::atomic<std::uint64_t> g_beat{0};
std::atomic<DWORD> g_mainThread{0};
std::atomic<const char*> g_stage{"outside this mod"};

struct Stage {
    const char* before = nullptr;
    bool mine;
    explicit Stage(const char* name) : mine(GetCurrentThreadId() == g_mainThread.load()) {
        if (mine) before = g_stage.exchange(name);
    }
    ~Stage() {
        if (mine) g_stage = before;
    }
};

int CaptureStack(HANDLE thread, DWORD64* frames, int most) {
    if (SuspendThread(thread) == static_cast<DWORD>(-1)) return 0;
    CONTEXT context{};
    context.ContextFlags = CONTEXT_FULL;
    int count = 0;
    if (GetThreadContext(thread, &context)) {
        while (count < most && context.Rip) {
            frames[count++] = context.Rip;
            DWORD64 base = 0;
            if (auto* function = RtlLookupFunctionEntry(context.Rip, &base, nullptr)) {
                void* data = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, context.Rip, function, &context, &data, &establisher, nullptr);
            } else {
                MEMORY_BASIC_INFORMATION info{};
                if (!VirtualQuery(reinterpret_cast<void*>(context.Rsp), &info, sizeof(info)) || info.State != MEM_COMMIT) break;
                context.Rip = *reinterpret_cast<DWORD64*>(context.Rsp);
                context.Rsp += 8;
            }
        }
    }
    ResumeThread(thread);
    return count;
}

std::string Describe(DWORD64 address) {
    HMODULE module = nullptr;
    wchar_t path[MAX_PATH] = L"";
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(address), &module) ||
        !GetModuleFileNameW(module, path, MAX_PATH))
        return std::format("{:#x}", address);
    return std::format("{}+{:#x}", std::filesystem::path(path).filename().string(), address - reinterpret_cast<DWORD64>(module));
}


void Watchdog() {
    std::uint64_t reportedBeat = 0;
    int stage = 0, reports = 0;
    for (;;) {
        Sleep(1000);
        const std::uint64_t beat = g_beat.load();
        const DWORD id = g_mainThread.load();
        if (!beat || !id || reports >= 12) continue;
        if (beat != reportedBeat) stage = 0;
        const std::uint64_t stalled = GetTickCount64() - beat;
        // Once at five seconds and once more at twenty: a loading screen
        // also stops the player's update, and shows as the game loading.
        if (!(stage == 0 && stalled > 5000) && !(stage == 1 && stalled > 20000)) continue;
        reportedBeat = beat;
        ++stage;
        ++reports;
        HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, id);
        if (!thread) continue;
        DWORD64 frames[3][40];
        int counts[3];
        const char* in = g_stage.load();
        for (int i = 0; i < 3; ++i) {
            counts[i] = CaptureStack(thread, frames[i], 40);
            Sleep(150);
        }
        CloseHandle(thread);
        SKSE::log::info("main thread has not updated the player for {:.0f} s; it was last in: {}; this mod's lock is {}",
                        static_cast<double>(stalled) / 1000, in, StateLockFree() ? "free" : "held");
        for (int i = 0; i < 3; ++i) {
            std::string line;
            for (int f = 0; f < counts[i]; ++f) line += (f ? " < " : "") + Describe(frames[i][f]);
            SKSE::log::info("  stack {}: {}", i + 1, line);
        }
        spdlog::default_logger()->flush();
    }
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
    g_mainThread = GetCurrentThreadId();
    g_beat = GetTickCount64();
    {
        Stage stage("the game's own player update");
        g_originalPlayerUpdate(player, delta);
    }
    if (!player) return;
    Stage stage("this mod's player update");
    Vec2 move;
    const char* why = nullptr;
    auto* worker = g_worker.load();
    // Clips are made only once the game has been playing steadily for a
    // while: never under a loading screen or in the first moments after one,
    // when the graphics card has the new place to draw.
    {
        static std::uint64_t last = 0, steadySince = 0;
        const std::uint64_t tick = GetTickCount64();
        auto* ui = RE::UI::GetSingleton();
        const bool loading = ui && ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME);
        if (loading || tick - last > 1000) steadySince = tick;
        last = tick;
        g_steady = !loading && tick - steadySince > 15000;
        if (worker && g_steady) worker->keepBaking();
    }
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
        if (g_settings.walkOnly) {
            // The game's own walk mode: while moving the actor says which it
            // is doing; while standing, the toggle says which it would do.
            const bool walking = player->IsMoving() ? !state->IsRunning() : !controls->data.running;
            if (!walking || state->IsSprinting()) why = "the game is in run mode (set to walk mode only)";
        }
    }
    // The way to go, from the keys and the camera, when the body is to face it.
    bool steered = false;
    float steerYaw = 0;
    if (!why && g_settings.tuning.faceTravel && !controls->data.autoMove && move.length() > 0.1f) {
        Vec2 raw{g_rawStickX.load(), g_rawStickY.load()};
        if (raw.length() < 0.2f)
            raw = {static_cast<float>(g_rawKeys[3].load()) - static_cast<float>(g_rawKeys[2].load()),
                   static_cast<float>(g_rawKeys[0].load()) - static_cast<float>(g_rawKeys[1].load())};
        if (raw.length() > 0.2f) {
            steered = true;
            // Game yaw runs clockwise from north; the model's heading is its negative.
            steerYaw = -(camera->GetRuntimeData2().yaw + std::atan2(raw.x, raw.z));
        }
    }
    // Unless it is for the walk mode alone the body is generated whatever the pace:
    // running when the game would run.
    bool running = false, sneaking = false;
    const bool midair = player->IsInMidair();
    if (!why) {
        auto* state = player->AsActorState();
        sneaking = state->IsSneaking();
        running = !g_settings.walkOnly && (player->IsMoving() ? state->IsRunning() : controls->data.running);
    }
    // Jumps and falls are the game's. A moment off the ground, as running
    // down a hill has all the time, is not one.
    static std::uint64_t leftGround = 0;
    if (!midair) leftGround = 0;
    else if (!leftGround) leftGround = GetTickCount64();
    if (!why && midair && GetTickCount64() - leftGround > 250) why = "in the air";

    // Ground under where the feet were last shown.
    State& s = g_state;
    FootPoints points;
    RE::NiPoint3 anchor;
    float unitsToModel = 0;
    bool measure = false;
    {
        std::lock_guard lock(s.mutex);
        s.move = move;
        s.modeOn = !why;
        s.steered = steered;
        s.steerYaw = steerYaw;
        s.modeWhy = why ? why : "";
        s.modeTick = GetTickCount64();
        s.running = running;
        s.sneaking = sneaking;
        s.midair = midair;
        measure = g_settings.footRays && s.haveFootPoints && s.haveFrame && s.walker.owning() && s.unitsToModel > 0;
        points = s.footPoints;
        anchor = s.anchor;
        unitsToModel = s.unitsToModel;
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
    // Asked of OAR before this mod's lock is taken: it has locks of its own.
    std::string oarName;
    const bool oarClip = g_settings.oarGround && g_settings.enabled && OarGroundClip(*graph, &oarName);

    State& s = g_state;
    Stage stage("this mod's graph update");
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
                            "height {:.1f}, actor scale {:.3f}, feet turned {:.1f} degrees from the model's",
                            s.rig.count, s.skeleton->bones[s.rig.bodyRoot].name.c_str(), s.rig.metresPerUnit,
                            rest[s.rig.bones[kRightLeg]].pos.z, s.rig.ankleRest, object->world.scale, s.rig.footPitch);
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
    // The way the keys point against the camera, at once: where another mod
    // turns the character there by and by, the walk does not wait on that
    // turn but is planned into a turn of its own, as smooth as a body makes it.
    input.aimed = s.steered;
    input.aim = s.steerYaw;
    input.active = active;
    // Unless it is for the walk mode alone, the body is generated standing too.
    // With the game's idles in use the body is taken on the first step and
    // given back once it has stood a while.
    input.always = !g_settings.walkOnly && !g_settings.vanillaIdle;
    // OAR's stairs or slope animation: taken for playing once it has been in
    // the graph a moment, and for over once it has been out of it a while,
    // so a step off the stairs and on again does not pass the body to and fro.
    if (oarClip) {
        if (s.oarFrom < 0) s.oarFrom = s.clock;
        s.oarSeen = s.clock;
        s.oarName = oarName;
    } else if (s.clock - s.oarSeen > 0.2) {
        s.oarFrom = -1;
    }
    s.oarYield = g_settings.oarGround && s.oarFrom >= 0 && s.clock - s.oarFrom >= 0.05;
    input.yield = s.oarYield;
    // The ground along the way the input points: stairs have their own sentences.
    if (s.move.length() > 0.1f) {
        const Vec2 forward = headingDir(input.facing), way = (forward * input.move.z + Vec2{-forward.z, forward.x} * input.move.x).normalized();
        input.slope = s.slope.gradient().dot(way);
    }
    // Speeds: running when the game would run. A walk is slower up or down a
    // slope; a run is not.
    // Sneaking has two speeds of its own, by the same mode.
    const bool fast = s.running;
    const Tuning tuning0 = !s.sneaking ? (fast ? runTuning(g_settings.tuning, g_settings.runSpeed) : g_settings.tuning)
                           : fast ? runTuning(g_settings.tuning, g_settings.sneakRunSpeed)
                                  : sneakTuning(g_settings.tuning, g_settings.sneakSpeed);
    Tuning tuning = tuning0;
    input.fast = fast;
    const float pace = fast ? 1.0f : slopePace(s.posture.slope(), g_settings.posture.slope);
    tuning.forwardSpeed *= pace;
    tuning.backSpeed *= pace;
    tuning.strafeSpeed *= pace;
    s.walker.tuning = tuning;
    s.walker.anchors = &g_anchors;
    // The clips are made at the speeds the gaits are set to, not at what a slope makes of them.
    if (worker) worker->setGaits(g_settings.tuning, g_settings.runSpeed, g_settings.sneakSpeed, g_settings.sneakRunSpeed);
    // Sneaking is asked of the model by its sentences. Until those are
    // baked the walk is generated upright and lowered afterwards.
    input.crouched = s.sneaking;
    // The sentences alone crouch by fits and starts, so by default the hips are lowered as well.
    s.crouchClips = s.sneaking && !g_settings.sneakLower && g_bank.state(Kind::Sneak) == PromptBank::State::Ready;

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
        const float reach = 0.3f;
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
// clip changes, carried, and stood on the ground actually there.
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
    Pose styled = raw;
    PostureInput carry;
    carry.velocity = velocity;
    carry.crouch = s.sneaking && !s.crouchClips;
    carry.crouched = s.crouchClips;
    // The slope as the body meets it: along the way it is going.
    if (const float speed = velocity.length(); speed > 0.05f)
        carry.slope = s.slope.gradient().dot(velocity) / speed * std::min(speed / 0.5f, 1.0f);
    styled = s.posture.apply(styled, carry, dt, g_settings.posture);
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
    Stage stage("this mod's pose write");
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
        if (s.lastWrote) {
            WritePose(s, {s.lastOut, s.lastOutRoot}, track, count);
            WriteHeld(s, native.data(), track, count);
            if (g_settings.quietFootIk) QuietFootIk(output, 1.0f - s.held);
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
            s.poseSkip = "";
        } else {
            s.poseSkip = "the pose could not be read as a humanoid";
        }
        s.feet.reset();
        s.posture.reset();
        s.haveFootPoints = false;
    }
    Channels target = nativeChannels;
    bool generated = false;
    if (owning) {
        // What the game is showing underneath: at a stand its idle, the pose
        // the stop is generated into. Not while the hips are lowered after
        // generation for a sneak, which would lower that pose once more.
        Pose under;
        if (!(s.sneaking && !s.crouchClips) && toModel(s.rig, native.data(), &under)) s.walker.observeRest(now, under);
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
    // Eased out and back in with the hand-over, as the held bones are.
    if (g_settings.quietFootIk) QuietFootIk(output, 1.0f - s.held);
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
    Stage stage("this mod's capsule steering");
    std::lock_guard lock(s.mutex);
    if (s.controller != controller || !s.haveFrame || s.modelPerHavok <= 0 || GetTickCount64() - s.lastTick > 200) return native;
    if (!s.walker.owning()) return native;  // the game's body moves as the game moves it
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
        if (!events) return RE::BSEventNotifyControl::kContinue;
        // The movement keys and the left stick as they are pressed: another
        // mod may turn them into "forward" and a slow turn of the character
        // before the game's own movement input says anything of the direction.
        if (auto* names = RE::UserEvents::GetSingleton()) {
            for (auto* event = *events; event; event = event->next) {
                if (const auto* button = event->AsButtonEvent()) {
                    const auto& name = button->QUserEvent();
                    const int key = name == names->forward ? 0 : name == names->back ? 1 : name == names->strafeLeft ? 2 : name == names->strafeRight ? 3 : -1;
                    if (key >= 0) g_rawKeys[key] = button->Value() > 0;
                } else if (event->GetEventType() == RE::INPUT_EVENT_TYPE::kThumbstick) {
                    const auto* stick = static_cast<const RE::ThumbstickEvent*>(event);
                    if (stick->IsLeft()) g_rawStickX = stick->xValue, g_rawStickY = stick->yValue;
                }
            }
        }
        if (!g_settings.hotkey || g_hotkeyCapture) return RE::BSEventNotifyControl::kContinue;
        if (auto* ui = RE::UI::GetSingleton(); ui && ui->GameIsPaused()) return RE::BSEventNotifyControl::kContinue;
        for (auto* event = *events; event; event = event->next) {
            const auto* button = event->AsButtonEvent();
            if (!button || event->GetDevice() != RE::INPUT_DEVICE::kKeyboard || !button->IsDown() ||
                button->GetIDCode() != g_settings.hotkey)
                continue;
            // The key switches the whole mod on and off.
            const bool on = g_settings.enabled = !g_settings.enabled;
            if (on) EnsureWorker();
            RE::SendHUDMessage::ShowHUDMessage(on ? "Betterer Walk and Run: on" : "Betterer Walk and Run: off");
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
    options.ownDevice = g_settings.ownDevice;
    options.cpuThreads = g_settings.cpuThreads;
    options.anchors = &g_anchors;
    options.anchorCache = g_directory / L"anchor_cache";
    options.bakeWhenTold = true;
    // The sentences first: the worker reads their embeddings from its first run.
    // Which text encoder: the small one's embeddings are close to the big
    // one's but not the same, so each keeps what it made in a folder of its own.
    const EncoderFiles encoder = findTextEncoder(g_directory);
    g_smallEncoder = encoder.compact;
    g_bank.setDirectories(g_directory / L"prompts", g_directory / (encoder.compact ? L"prompt_cache_small" : L"prompt_cache"));
    LoadPrompts(&g_bank);
    int ready = 0;
    for (int k = 0; k < kKinds; ++k) ready += g_bank.state(static_cast<Kind>(k)) == PromptBank::State::Ready;
    SKSE::log::info("sentences: {} of {} kinds of movement have their own embedding; {} wait to be baked", ready, kKinds, g_bank.pendingCount());
    auto log = [](const std::string& text) { SKSE::log::info("{}", text); };
    g_worker = new Worker(options, &g_bank, Deliver, log);
    SKSE::log::info("loading ARDY from {}", g_directory.string());
    if (g_settings.bakePrompts) {
        Baker::Options baking;
        baking.model = encoder.model;
        baking.tokenizer = encoder.tokenizer;
        SKSE::log::info("text encoder: {}", !encoder.found ? "not found" : encoder.compact ? "the small one (text_small)" : "LLM2Vec (text_encoder)");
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
    if (auto* input = RE::BSInputDeviceManager::GetSingleton()) {
        static ToggleSink sink;
        input->AddEventSink(&sink);
    }
    std::thread(Watchdog).detach();
    SKSE::log::info("hooks installed");
    if (g_settings.enabled) EnsureWorker();
}

// -------------------------------------------------------------------- menu
// Pages in SKSE Menu Framework, when it is installed. Its DLL exports Dear
// ImGui's C API; only what the pages use is looked up.
struct ImVec2 {
    float x = 0, y = 0;
};
struct ImVec4 {
    float x = 0, y = 0, z = 0, w = 0;
};
struct Gui {
    void (*textColored)(ImVec4, const char*, ...) = nullptr;  // optional
    void (*addSectionItem)(const char*, void(__stdcall*)()) = nullptr;
    void (*text)(const char*, const char*) = nullptr;
    void (*separatorText)(const char*) = nullptr;
    bool (*checkbox)(const char*, bool*) = nullptr;
    bool (*sliderInt)(const char*, int*, int, int, const char*, int) = nullptr;
    bool (*sliderFloat)(const char*, float*, float, float, const char*, int) = nullptr;
    bool (*button)(const char*, ImVec2) = nullptr;
    void (*sameLine)(float, float) = nullptr;
    bool (*inputText)(const char*, char*, size_t, int, void*, void*) = nullptr;  // optional
    void (*progressBar)(float, ImVec2, const char*) = nullptr;                   // optional
    bool (*collapsingHeader)(const char*, int) = nullptr;                        // optional
} g_gui;

void Line(const std::string& text) { g_gui.text(text.c_str(), nullptr); }

// A heading that opens and closes what is under it; closed to begin with.
// A tick box where the framework has no such heading.
bool Fold(const char* label, bool* open) {
    if (g_gui.collapsingHeader) return g_gui.collapsingHeader(label, 0);
    g_gui.checkbox(label, open);
    return *open;
}

// What a sentence can do, as measured: one sentence, one word changed at a
// time, the same eight draws of noise each, without a path.
void PromptTips() {
    static bool open = false;
    if (!Fold("What the words can and cannot do", &open)) return;
    Line("The model does not read the words. The whole sentence becomes one summary of 4096 numbers,");
    Line("and only what the model met in training moves it. On a walk forward, these did:");
    Line("  Low:        in a low crouch, crouching, with their knees bent, creeps, crawls");
    Line("  Quiet:      sneakily, quietly, stealthily, with quiet steps, sneaks, prowls, a thief");
    Line("  Old:        old, elderly, like an old man");
    Line("  Elegant:    elegantly, like a fashion model, a ballet dancer, feminine");
    Line("  Fast:       fast, quickly, briskly, hurriedly, jogs, runs, sprints, dashes");
    Line("  Arms:       arms crossed, arms raised, hands on hips, carrying a heavy box, holding a sword");
    Line("  Somebody:   like a zombie, like a gorilla, like a soldier, marches");
    Line("  Gait:       skips, lunges, tiptoes, stomping, stumbles, staggers, clumsily");
    Line("  Lean:       leaning forward, leaning back, hunched over");
    Line("  A little:   angrily, happily, fearfully, drunkenly, with a limp");
    Line("These did nothing that could be told from chance: intentionally, naturally, smoothly, casually,");
    Line("calmly, gracefully, confidently, relaxed, slowly, tiredly, with small, short or light steps,");
    Line("with a straight back, strolls, saunters, ambles.");
    Line("Words that mean the same give the same movement: saying it twice adds nothing.");
    Line("A word the model does not know is not passed over. It can add a gesture of its own, so leave out");
    Line("what does no work. Here the path sets speed and direction, and words about speed mostly lose to it.");
}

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

void MasterSwitch(const char* label);

// A bar with what it stands for written on it; drawn in text where the menu
// framework has no bar to draw.
void Bar(float fraction, const std::string& label) {
    fraction = std::clamp(fraction, 0.0f, 1.0f);
    if (g_gui.progressBar) {
        g_gui.progressBar(fraction, {-1.0f, 0.0f}, label.c_str());
        return;
    }
    const int filled = static_cast<int>(std::lround(fraction * 30));
    Line(std::format("[{}{}] {}", std::string(static_cast<size_t>(filled), '#'), std::string(static_cast<size_t>(30 - filled), '-'), label));
}

// What is being baked right now, as bars: sentences through the text
// encoder, then each kind of movement's clip through the model. Nothing when
// nothing is.
void BakingProgress() {
    using Stage = Baker::Progress::Stage;
    auto* baker = g_baker.load();
    auto* worker = g_worker.load();
    // With this page open the game may be paused: clips go on being made.
    if (auto* ui = RE::UI::GetSingleton(); worker && g_steady && ui && !ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME)) worker->keepBaking();
    if (baker && g_settings.bakePrompts) {
        const Baker::Progress p = baker->progress();
        if (p.stage != Stage::Idle) {
            const std::string time = p.expected > 0 ? std::format("{:.0f} of about {:.0f} s", p.seconds, std::max(p.expected, p.seconds))
                                                    : std::format("{:.0f} s so far", p.seconds);
            Bar(p.fraction(), p.stage == Stage::Loading
                                  ? std::format("Loading text encoder, {}", time)
                                  : std::format("Encoding sentence {} of {}, {}", p.done + 1, p.total, time));
        }
    }
    if (worker) {
        const int batch = worker->anchorBatch(), left = worker->anchorsLeft(), kind = worker->anchorBaking();
        if (batch > 0 && left > 0) {
            const float done = static_cast<float>(batch - left) + (kind >= 0 ? worker->anchorProgress() : 0.0f);
            Bar(done / static_cast<float>(batch),
                kind >= 0 ? std::format("Making clip {} of {}: {}", batch - left + 1, batch, kindInfo(static_cast<Kind>(kind)).label)
                          : std::format("Clips: {} of {} made", batch - left, batch));
        }
    }
}

// One fact a line: what it is on the left, its value in a column on the right.
void Row(const char* label, const std::string& value, const ImVec4* colour = nullptr) {
    g_gui.text(label, nullptr);
    g_gui.sameLine(150.0f, -1.0f);
    if (colour && g_gui.textColored) g_gui.textColored(*colour, "%s", value.c_str());
    else g_gui.text(value.c_str(), nullptr);
}

void __stdcall RenderStatus() {
    MasterSwitch("Mod enabled");
    auto* worker = g_worker.load();
    State& s = g_state;
    std::lock_guard lock(s.mutex);
    const auto& w = s.walker.stats();
    const auto mode = s.walker.state();
    const bool fresh = GetTickCount64() - s.modeTick < 1000;

    // What the body is doing, and why not when it is not ours.
    enum { Good, Idle, Bad } tone = Idle;
    std::string body = "Game's animation", why;
    if (!g_settings.enabled) body = "Off";
    else if (!worker) body = "Starting";
    else if (worker->failed()) body = "Model failed to load", why = worker->loadStatus(), tone = Bad;
    else if (!worker->ready()) body = "Loading model...";
    else if (s.rigFailed) why = "skeleton not supported", tone = Bad;
    else if (mode == Walker::State::Owning) body = std::format("Generated: {}", kindInfo(w.kind).label), tone = Good;
    else if (mode == Walker::State::Pending) body = "Waiting for the first clip";
    else if (!fresh) why = "player not updating";
    else if (!s.modeOn) why = s.modeWhy;
    else if (*s.walker.waiting()) why = s.walker.waiting();

    g_gui.separatorText("Right now");
    static constexpr ImVec4 kTones[] = {{0.45f, 0.85f, 0.45f, 1.0f}, {0.85f, 0.85f, 0.85f, 1.0f}, {0.95f, 0.45f, 0.40f, 1.0f}};
    Row("Body", body, &kTones[tone]);
    if (!why.empty()) Row("Because", why);
    if (mode == Walker::State::Owning) Row("Speed", std::format("{:.2f} m/s (asked {:.2f})", w.generated, w.asked));
    if (*s.walker.lastRelease()) Row("Last stop", s.walker.lastRelease());

    g_gui.separatorText("Model");
    if (worker && worker->ready()) {
        Row("Runs on", worker->usesGpu() ? "GPU: " + g_device : std::format("CPU, {} threads (slow)", g_settings.cpuThreads), worker->usesGpu() ? nullptr : &kTones[Bad]);
        Row("Speed", std::format("{:.0f} ms a run", worker->averageMs()));
    } else {
        Row("Runs on", "not loaded");
    }

    g_gui.separatorText("Prepared");
    int clips = 0;
    for (int k = 0; k < kKinds; ++k) clips += anchored(static_cast<Kind>(k));
    Row("Clips", std::format("{} of {}", g_anchors.count(), clips));
    Row("Sentences", std::format("{} of {}", kKinds - g_bank.pendingCount(), kKinds));
    BakingProgress();

    g_gui.separatorText("More");
    static bool details = false;
    g_gui.checkbox("Show details", &details);
    if (!details) return;

    g_gui.separatorText("Model details");
    Row("Version", std::format("{}.{}.{}.{}", IW_VERSION_MAJOR, IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD));
    Row("Device", g_device);
    if (worker && worker->ready()) {
        Row("Runtime", worker->loadStatus());
        Row("Timing", std::format("last {:.0f} ms, first {:.0f} ms, loaded in {:.1f} s", worker->lastMs(), worker->warmupMs(), worker->loadSeconds()));
        Row("Runs", std::format("{} ({} failed)", worker->generated(), worker->failures()));
    }

    g_gui.separatorText("Generation");
    Row("Sentence", std::format("\"{}\"", g_bank.text(w.kind)));
    Row("Input", std::format("strafe {:+.2f}, forward {:+.2f}, turning {:+.0f} deg/s", s.move.x, s.move.z, w.turnRate * 180 / kPi));
    Row("Clips used", std::format("{} ({} unusable, {} late), answered in {:.0f} ms", w.generations, w.rejected, w.late, w.latency * 1000));
    Row("Takeovers", std::format("{} ({} hand-backs), {} frames written", w.takeovers, s.releases, s.written));
    Row("Holds", std::format("{} so far, {} poses last request", w.holds, w.held));
    Row("Turns on the spot", std::format("{}{}", w.spins, w.spinning ? ", turning now" : ""));
    Row("Into the idle", w.landingIn >= 0 ? std::format("arriving in the game's idle pose in {:.1f} s; {} times so far", w.landingIn, w.landings)
                                          : std::format("{} stops ended in the game's idle pose", w.landings));
    Row("To OAR", !g_oar.load() ? std::string("Open Animation Replacer's API not found")
                  : !g_settings.oarGround ? std::string("off in the settings")
                  : std::format("{}{} times handed over in its pose{}", s.oarYield ? "its stairs or slope animation is playing: " + s.oarName + "; " : "", w.yields,
                                w.yieldIn >= 0 ? std::format(", arriving in {:.1f} s", w.yieldIn) : std::string()));
    Row("Hips off", std::format("{:.2f} m from the capsule, pulled back {} times", s.bodyOff, s.leashed));
    if (*s.poseSkip) Row("Pose", s.poseSkip);

    g_gui.separatorText("Body and ground");
    Row("Knees", std::format("{:.0f} to {:.0f} deg", s.kneeLow, s.kneeHigh));
    Row("Carriage", std::format("lean {:+.1f} deg, hips {:.1f} cm lower", s.posture.lastLean(), s.posture.lastLower() * 100));
    const bool rays = g_settings.footRays && GetTickCount64() - s.rayTick < 250;
    Row("Ground", std::format("{}, slope {:.0f}%", !g_settings.footRays ? "foot rays off"
                                                     : rays ? std::format("{} of 4 foot rays hit", s.rayHit[0] + s.rayHit[1] + s.rayHit[2] + s.rayHit[3])
                                                            : std::string("no foot rays"),
                           s.slope.gradient().length() * 100));
    Row("Feet", std::format("left {:+.1f} cm, right {:+.1f} cm, hips {:+.1f} cm", s.feet.footOffset(0) * 100, s.feet.footOffset(1) * 100,
                            s.feet.hipOffset() * 100));
}

void WriteSetting(const wchar_t* key, const std::string& value) {
    WritePrivateProfileStringW(L"General", key, std::wstring(value.begin(), value.end()).c_str(), g_ini.c_str());
}

// What a key is called, from its DirectInput scan code.
std::string KeyName(std::uint32_t code) {
    char name[64] = {};
    const LONG key = static_cast<LONG>((code & 0x7F) << 16) | ((code & 0x80) ? (1L << 24) : 0);
    if (code && GetKeyNameTextA(key, name, sizeof(name)) > 0) return name;
    return code ? std::format("scan code {}", code) : std::string("none");
}

// The switch for the whole mod, first on every page. Kept at once: a mod
// switched off should still be off the next time the game starts.
void MasterSwitch(const char* label) {
    if (!g_gui.checkbox(label, &g_settings.enabled)) return;
    if (g_settings.enabled) EnsureWorker();
    WriteSetting(L"Enabled", g_settings.enabled ? "1" : "0");
}

// The hotkey, and a button that takes the next key pressed as the new one.
void HotkeyRow() {
    auto& s = g_settings;
    static bool held[256];
    if (!g_hotkeyCapture) {
        Line(std::format("Hotkey: {}", KeyName(s.hotkey)));
        g_gui.sameLine(0, -1);
        if (g_gui.button("Change##hotkey", {})) {
            for (int key = 0; key < 256; ++key) held[key] = (GetAsyncKeyState(key) & 0x8000) != 0;
            g_hotkeyCapture = true;
        }
        g_gui.sameLine(0, -1);
        if (g_gui.button("None##hotkey", {})) s.hotkey = 0;
        return;
    }
    Line("Hotkey: press the key to use (Esc to leave it as it is)");
    for (int key = 0x08; key < 0xFF; ++key) {
        // Shift, Ctrl and Alt are taken as the left or the right one.
        if (key == VK_SHIFT || key == VK_CONTROL || key == VK_MENU) continue;
        const bool down = (GetAsyncKeyState(key) & 0x8000) != 0;
        if (!down || held[key]) {
            held[key] = held[key] && down;
            continue;
        }
        if (key != VK_ESCAPE) {
            const UINT scan = MapVirtualKeyW(static_cast<UINT>(key), MAPVK_VK_TO_VSC_EX);
            const std::uint32_t code = (scan & 0x7F) | ((scan & 0xFF00) ? 0x80u : 0u);
            if (!code) continue;
            s.hotkey = code;
        }
        g_hotkeyCapture = false;
        break;
    }
}

// Every setting the Settings page changes, as the INI holds it.
std::vector<std::pair<const wchar_t*, std::string>> SettingsText() {
    const auto& s = g_settings;
    auto number = [](float v, int digits) { return std::format("{:.{}f}", v, digits); };
    return {
        {L"Enabled", s.enabled ? "1" : "0"},
        {L"OnlyWalkMode", s.walkOnly ? "1" : "0"},
        {L"UseVanillaIdle", s.vanillaIdle ? "1" : "0"},
        {L"OarStairsAndSlopes", s.oarGround ? "1" : "0"},
        {L"Hotkey", std::to_string(s.hotkey)},
        {L"ForwardSpeed", number(s.tuning.forwardSpeed, 2)},
        {L"BackSpeed", number(s.tuning.backSpeed, 2)},
        {L"StrafeSpeed", number(s.tuning.strafeSpeed, 2)},
        {L"StandSeconds", number(s.tuning.standSeconds, 0)},
        {L"StopIntoIdle", s.tuning.idleInto ? "1" : "0"},
        {L"RunSpeed", number(s.runSpeed, 2)},
        {L"Sneaking", s.sneak ? "1" : "0"},
        {L"SneakLower", s.sneakLower ? "1" : "0"},
        {L"SneakSpeed", number(s.sneakSpeed, 2)},
        {L"SneakRunSpeed", number(s.sneakRunSpeed, 2)},
        {L"SpeedUpHalflife", number(s.tuning.accelHalflife, 2)},
        {L"SlowDownHalflife", number(s.tuning.decelHalflife, 2)},
        {L"TurnHalflife", number(s.tuning.turnHalflife, 2)},
        {L"TextGuidance", number(s.tuning.textGuidance, 1)},
        {L"PathGuidance", number(s.tuning.pathGuidance, 1)},
        {L"KeepAhead", number(s.tuning.keepAhead, 2)},
        {L"StairsFrom", number(s.tuning.stairsAt, 2)},
        {L"HoldSeconds", number(s.tuning.anchorSeconds, 1)},
        {L"HoldEvery", number(s.tuning.anchorEvery, 0)},
        {L"HoldGuidance", number(s.tuning.anchorGuidance, 1)},
        {L"RunSentenceFrom", number(s.tuning.runAt, 1)},
        {L"BackLean", number(s.posture.lean, 1)},
        {L"ShoulderTurn", number(s.posture.shoulderTurn, 1)},
        {L"ShoulderTilt", number(s.posture.shoulderTilt, 1)},
        {L"SlopeEffort", number(s.posture.slope, 2)},
        {L"LegsApart", number(s.posture.legsApart, 3)},
        {L"RunArmBend", number(s.posture.runArms, 2)},
        {L"SneakArmBend", number(s.posture.sneakArms, 2)},
        {L"SneakDepth", number(s.posture.crouchDepth, 2)},
        {L"SneakLean", number(s.posture.crouchLean, 0)},
        {L"DriveCapsule", s.driveCapsule ? "1" : "0"},
        {L"FaceTravel", s.tuning.faceTravel ? "1" : "0"},
        {L"TurnOnTheSpot", s.tuning.turnFirst ? "1" : "0"},
        {L"KeepNativeHead", s.keepNativeHead ? "1" : "0"},
        {L"FootRaycasts", s.footRays ? "1" : "0"},
        {L"GameFootIkOff", s.quietFootIk ? "1" : "0"},
        {L"GroundAdapt", number(s.ground, 2)},
        {L"BlendSeconds", number(s.blendSeconds, 2)},
    };
}

// Keeps the settings as they are changed: whatever differs from what was last
// written goes to the INI, once the mouse has let go of a slider.
void KeepSettings() {
    static std::vector<std::pair<const wchar_t*, std::string>> kept;
    if (GetAsyncKeyState(VK_LBUTTON) & 0x8000) return;
    auto now = SettingsText();
    // The first look is what the INI gave: nothing to write.
    if (!kept.empty())
        for (size_t i = 0; i < now.size(); ++i)
            if (now[i].second != kept[i].second) WriteSetting(now[i].first, now[i].second);
    kept = std::move(now);
}

void __stdcall RenderSettings() {
    auto& s = g_settings;
    MasterSwitch("Mod enabled (off: the body is the game's own everywhere)");
    Line("Everything below applies at once and is kept in BettererWalkAndRun.ini as it is changed.");
    g_gui.separatorText("Betterer Walk and Run");
    g_gui.checkbox("Hand over to OAR's stairs and slope animations (generated into them, and taken back from the pose they end in)", &s.oarGround);
    if (s.oarGround && !g_oar.load()) Line("  Open Animation Replacer is not installed, or too old to be asked what it plays: nothing to hand over to.");
    g_gui.checkbox("Use vanilla idle animations", &s.vanillaIdle);
    if (s.vanillaIdle || s.walkOnly)
        g_gui.sliderFloat("Seconds of standing before the game's idle takes over (0 never)", &s.tuning.standSeconds, 0.0f, 30.0f, "%.0f", 0);
    if ((s.vanillaIdle || s.walkOnly) && s.tuning.standSeconds > 0)
        g_gui.checkbox("Stop into the idle's own pose (handed back as the body arrives in it, without the wait)", &s.tuning.idleInto);
    g_gui.checkbox("Only while the game's walk mode is on (Caps Lock by default)", &s.walkOnly);
    g_gui.checkbox("Also while sneaking", &s.sneak);
    Line(s.walkOnly ? "Generated only in walk mode, from the first step."
         : s.vanillaIdle ? "Generated outside combat while moving; standing still is the game's idle."
                         : "Generated all the time outside combat: standing, walking, running.");
    HotkeyRow();
    Line("The hotkey switches the mod on and off.");
    Line("Sprinting, jumping, falling, swimming and combat stay the game's own animation.");

    g_gui.separatorText("Speed");
    g_gui.sliderFloat("Forward speed (m/s)", &s.tuning.forwardSpeed, 0.5f, 2.2f, "%.2f", 0);
    g_gui.sliderFloat("Backward speed (m/s)", &s.tuning.backSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Sideways speed (m/s)", &s.tuning.strafeSpeed, 0.3f, 1.6f, "%.2f", 0);
    g_gui.checkbox("Body turns to face the way it is going (off: faces the camera's way, steps sideways and back)", &s.tuning.faceTravel);
    if (s.tuning.faceTravel)
        g_gui.checkbox("From a stand, a walk the other way turns on the spot first (a run leans round as it goes)", &s.tuning.turnFirst);
    g_gui.sliderFloat("Running speed (m/s)", &s.runSpeed, 2.2f, 4.2f, "%.2f", 0);
    g_gui.sliderFloat("Speeding up (half-life, s)", &s.tuning.accelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Slowing down (half-life, s)", &s.tuning.decelHalflife, 0.05f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Turning the way of travel (half-life, s; longer bends the path round more gently)", &s.tuning.turnHalflife, 0.05f, 1.0f, "%.2f", 0);

    g_gui.separatorText("Generation");
    g_gui.sliderFloat("How strongly the sentence pulls (ARDY 3.5)", &s.tuning.textGuidance, 0.0f, 8.0f, "%.1f", 0);
    g_gui.sliderFloat("How strongly the path pulls (ARDY 1.5)", &s.tuning.pathGuidance, 0.0f, 6.0f, "%.1f", 0);
    g_gui.sliderFloat("Generate again with this much left (s, of 2)", &s.tuning.keepAhead, 0.5f, 1.6f, "%.2f", 0);
    g_gui.sliderFloat("Hold to the movement's own clip after a change (s; 0 never)", &s.tuning.anchorSeconds, 0.0f, 4.0f, "%.1f", 0);
    g_gui.sliderFloat("...and again every (s; 0 only at a change)", &s.tuning.anchorEvery, 0.0f, 60.0f, "%.0f", 0);
    g_gui.sliderFloat("How strongly the clip's poses pull", &s.tuning.anchorGuidance, 0.0f, 6.0f, "%.1f", 0);
    g_gui.sliderFloat("Running sentences from this speed (m/s)", &s.tuning.runAt, 1.5f, 4.0f, "%.1f", 0);
    g_gui.sliderFloat("Stairs sentences from this steepness (rise per metre; 0 never)", &s.tuning.stairsAt, 0.0f, 1.0f, "%.2f", 0);
    Line("The sentences themselves are on the Prompts page.");

    g_gui.separatorText("Sneaking, standing");
    g_gui.checkbox("Sneaking lowers the hips as well (off: the crouch is the sneak sentences' alone)", &s.sneakLower);
    g_gui.sliderFloat("Sneaking speed, walk mode (m/s)", &s.sneakSpeed, 0.4f, 2.0f, "%.2f", 0);
    g_gui.sliderFloat("Sneaking speed, run mode (m/s)", &s.sneakRunSpeed, 1.0f, 4.2f, "%.2f", 0);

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
    g_gui.checkbox("Switch the game's own foot placement off while the body is generated (on: no feet pinned by the game's animation)", &s.quietFootIk);
    g_gui.sliderFloat("Feet and hips follow slopes and stairs (0 off)", &s.ground, 0.0f, 1.5f, "%.2f", 0);
    g_gui.sliderFloat("Blend to and from the game's animation (s)", &s.blendSeconds, 0.05f, 1.0f, "%.2f", 0);

    KeepSettings();
    g_gui.separatorText("Set in the INI, applied at launch");
    Line(std::format("UseDirectML={}  Adapter={}  AllowCpuFallback={}  CpuThreads={}  BakePrompts={}  BakeThreads={}  Hotkey={}",
                     s.useDirectML ? 1 : 0, s.adapter, s.allowCpu ? 1 : 0, s.cpuThreads, s.bakePrompts ? 1 : 0, s.bakeThreads, s.hotkey));
}

// One sentence for every kind of movement. A sentence that is changed is
// encoded on the CPU, in the background, and used from then on.
void __stdcall RenderPrompts() {
    MasterSwitch("Mod enabled");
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
    Line("Every kind of movement is generated under a sentence.");
    PromptTips();
    // The sentences can be changed only where a new one can be made use of:
    // with a text encoder there, the small one the mod comes with or the big one.
    if (!canBake) {
        Line("These are the sentences in use. They can be edited here when the text encoder is in place:");
        Line("SKSE/Plugins/BettererWalkAndRun/text_small, which the mod comes with.");
        if (baker && !g_settings.bakePrompts) Line("(The text encoder is switched off: BakePrompts=0 in BettererWalkAndRun.ini.)");
        else if (!baker) Line("(The text encoder is looked for once the model has started.)");
        const char* heading = "";
        for (int k = 0; k < kKinds; ++k) {
            const Kind kind = static_cast<Kind>(k);
            const char* now = k >= static_cast<int>(Kind::SneakStand) ? "Sneaking" : k >= static_cast<int>(Kind::Run) ? "Running" : "Standing and walking";
            if (std::strcmp(now, heading) != 0) g_gui.separatorText(heading = now);
            Line(std::format("{}: {}", kindInfo(kind).label, g_bank.text(kind)));
        }
        filled = false;  // read afresh if the encoder turns up
        return;
    }
    Line("A sentence is used once it has been baked: edit, then press Bake. What is baked is kept for the next launch.");
    Line("Describe a person and what they do, as in \"a person walks forward while leaning back, with their arms crossed\".");
    Line(std::format("Text encoder ({}, CPU, {} threads): {}; {} waiting", g_smallEncoder ? "small" : "LLM2Vec", g_settings.bakeThreads, baker->status(), g_bank.pendingCount()));
    BakingProgress();
    if (!g_gui.inputText) Line("This version of SKSE Menu Framework has no text box: edit [Prompts] in BettererWalkAndRun.ini instead.");
    auto keep = [] {
        for (int k = 0; k < kKinds; ++k) {
            const Kind kind = static_cast<Kind>(k);
            WritePrivateProfileStringW(L"Prompts", Widen(kindInfo(kind).key).c_str(), Widen(g_bank.text(kind)).c_str(), g_ini.c_str());
        }
    };
    if (g_gui.button("Bake these sentences", {})) {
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
        if (changed) keep();
        note = std::format("{} changed and kept in BettererWalkAndRun.ini; {} to bake, in the background", changed, g_bank.pendingCount());
    }
    g_gui.sameLine(0, -1);
    if (g_gui.button("Back to the mod's own sentences", {})) {
        for (int k = 0; k < kKinds; ++k) g_bank.setText(static_cast<Kind>(k), kindInfo(static_cast<Kind>(k)).prompt);
        if (baker) baker->wake();
        fill();
        keep();
        note = "The mod's own sentences are in use.";
    }
    if (!note.empty()) Line(note);
    const char* section = "";
    for (int k = 0; k < kKinds; ++k) {
        const Kind kind = static_cast<Kind>(k);
        const char* now = k >= static_cast<int>(Kind::SneakStand) ? "Sneaking" : k >= static_cast<int>(Kind::Run) ? "Running" : "Standing and walking";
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
    g_gui.progressBar = reinterpret_cast<decltype(g_gui.progressBar)>(GetProcAddress(framework, "igProgressBar"));
    g_gui.textColored = reinterpret_cast<decltype(g_gui.textColored)>(GetProcAddress(framework, "igTextColored"));
    g_gui.collapsingHeader = reinterpret_cast<decltype(g_gui.collapsingHeader)>(GetProcAddress(framework, "igCollapsingHeader_TreeNodeFlags"));
    g_device = AdapterName(g_settings.adapter);
    g_gui.addSectionItem("Betterer Walk and Run/Status", RenderStatus);
    g_gui.addSectionItem("Betterer Walk and Run/Settings", RenderSettings);
    g_gui.addSectionItem("Betterer Walk and Run/Prompts", RenderPrompts);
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
        s.oarFrom = -1;
        s.oarYield = false;
        s.ownedSince = -1;
    }
    // Skyrim VR has no third person, and its player vtable is laid out differently.
    if (REL::Module::IsVR()) {
        if (message->type == M::kDataLoaded) SKSE::log::info("Skyrim VR has no third-person body to walk: nothing installed");
        return;
    }
    if (message->type == M::kPostLoad) RegisterMenu();
    if (message->type == M::kPostPostLoad) FindOar();
    if (message->type == M::kDataLoaded) {
        static bool installed = false;
        if (!installed) Install();
        installed = true;
    }
}

}  // namespace
}  // namespace iw

SKSEPluginInfo(.Version = {IW_VERSION_MAJOR, IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD}, .Name = "BettererWalkAndRun",
               .Author = "cyberquach", .RuntimeCompatibility = SKSE::VersionIndependence::AddressLibrary);

SKSE_PLUGIN_LOAD(const SKSE::LoadInterface* skse) {
    SKSE::Init(skse);
    SKSE::log::init();
    iw::g_directory = std::filesystem::absolute(L"Data\\SKSE\\Plugins\\BettererWalkAndRun");
    iw::g_ini = iw::g_directory;
    iw::g_ini += L".ini";
    iw::LoadSettings();
    SKSE::log::info("Betterer Walk and Run {}.{}.{}.{}: enabled={} walk mode only={} DirectML={}", IW_VERSION_MAJOR,
                    IW_VERSION_MINOR, IW_VERSION_PATCH, IW_VERSION_BUILD, iw::g_settings.enabled, iw::g_settings.walkOnly,
                    iw::g_settings.useDirectML);
    auto* messages = SKSE::GetMessagingInterface();
    return messages && messages->RegisterListener(iw::OnMessage);
}
