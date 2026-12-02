#include "iw/prompts.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace iw {
namespace {
// The model was trained on descriptions that begin "A person" and say one
// or two things at a middling level of detail. Every word here is one the
// model was seen to answer to: measured on walking forward, most words of
// manner (intentionally, gracefully, slowly, with small steps) move nothing,
// and the settings page lists the ones that do.
constexpr KindInfo kInfo[kKinds] = {
    {"Stand", "Standing", "A person comes to a natural stop and stands comfortably, breathing softly and subtly shifting their weight."},
    {"Turn", "Turning on the spot", "A person turns in place with small balanced steps, shifting weight between their feet, then stands comfortably."},
    {"Walk", "Walking forward", "A person walks forwards slightly leaning forwards."},
    {"WalkBack", "Walking backward", "A person walks backward carefully."},
    {"WalkLeft", "Stepping left", "A person steps sideways to their left while facing forward."},
    {"WalkRight", "Stepping right", "A person steps sideways to their right while facing forward."},
    {"StairsUp", "Walking up stairs", "A person walks up a flight of stairs."},
    {"StairsDown", "Walking down stairs", "A person walks down a flight of stairs."},
    {"Run", "Running forward", "A person jogs forward."},
    {"RunBack", "Running backward", "A person moves backward quickly."},
    {"RunLeft", "Running left", "A person shuffles quickly sideways to their left while facing forward."},
    {"RunRight", "Running right", "A person shuffles quickly sideways to their right while facing forward."},
    {"SneakStand", "Sneaking: still", "A person crouches low and still with their knees bent, watching ahead."},
    {"SneakTurn", "Sneaking: turning", "A person crouched low turns on the spot with small quiet steps."},
    {"Sneak", "Sneaking forward", "A person sneaks forward in a low crouch with quiet steps."},
    {"SneakBack", "Sneaking backward", "A person in a low crouch creeps backward with quiet steps."},
    {"SneakLeft", "Sneaking left", "A person in a low crouch creeps sideways to their left with quiet steps."},
    {"SneakRight", "Sneaking right", "A person in a low crouch creeps sideways to their right with quiet steps."},
    {"SneakRun", "Sneaking fast", "A person hurries forward in a low crouch with quick, quiet steps."},
};

std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
}  // namespace

const KindInfo& kindInfo(Kind kind) { return kInfo[std::clamp(static_cast<int>(kind), 0, kKinds - 1)]; }

std::string sha256(const std::string& text) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string data = text;
    const std::uint64_t bits = static_cast<std::uint64_t>(text.size()) * 8;
    data.push_back(static_cast<char>(0x80));
    while (data.size() % 64 != 56) data.push_back(0);
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<char>(bits >> (i * 8)));
    for (size_t block = 0; block < data.size(); block += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const auto* p = reinterpret_cast<const unsigned char*>(data.data()) + block + i * 4;
            w[i] = static_cast<std::uint32_t>(p[0]) << 24 | static_cast<std::uint32_t>(p[1]) << 16 | static_cast<std::uint32_t>(p[2]) << 8 | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t v[8];
        std::memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const std::uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const std::uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const std::uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            v[7] = v[6], v[6] = v[5], v[5] = v[4], v[4] = v[3] + t1, v[3] = v[2], v[2] = v[1], v[1] = v[0], v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (std::uint32_t word : h)
        for (int i = 28; i >= 0; i -= 4) out.push_back(digits[(word >> i) & 15]);
    return out;
}

std::string tidyPrompt(const std::string& text) {
    std::string out;
    for (char c : text) {
        const bool space = c == ' ' || c == '\t' || c == '\r' || c == '\n';
        if (space && (out.empty() || out.back() == ' ')) continue;
        out.push_back(space ? ' ' : c);
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

PromptBank::PromptBank() {
    for (int i = 0; i < kKinds; ++i) slots_[i].text = kInfo[i].prompt;
}

bool PromptBank::read(const std::string& text, std::vector<float>* out) const {
    const std::string name = sha256(text) + ".bin";
    for (const auto* directory : {&cache_, &shipped_}) {
        if (directory->empty()) continue;
        std::ifstream file(*directory / name, std::ios::binary);
        if (!file) continue;
        std::vector<float> values(kTextWidth);
        file.read(reinterpret_cast<char*>(values.data()), kTextWidth * 4);
        if (file.gcount() != kTextWidth * 4) continue;
        bool finite = true;
        for (float v : values) finite = finite && std::isfinite(v);
        if (!finite) continue;
        *out = std::move(values);
        return true;
    }
    return false;
}

// With mutex_ held.
void PromptBank::resolve(Slot* slot, Kind kind) {
    std::vector<float> found;
    if (read(slot->text, &found)) {
        slot->embedding = std::move(found);
        slot->state = State::Ready;
        return;
    }
    // Until the sentence is encoded the kind keeps what it was generated
    // with; with nothing yet, its starting sentence's embedding.
    if (slot->embedding.empty()) read(kindInfo(kind).prompt, &slot->embedding);
    State state = State::Waiting;
    if (slot->embedding.empty()) {
        // Better a near sentence than none: walking's for anything on the
        // move, standing's for the rest.
        const bool still = kind == Kind::Stand || kind == Kind::Turn || kind == Kind::SneakStand || kind == Kind::SneakTurn;
        state = State::Fallback;
        if (!still) read(kindInfo(Kind::Walk).prompt, &slot->embedding);
        if (slot->embedding.empty()) read(kindInfo(Kind::Stand).prompt, &slot->embedding);
        if (slot->embedding.empty()) read(kindInfo(Kind::Walk).prompt, &slot->embedding);
    }
    slot->state = slot->embedding.empty() ? State::Missing : state;
}

void PromptBank::setDirectories(const std::filesystem::path& shipped, const std::filesystem::path& cache) {
    std::lock_guard lock(mutex_);
    shipped_ = shipped;
    cache_ = cache;
    for (int i = 0; i < kKinds; ++i) resolve(&slots_[i], static_cast<Kind>(i));
}

void PromptBank::rescan() {
    std::lock_guard lock(mutex_);
    for (int i = 0; i < kKinds; ++i)
        if (slots_[i].state != State::Ready) resolve(&slots_[i], static_cast<Kind>(i));
}

void PromptBank::setText(Kind kind, const std::string& text) {
    std::string tidy = tidyPrompt(text);
    if (tidy.empty()) tidy = kindInfo(kind).prompt;
    std::lock_guard lock(mutex_);
    Slot& slot = slots_[static_cast<int>(kind)];
    if (slot.text == tidy && slot.state == State::Ready) return;
    slot.text = tidy;
    resolve(&slot, kind);
}

std::string PromptBank::text(Kind kind) const {
    std::lock_guard lock(mutex_);
    return slots_[static_cast<int>(kind)].text;
}

PromptBank::State PromptBank::state(Kind kind) const {
    std::lock_guard lock(mutex_);
    return slots_[static_cast<int>(kind)].state;
}

bool PromptBank::embedding(Kind kind, float* out) const {
    std::lock_guard lock(mutex_);
    const Slot& slot = slots_[static_cast<int>(kind)];
    if (slot.embedding.size() != kTextWidth) return false;
    std::memcpy(out, slot.embedding.data(), kTextWidth * 4);
    return true;
}

bool PromptBank::pending(std::string* text) const {
    std::lock_guard lock(mutex_);
    for (const Slot& slot : slots_)
        if (slot.state != State::Ready) {
            *text = slot.text;
            return true;
        }
    return false;
}

int PromptBank::pendingCount() const {
    std::lock_guard lock(mutex_);
    int n = 0;
    for (const Slot& slot : slots_) n += slot.state != State::Ready;
    return n;
}

void PromptBank::store(const std::string& text, const std::vector<float>& embedding) {
    if (embedding.size() != kTextWidth) return;
    std::lock_guard lock(mutex_);
    if (!cache_.empty()) {
        std::error_code ignored;
        std::filesystem::create_directories(cache_, ignored);
        const auto path = cache_ / (sha256(text) + ".bin");
        auto partial = path;
        partial += ".part";
        std::ofstream file(partial, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(embedding.data()), kTextWidth * 4);
        file.close();
        if (file) std::filesystem::rename(partial, path, ignored);
    }
    for (Slot& slot : slots_)
        if (slot.text == text) {
            slot.embedding = embedding;
            slot.state = State::Ready;
        }
    // Kinds with nothing to borrow until now may borrow this.
    for (int i = 0; i < kKinds; ++i)
        if (slots_[i].state == State::Missing) resolve(&slots_[i], static_cast<Kind>(i));
}

EncoderFiles findTextEncoder(const std::filesystem::path& directory) {
    std::error_code ignored;
    EncoderFiles files;
    for (const bool compact : {false, true}) {
        const auto folder = directory / (compact ? "text_small" : "text_encoder");
        files.model = folder / (compact ? "text_small.onnx" : "llm2vec.onnx");
        files.tokenizer = folder / "tokenizer.bin";
        files.compact = compact;
        files.found = std::filesystem::exists(files.model, ignored) && std::filesystem::exists(files.tokenizer, ignored);
        if (files.found) break;
    }
    return files;
}

Baker::Baker(Options options, PromptBank* bank, Log log)
    : options_(std::move(options)), bank_(bank), log_(std::move(log)), thread_([this] { run(); }) {}

Baker::~Baker() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void Baker::wake() {
    {
        std::lock_guard lock(mutex_);
        poked_ = true;
    }
    wake_.notify_all();
}

std::string Baker::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}

Baker::Progress Baker::progress() const {
    std::lock_guard lock(mutex_);
    Progress now = progress_;
    if (now.stage != Progress::Stage::Idle) now.seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - stepBegan_).count();
    return now;
}

float Baker::Progress::fraction() const {
    if (stage == Stage::Idle || total <= 0) return 0;
    // A step with nothing to compare it to creeps toward its end and never
    // claims to be there; one that has been timed runs at that pace.
    const float pace = expected > 0 ? expected : 20.0f;
    const float step = std::min(expected > 0 ? seconds / pace : 1.0f - std::exp(-seconds / pace), 0.95f);
    // Loading comes before the first sentence and is counted as one more step.
    const float steps = static_cast<float>(total) + 1.0f;
    const float at = stage == Stage::Loading ? step : 1.0f + static_cast<float>(done) + step;
    return std::clamp(at / steps, 0.0f, 1.0f);
}

void Baker::run() {
    auto say = [this](std::string text, bool log) {
        if (log) log_(text);
        std::lock_guard lock(mutex_);
        status_ = std::move(text);
    };
    Tokenizer tokenizer;
    std::string error;
    std::error_code ignored;
    if (!std::filesystem::exists(options_.model, ignored)) {
        say("the text encoder was not found: new sentences have to be baked with tools/bake_prompts.py", true);
        return;
    }
    if (!tokenizer.load(options_.tokenizer, &error)) {
        say("the text encoder's tokeniser could not be read: " + error, true);
        return;
    }
    available_ = true;
    say("idle", false);
    TextEncoder encoder;
    std::string failedText;
    for (;;) {
        std::string text;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || poked_; });
            if (stop_) return;
            poked_ = false;
        }
        int done = 0;
        auto step = [&](Progress::Stage stage, const std::string& sentence) {
            std::lock_guard lock(mutex_);
            const auto now = std::chrono::steady_clock::now();
            // The step that ends here is the measure of the next one like it.
            const float took = std::chrono::duration<float>(now - stepBegan_).count();
            if (progress_.stage == Progress::Stage::Loading && stage == Progress::Stage::Encoding) loadSeconds_ = took;
            if (progress_.stage == Progress::Stage::Encoding && stage != Progress::Stage::Loading) encodeSeconds_ = took;
            stepBegan_ = now;
            progress_.stage = stage;
            progress_.done = done;
            progress_.total = stage == Progress::Stage::Idle ? 0 : std::max(progress_.total, done + bank_->pendingCount());
            progress_.expected = stage == Progress::Stage::Loading ? loadSeconds_ : encodeSeconds_;
            progress_.text = sentence;
        };
        while (!stop_ && bank_->pending(&text) && text != failedText) {
            working_ = true;
            const auto begin = std::chrono::steady_clock::now();
            if (!encoder.loaded()) {
                step(Progress::Stage::Loading, text);
                say("loading the text encoder", false);
                if (!encoder.load(options_.model, options_.library, options_.cpuThreads)) {
                    step(Progress::Stage::Idle, {});
                    say(encoder.status(), true);
                    available_ = false;
                    working_ = false;
                    return;
                }
            }
            step(Progress::Stage::Encoding, text);
            say("encoding: " + text, false);
            std::vector<std::int64_t> ids;
            std::vector<float> pool, embedding;
            if (tokenizer.encode(text, &ids, &pool) && encoder.encode(ids, pool, &embedding)) {
                bank_->store(text, embedding);
                ++baked_;
                ++done;
                lastSeconds_ = std::chrono::duration<float>(std::chrono::steady_clock::now() - begin).count();
                log_("baked the sentence \"" + text + "\" in " + std::to_string(static_cast<int>(lastSeconds_ * 10) / 10.0f).substr(0, 5) + " s on the CPU");
            } else {
                failedText = text;  // not again until something else changes
                say("a sentence could not be encoded: " + (ids.empty() ? std::string("it is empty or too long") : encoder.status()), true);
            }
        }
        // Gigabytes: not kept for a sentence that may never come.
        step(Progress::Stage::Idle, {});
        encoder.unload();
        working_ = false;
        if (failedText.empty()) say("idle", false);
    }
}

}  // namespace iw
