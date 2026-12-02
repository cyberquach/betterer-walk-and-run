// The sentences the model is steered by: one for every kind of movement the
// body is generated in. Each is the player's to change.
//
// The model does not read a sentence but its embedding, 4096 values from a
// large language model. Embeddings are kept on disk under the SHA-256 of
// the sentence, so each sentence is encoded once: beforehand by
// tools/bake_prompts.py, or in the game, on the CPU, by the Baker below,
// with the small encoder the mod comes with or the big one it was distilled
// from.
#pragma once
#include <chrono>
#include <array>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "iw/ardy.h"
#include "iw/runtime.h"

namespace iw {

enum class Kind : int {
    Stand, Turn, Walk, WalkBack, WalkLeft, WalkRight, StairsUp, StairsDown, Run, RunBack, RunLeft, RunRight,
    SneakStand, SneakTurn, Sneak, SneakBack, SneakLeft, SneakRight, SneakRun,
    Count
};
inline constexpr int kKinds = static_cast<int>(Kind::Count);

struct KindInfo {
    const char* key;     // the name in the INI file
    const char* label;   // for the settings page
    const char* prompt;  // the sentence it starts out with
};
const KindInfo& kindInfo(Kind kind);

std::string sha256(const std::string& text);
// Trimmed, runs of spaces made one: what is encoded and what the cache is keyed by.
std::string tidyPrompt(const std::string& text);

class PromptBank {
public:
    enum class State { Ready, Waiting, Fallback, Missing };
    PromptBank();
    // Where embeddings are kept: `shipped` is read, `cache` read and written.
    void setDirectories(const std::filesystem::path& shipped, const std::filesystem::path& cache);
    // Changing a sentence looks its embedding up on disk; one not found
    // there waits for the Baker, and until then the kind is generated with
    // the embedding it had, or its starting sentence's.
    void setText(Kind kind, const std::string& text);
    std::string text(Kind kind) const;
    State state(Kind kind) const;
    // Copies the 4096 values the kind is generated with now. False when there are none.
    bool embedding(Kind kind, float* out) const;
    // A sentence waiting to be encoded, if any.
    bool pending(std::string* text) const;
    int pendingCount() const;
    // An embedding for `text`, however it was made: kept on disk and given
    // to every kind that uses that sentence.
    void store(const std::string& text, const std::vector<float>& embedding);
    // Looks again for embeddings on disk (after baking outside the game).
    void rescan();

private:
    struct Slot {
        std::string text;                // tidied
        std::vector<float> embedding;    // of `text` when state is Ready, else of what came before
        State state = State::Missing;
    };
    bool read(const std::string& text, std::vector<float>* out) const;
    void resolve(Slot* slot, Kind kind);
    mutable std::mutex mutex_;
    std::array<Slot, kKinds> slots_;
    std::filesystem::path shipped_, cache_;
};

// Llama 3's tokeniser, from tokenizer.bin (written by tools/export_text_encoder.py).
class Tokenizer {
public:
    bool load(const std::filesystem::path& path, std::string* error = nullptr);
    bool loaded() const { return !vocab_.empty(); }
    // The model's inputs for one sentence: every token, and which of them are pooled.
    bool encode(const std::string& prompt, std::vector<std::int64_t>* ids, std::vector<float>* pool) const;
    // The sentence's own tokens only.
    std::vector<std::int64_t> tokens(const std::string& text) const;

private:
    void word(const std::string& piece, std::vector<std::int64_t>* out) const;
    std::vector<std::string> vocab_;
    struct Impl;
    std::shared_ptr<Impl> impl_;
    std::vector<std::int64_t> prefix_, suffix_;
    std::uint32_t poolPrefix_ = 0, poolSuffix_ = 0, maxTokens_ = 0;
};

// The text encoder's files under the mod's directory. The mod comes with a
// small encoder made for ARDY alone (text_small/text_small.onnx, distilled
// from the big one by tools/distill). The encoder ARDY was trained with,
// LLM2Vec on Llama 3 (text_encoder/llm2vec.onnx, 9 GB), is not packaged; it
// is used instead where it has been put there by hand. Both read the same
// tokens and give the same 4096 values.
struct EncoderFiles {
    std::filesystem::path model, tokenizer;
    bool compact = false;  // the small one (`small` is a macro in the Windows headers)
    bool found = false;
};
EncoderFiles findTextEncoder(const std::filesystem::path& directory);

// Encodes the bank's waiting sentences on its own thread, on the CPU. The
// encoder is loaded for the work and let go of when there is no more.
class Baker {
public:
    struct Options {
        std::filesystem::path model, tokenizer, library;
        int cpuThreads = 6;
    };
    using Log = std::function<void(const std::string&)>;
    Baker(Options options, PromptBank* bank, Log log);
    ~Baker();
    // There is something new to encode.
    void wake();
    bool available() const { return available_; }
    bool working() const { return working_; }
    std::uint64_t baked() const { return baked_; }
    float lastSeconds() const { return lastSeconds_; }
    std::string status() const;
    // How far the sentences waiting when the work began have got. The
    // encoder gives no sign of how far it is through loading or through a
    // sentence, so a step's share is the time it has taken against the time
    // the same step took last (`expected`, 0 while none has been timed).
    struct Progress {
        enum class Stage { Idle, Loading, Encoding } stage = Stage::Idle;
        int done = 0, total = 0;          // sentences
        float seconds = 0, expected = 0;  // of the step under way
        std::string text;                 // the sentence being encoded
        float fraction() const;           // of the whole batch, 0..1
    };
    Progress progress() const;

private:
    void run();
    Options options_;
    PromptBank* bank_;
    Log log_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::string status_;
    bool poked_ = false;
    std::atomic<bool> available_{false}, working_{false}, stop_{false};
    std::atomic<std::uint64_t> baked_{0};
    std::atomic<float> lastSeconds_{0};
    Progress progress_;  // under mutex_; `seconds` is filled in when asked
    std::chrono::steady_clock::time_point stepBegan_;
    float loadSeconds_ = 0, encodeSeconds_ = 0;  // how long each step took last
    std::thread thread_;
};

}  // namespace iw
