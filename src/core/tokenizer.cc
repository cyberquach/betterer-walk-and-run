// Llama 3's byte-level BPE and LLM2Vec's framing of a sentence, read from
// tokenizer.bin. The reference is tools/bake_prompts.py, which is checked
// against the real pipeline; this follows it line by line.
#include <cstring>
#include <fstream>
#include <unordered_map>

#include "iw/prompts.h"

namespace iw {
namespace {
struct Ranges {
    std::vector<std::uint32_t> first, last;
    bool has(std::uint32_t c) const {
        const auto it = std::upper_bound(first.begin(), first.end(), c);
        return it != first.begin() && c <= last[static_cast<size_t>(it - first.begin()) - 1];
    }
};
// A string as code points, each with the bytes it came from.
struct Text {
    std::vector<std::uint32_t> code;
    std::vector<std::string> bytes;
    explicit Text(const std::string& s) {
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            if (i + n > s.size()) n = 1;
            std::uint32_t v = n == 1 ? c : c & (0xFF >> (n + 1));
            for (int k = 1; k < n; ++k) v = (v << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
            code.push_back(v);
            bytes.push_back(s.substr(i, n));
            i += n;
        }
    }
    size_t size() const { return code.size(); }
    std::string range(size_t a, size_t b) const {
        std::string out;
        for (size_t i = a; i < b; ++i) out += bytes[i];
        return out;
    }
};
}  // namespace

struct Tokenizer::Impl {
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>> merges;  // pair -> rank, merged
    std::array<std::int64_t, 256> byteId{};
    std::unordered_map<std::string, std::int64_t> added;
    Ranges letters, numbers, space, stripSpace;
    std::uint32_t flags = 0, countCap = 0, firstAdded = 0, fixedPrefix = 0;
    std::string glue;

    bool newline(std::uint32_t c) const { return c == '\r' || c == '\n'; }
    // Where the piece beginning at `i` ends: the pre-tokeniser's regex, by hand.
    size_t pieceEnd(const Text& s, size_t i) const {
        const size_t n = s.size();
        const std::uint32_t c = s.code[i];
        auto fold = [&](size_t k) -> std::uint32_t {
            if (k >= n) return 0;
            const std::uint32_t v = s.code[k];
            if (v == 0x17F) return 's';
            return v >= 'A' && v <= 'Z' ? v + 32 : v;
        };
        if (c == '\'') {
            static constexpr const char* tails[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            for (const char* tail : tails) {
                const size_t length = std::strlen(tail);
                bool match = true;
                for (size_t k = 0; k < length; ++k) match = match && fold(i + 1 + k) == static_cast<std::uint32_t>(tail[k]);
                if (match) return i + 1 + length;
            }
        }
        size_t j = i;
        if (!letters.has(c) && !newline(c) && !numbers.has(c)) j = i + 1;
        if (j < n && letters.has(s.code[j])) {
            while (j < n && letters.has(s.code[j])) ++j;
            return j;
        }
        if (numbers.has(c)) {
            j = i;
            while (j < n && j < i + 3 && numbers.has(s.code[j])) ++j;
            return j;
        }
        auto other = [&](size_t k) { return k < n && !space.has(s.code[k]) && !letters.has(s.code[k]) && !numbers.has(s.code[k]); };
        j = c == ' ' ? i + 1 : i;
        if (other(j)) {
            while (other(j)) ++j;
            while (j < n && newline(s.code[j])) ++j;
            return j;
        }
        j = i;
        while (j < n && space.has(s.code[j])) ++j;
        for (size_t k = j; k-- > i;)
            if (newline(s.code[k])) return k + 1;
        if (j == n) return j;
        if (j - i >= 2) return j - 1;
        return std::max(j, i + 1);
    }
    void bpe(const std::string& piece, std::vector<std::int64_t>* out) const {
        std::vector<std::int64_t> ids;
        for (unsigned char b : piece) ids.push_back(byteId[b]);
        while (ids.size() > 1) {
            std::uint32_t best = 0xFFFFFFFFu, merged = 0;
            std::int64_t left = 0, right = 0;
            for (size_t k = 0; k + 1 < ids.size(); ++k) {
                const auto it = merges.find(static_cast<std::uint64_t>(ids[k]) << 32 | static_cast<std::uint64_t>(ids[k + 1]));
                if (it != merges.end() && it->second.first < best) best = it->second.first, merged = it->second.second, left = ids[k], right = ids[k + 1];
            }
            if (best == 0xFFFFFFFFu) break;
            std::vector<std::int64_t> next;
            for (size_t k = 0; k < ids.size();) {
                if (k + 1 < ids.size() && ids[k] == left && ids[k + 1] == right) next.push_back(merged), k += 2;
                else next.push_back(ids[k]), k += 1;
            }
            ids = std::move(next);
        }
        out->insert(out->end(), ids.begin(), ids.end());
    }
    // Special tokens written out in the text are matched first, then pieces, then BPE.
    std::vector<std::int64_t> tokens(const std::string& text) const {
        std::vector<std::int64_t> ids;
        auto flush = [&](size_t a, size_t b) {
            const Text segment(text.substr(a, b - a));
            for (size_t k = 0; k < segment.size();) {
                const size_t e = pieceEnd(segment, k);
                bpe(segment.range(k, e), &ids);
                k = e;
            }
        };
        size_t start = 0, i = 0;
        while (i < text.size()) {
            if (text.compare(i, 2, "<|") == 0) {
                const size_t close = text.find("|>", i);
                if (close != std::string::npos) {
                    const auto it = added.find(text.substr(i, close + 2 - i));
                    if (it != added.end()) {
                        flush(start, i);
                        ids.push_back(it->second);
                        i = start = close + 2;
                        continue;
                    }
                }
            }
            ++i;
        }
        flush(start, text.size());
        return ids;
    }
    std::string strip(const std::string& text, bool leading, bool trailing) const {
        const Text t(text);
        size_t a = 0, b = t.size();
        while (leading && a < b && stripSpace.has(t.code[a])) ++a;
        while (trailing && b > a && stripSpace.has(t.code[b - 1])) --b;
        return t.range(a, b);
    }
    std::vector<std::string> words(const std::string& text) const {
        const Text t(text);
        std::vector<std::string> out;
        std::string current;
        for (size_t i = 0; i < t.size(); ++i) {
            if (stripSpace.has(t.code[i])) {
                if (!current.empty()) out.push_back(current);
                current.clear();
            } else {
                current += t.bytes[i];
            }
        }
        if (!current.empty()) out.push_back(current);
        return out;
    }
};

bool Tokenizer::load(const std::filesystem::path& path, std::string* error) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        vocab_.clear();
        impl_.reset();
        return false;
    };
    std::ifstream file(path, std::ios::binary);
    if (!file) return fail("tokenizer.bin is missing");
    std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    size_t o = 8;
    bool ok = data.size() > 16 && data.compare(0, 8, "IWTK0001") == 0;
    auto u32 = [&]() -> std::uint32_t {
        std::uint32_t v = 0;
        if (o + 4 > data.size()) return ok = false, 0;
        std::memcpy(&v, data.data() + o, 4);
        o += 4;
        return v;
    };
    auto bytes = [&]() -> std::string {
        std::uint16_t n = 0;
        if (o + 2 > data.size()) return ok = false, std::string();
        std::memcpy(&n, data.data() + o, 2);
        o += 2;
        if (o + n > data.size()) return ok = false, std::string();
        o += n;
        return data.substr(o - n, n);
    };
    auto ids = [&]() {
        std::vector<std::int64_t> out;
        const std::uint32_t n = u32();
        for (std::uint32_t i = 0; i < n && ok; ++i) out.push_back(u32());
        return out;
    };
    if (!ok) return fail("tokenizer.bin is not a tokeniser file");
    auto impl = std::make_shared<Impl>();
    const std::uint32_t count = u32();
    if (!ok || count > 1000000) return fail("tokenizer.bin is damaged");
    vocab_.clear();
    vocab_.reserve(count);
    for (std::uint32_t i = 0; i < count && ok; ++i) vocab_.push_back(bytes());
    const std::uint32_t merges = u32();
    if (!ok || merges > 4000000) return fail("tokenizer.bin is damaged");
    impl->merges.reserve(merges);
    for (std::uint32_t rank = 0; rank < merges && ok; ++rank) {
        const std::uint64_t left = u32(), right = u32();
        const std::uint32_t merged = u32();
        impl->merges.emplace(left << 32 | right, std::make_pair(rank, merged));
    }
    prefix_ = ids();
    suffix_ = ids();
    poolPrefix_ = u32();
    poolSuffix_ = u32();
    maxTokens_ = u32();
    impl->flags = u32();
    impl->countCap = u32();
    impl->firstAdded = u32();
    impl->fixedPrefix = u32();
    impl->glue = bytes();
    for (Ranges* ranges : {&impl->letters, &impl->numbers, &impl->space, &impl->stripSpace}) {
        const std::uint32_t n = u32();
        for (std::uint32_t i = 0; i < n && ok; ++i) {
            ranges->first.push_back(u32());
            ranges->last.push_back(u32());
        }
    }
    if (!ok || impl->fixedPrefix > prefix_.size() || impl->firstAdded > vocab_.size()) return fail("tokenizer.bin is damaged");
    impl->byteId.fill(-1);
    for (std::uint32_t i = 0; i < impl->firstAdded; ++i)
        if (vocab_[i].size() == 1) impl->byteId[static_cast<unsigned char>(vocab_[i][0])] = i;
    for (std::int64_t id : impl->byteId)
        if (id < 0) return fail("tokenizer.bin has no token for some byte");
    for (std::uint32_t i = impl->firstAdded; i < vocab_.size(); ++i) impl->added[vocab_[i]] = i;
    impl_ = std::move(impl);
    return true;
}

std::vector<std::int64_t> Tokenizer::tokens(const std::string& text) const { return impl_ ? impl_->tokens(text) : std::vector<std::int64_t>(); }

bool Tokenizer::encode(const std::string& prompt, std::vector<std::int64_t>* ids, std::vector<float>* pool) const {
    ids->clear();
    pool->clear();
    if (!impl_) return false;
    // LLM2Vec shortens a long sentence by keeping a proportional number of its words.
    std::string text = prompt;
    auto counted = [&] { return std::min<size_t>(impl_->tokens(text).size(), impl_->countCap); };
    for (size_t count = counted(); count > maxTokens_; count = counted()) {
        const auto words = impl_->words(text);
        const size_t keep = static_cast<size_t>(static_cast<double>(words.size()) * (static_cast<double>(maxTokens_) / static_cast<double>(count)));
        text.clear();
        for (size_t i = 0; i < keep && i < words.size(); ++i) text += (i ? " " : "") + words[i];
    }
    text = impl_->strip(text, impl_->flags & 2, impl_->flags & 1);
    ids->assign(prefix_.begin(), prefix_.begin() + impl_->fixedPrefix);
    const auto body = impl_->tokens(impl_->glue + text);
    ids->insert(ids->end(), body.begin(), body.end());
    ids->insert(ids->end(), suffix_.begin(), suffix_.end());
    const size_t own = impl_->tokens(text).size();
    if (ids->size() < own + suffix_.size()) return false;
    const size_t before = ids->size() - own - suffix_.size();
    pool->assign(before, static_cast<float>(poolPrefix_));
    pool->insert(pool->end(), own, 1.0f);
    pool->insert(pool->end(), suffix_.size(), static_cast<float>(poolSuffix_));
    return true;
}

}  // namespace iw
