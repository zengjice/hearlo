#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hearlo {

struct EffectAudioBlock {
    uint64_t offset, sourceStart, frames, callbackHostTime, revision, gainHostTime;
    bool enabled;
};
struct EffectDeviceBlock { uint64_t offset, deviceStart, frames, callbackHostTime; };
enum class EffectDecisionStatus : uint32_t { accepted, expired, invalid, staleStream, staleConfig };
struct EffectDecision {
    uint64_t epoch, revision, start, end, captured, played;
    float gain;
    EffectDecisionStatus status;
    uint32_t releaseFrames = 0;
    bool decibelFade = false;
    bool instantMute = false;
    uint32_t attackFrames = 0;
};
struct EffectModelEvent {
    uint64_t epoch = 0, revision = 0, generation = 0, first = 0, next = 0;
    uint64_t sourceStart = 0, sourceEnd = 0, requestID = 0, roundTripUS = 0, serviceUS = 0, consumerUS = 0;
    uint64_t hostTime = 0;
    uint32_t kind = 0, state = 0, spans = 0;
    bool mapped = false, error = false;
};

// Three independent producers own audio/decisions, device output and model events.
// Buffers are allocated off the real-time threads and read only after detachment.
struct EffectSampleData {
    static constexpr uint32_t seconds = 20, dspRate = 48000;
    static constexpr size_t maxBlocks = 8192, maxEvents = 16384;
    const uint32_t deviceRate, channels, limit;
    std::vector<float> original, processed, gains, deviceOutput;
    std::vector<EffectAudioBlock> audioBlocks;
    std::vector<EffectDeviceBlock> deviceBlocks;
    std::vector<EffectDecision> decisions;
    std::vector<EffectModelEvent> modelEvents;
    uint64_t audioFrames = 0, deviceFrames = 0;
    size_t audioBlockCount = 0, deviceBlockCount = 0, decisionCount = 0, modelEventCount = 0;
    std::atomic<uint64_t> publishedFrames{0};
    std::atomic<bool> overflow{false};

    EffectSampleData(uint32_t rate, uint32_t count, uint32_t maxSeconds = seconds)
        : deviceRate(rate), channels(count), limit(dspRate * maxSeconds) {
        if (!rate || rate > 48000 || !count || count > 2 || !maxSeconds || maxSeconds > seconds)
            throw std::invalid_argument("Invalid effect sample format");
        original.resize(limit * 2); processed.resize(limit * 2); gains.resize(limit);
        deviceOutput.resize(static_cast<size_t>(rate) * maxSeconds * count);
        audioBlocks.resize(maxBlocks); deviceBlocks.resize(maxBlocks);
        decisions.resize(maxEvents); modelEvents.resize(maxEvents);
    }
    void audio(const float* before, const float* after, const float* gain, uint32_t frames,
               int64_t sourceStart, uint64_t hostTime, uint64_t revision, bool enabled, uint64_t gainHostTime=0) noexcept {
        const uint32_t skip = static_cast<uint32_t>(std::min<int64_t>(frames, std::max<int64_t>(0, -sourceStart)));
        const auto count = std::min<uint64_t>(frames - skip, limit - audioFrames);
        if (!count) return;
        if (audioBlockCount == maxBlocks) { overflow.store(true); return; }
        std::copy_n(before + skip * 2, count * 2, original.data() + audioFrames * 2);
        std::copy_n(after + skip * 2, count * 2, processed.data() + audioFrames * 2);
        std::copy_n(gain + skip, count, gains.data() + audioFrames);
        audioBlocks[audioBlockCount++] = {audioFrames, static_cast<uint64_t>(sourceStart + skip), count, hostTime, revision, gainHostTime, enabled};
        audioFrames += count; publishedFrames.store(audioFrames);
    }
    void device(const float* stereo, uint32_t frames, uint64_t start, uint64_t hostTime) noexcept {
        const auto count = std::min<uint64_t>(frames, deviceOutput.size() / channels - deviceFrames);
        if (!count) return;
        if (deviceBlockCount == maxBlocks) { overflow.store(true); return; }
        auto* output = deviceOutput.data() + deviceFrames * channels;
        if (channels == 2) std::copy_n(stereo, count * 2, output);
        else for (uint64_t i = 0; i < count; ++i) output[i] = .5f * stereo[i * 2] + .5f * stereo[i * 2 + 1];
        deviceBlocks[deviceBlockCount++] = {deviceFrames, start, count, hostTime};
        deviceFrames += count;
    }
    void decision(const EffectDecision& value) noexcept {
        if (decisionCount == maxEvents) { overflow.store(true); return; }
        decisions[decisionCount++] = value;
    }
    void model(const EffectModelEvent& value) noexcept {
        if (modelEventCount == maxEvents) { overflow.store(true); return; }
        modelEvents[modelEventCount++] = value;
    }
};

class EffectSample {
public:
    class Access {
    public:
        explicit Access(EffectSample& owner) noexcept : owner_(owner) {
            if (!owner_.active_.load()) return;
            owner_.readers_.fetch_add(1); entered_ = true;
            data = owner_.active_.load();
        }
        ~Access() { if (entered_) owner_.readers_.fetch_sub(1); }
        Access(const Access&) = delete;
        EffectSampleData* data = nullptr;
    private:
        EffectSample& owner_;
        bool entered_ = false;
    };
    // Control-thread only. Audio callbacks never allocate, lock or write files.
    void start(std::unique_ptr<EffectSampleData> data) {
        if (owned_) throw std::logic_error("Effect sample already active");
        owned_ = std::move(data); active_.store(owned_.get());
    }
    std::unique_ptr<EffectSampleData> rotate(std::unique_ptr<EffectSampleData> next) {
        auto previous = std::move(owned_);
        owned_ = std::move(next);
        active_.store(owned_.get());
        while (readers_.load()) std::this_thread::yield();
        return previous;
    }
    std::unique_ptr<EffectSampleData> stop() {
        active_.store(nullptr);
        while (readers_.load()) std::this_thread::yield();
        return std::move(owned_);
    }
    bool active() const { return active_.load() != nullptr; }
    uint64_t frames() const { return owned_ ? owned_->publishedFrames.load() : 0; }
    bool full() const { return owned_ && (owned_->publishedFrames.load() >= owned_->limit || owned_->overflow.load()); }
    bool overflowed() const { return owned_ && owned_->overflow.load(); }
private:
    std::unique_ptr<EffectSampleData> owned_;
    std::atomic<EffectSampleData*> active_{nullptr};
    std::atomic<uint32_t> readers_{0};
};
}
