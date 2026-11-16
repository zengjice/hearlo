#pragma once

#include "AnalysisFeed.hpp"
#include "DelayLine.hpp"
#include "RateConverter.hpp"
#include "SPSCQueue.hpp"
#include <array>
#include <atomic>
#include <cstdint>

namespace hearlo {

enum class PlaybackFault : uint32_t { none, callbackSize, inputOverflow, outputUnderflow, outputOverflow, conversion };
enum class PlaybackRead { empty, processed, failed };
struct PlaybackStatistics {
    uint64_t capturedFrames, normalizedFrames, generatedFrames, playedFrames;
    PlaybackFault fault;
};

// One callback exchanges device PCM; one worker owns all conversion and DSP.
// The output starts with exactly one callback block of silence. A missed deadline
// is a route fault: callers must stop/recreate the route, never grow the buffer.
class PlaybackFeed {
public:
    static constexpr uint32_t maxFrames = 960;
    static void validateCallback(uint32_t deviceRate, uint32_t frames);
    PlaybackFeed(uint32_t deviceRate, uint32_t callbackFrames, uint32_t delayFrames,
                 AnalysisFeed* analysis = nullptr, uint64_t streamEpoch = 1);
    // Input and output must not overlap; output has room for frames * 2 samples.
    bool exchange(const float* input, float* output, uint32_t frames, uint64_t callbackHostTime = 0) noexcept;
    // Worker only; the timestamp belongs to the next block process() will consume.
    bool pendingHostTime(uint64_t& time) const noexcept;
    // Worker-only split: prepare submits real normalized input once; render commits
    // output after the detector has had time within the existing callback period.
    PlaybackRead prepare() noexcept;
    PlaybackRead render() noexcept;
    PlaybackRead process() noexcept;
    bool hasAnalysis() const noexcept { return analysis_ != nullptr; }
    PlaybackStatistics statistics() const noexcept;
    // Worker-only trace of the latest normalized output block, including ramps and bypass.
    const std::array<float, maxFrames + 128>& appliedGains() const noexcept { return appliedGains_; }
    AppliedGainStatistics appliedGainStatistics() const noexcept { return line_.appliedGainStatistics(); }
    // One analysis-worker producer; playback applies epoch, revision and expiry checks.
    bool submitDetection(const DetectionSpan& span) noexcept { return line_.submit(span); }
    void setProcessingEnabled(bool enabled) noexcept { line_.setEnabled(enabled); }
    void setConfigRevision(uint64_t revision) noexcept { line_.setConfigRevision(revision); }
    DelayStatistics detectionStatistics() const noexcept { return line_.statistics(); }
    EffectSample effectSample;

private:
    struct Block { std::array<float, maxFrames * 2> samples{}; uint64_t callbackHostTime = 0; };
    class OutputRing {
    public:
        bool write(const float* samples, uint32_t frames) noexcept;
        bool read(float* samples, uint32_t frames) noexcept;
    private:
        static constexpr uint64_t capacity = 8192;
        std::array<float, capacity * 2> samples_{};
        std::atomic<uint64_t> write_{0}, read_{0};
    };
    void fail(PlaybackFault fault) noexcept;
    const uint32_t callbackFrames_;
    RateConverter capture_, output_;
    DelayLine line_;
    AnalysisFeed* analysis_;
    bool prepared_ = false;
    uint32_t preparedFrames_ = 0;
    uint64_t preparedHostTime_ = 0;
    SPSCQueue<Block, 5> inputQueue_;
    OutputRing outputQueue_;
    std::array<float, (maxFrames + 128) * 2> normalized_{}, processed_{}, converted_{};
    std::array<float, (maxFrames + 128) * 2> original_{};
    std::array<float, maxFrames + 128> appliedGains_{};
    std::atomic<PlaybackFault> fault_{PlaybackFault::none};
    std::atomic<uint64_t> captured_{0}, normalizedFrames_{0}, generated_{0}, played_{0};
};

}
