#pragma once

#include "SPSCQueue.hpp"
#include "EffectSample.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace hearlo {

enum class FadeCurve { amplitude, decibels, instant };

struct DetectionSpan {
    uint64_t streamEpoch;
    uint64_t configRevision;
    uint64_t startSample;
    uint64_t endSample;
    float gain;
    uint32_t releaseFrames = 0; // Zero uses the delay line default; carried with the revision.
    FadeCurve fadeCurve = FadeCurve::amplitude;
    uint32_t attackFrames = 0; // Zero uses the delay line default.
};

struct DelayStatistics {
    uint64_t capturedFrames;
    uint64_t playedFrames;
    uint64_t acceptedSpans;
    uint64_t expiredSpans;
    uint64_t rejectedSpans;
    uint64_t droppedSpans;
    uint64_t staleStreamSpans;
    uint64_t staleConfigSpans;
    uint64_t invalidSpans;
};

struct AppliedGainStatistics {
    uint64_t revision, frames, signalFrames, attenuatedFrames, deepFrames, acceptedSpans, expiredSpans;
};

// process() has a single real-time owner. submit() has one detector producer.
// reset() is only legal while both endpoints are stopped.
class DelayLine {
public:
    DelayLine(uint32_t sampleRate, uint32_t channels, uint32_t delayFrames,
              uint32_t attackFrames = 240, uint32_t releaseFrames = 480,
              FadeCurve fadeCurve = FadeCurve::amplitude);
    void reset(uint64_t streamEpoch, uint64_t configRevision) noexcept;
    bool submit(const DetectionSpan& span) noexcept;
    void setEnabled(bool enabled) noexcept;
    void setConfigRevision(uint64_t revision) noexcept;
    void process(const float* input, float* output, uint32_t frameCount) noexcept;
    void process(const float* input, float* output, uint32_t frameCount, float* appliedGains,
                 float* original = nullptr, EffectSampleData* sample = nullptr) noexcept;
    DelayStatistics statistics() const noexcept;
    AppliedGainStatistics appliedGainStatistics() const noexcept;
    uint32_t delayFrames() const noexcept { return delayFrames_; }
    bool lastBlockEnabled() const noexcept { return lastBlockEnabled_; } // Playback owner only.

private:
    void applyPending(uint64_t revision, EffectSampleData* sample) noexcept;
    uint32_t channels_;
    uint32_t delayFrames_;
    uint32_t capacity_;
    uint32_t attackFrames_;
    uint32_t releaseFrames_;
    uint32_t controlReleaseFrames_;
    FadeCurve fadeCurve_;
    std::vector<float> samples_;
    std::vector<float> gains_;
    std::vector<uint64_t> revisions_;
    SPSCQueue<DetectionSpan, 129> spans_;
    DetectionSpan envelope_{};
    uint64_t epoch_ = 0;
    uint64_t captured_ = 0;
    uint64_t playbackRevision_ = 0;
    uint32_t revisionReleaseFrames_ = 0, revisionRemaining_ = 0;
    float revisionStartGain_ = 1.0f, lastGain_ = 1.0f;
    float bypassMix_ = 1.0f;
    bool lastBlockEnabled_ = false;
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> revision_{0};
    std::atomic<uint64_t> publishedCaptured_{0};
    std::atomic<uint64_t> publishedPlayed_{0};
    std::atomic<uint64_t> accepted_{0};
    std::atomic<uint64_t> expired_{0};
    std::atomic<uint64_t> rejected_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> staleStream_{0};
    std::atomic<uint64_t> staleConfig_{0};
    std::atomic<uint64_t> invalid_{0};
    AppliedGainStatistics applied_{};
    std::atomic<uint64_t> appliedSequence_{0};
    std::array<std::atomic<uint64_t>, 7> publishedApplied_{};
};

}
