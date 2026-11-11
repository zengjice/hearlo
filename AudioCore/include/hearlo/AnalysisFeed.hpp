#pragma once

#include "AnalysisResampler.hpp"
#include "SPSCQueue.hpp"
#include <array>
#include <atomic>
#include <cstdint>

namespace hearlo {

struct AnalysisChunk {
    uint64_t streamEpoch;
    uint64_t generation;
    uint64_t sourceOrigin;
    uint64_t firstSample;
    uint32_t frames;
    std::array<float, 86> samples;
    bool inputSilent = false;
};

struct AnalysisFeedStatistics {
    uint64_t offeredFrames, queuedFrames, droppedFrames, skippedFrames;
    uint64_t processedFrames, analysisSamples, nonzeroSamples, segments;
};

enum class AnalysisRead { empty, skipped, ready };

// One callback producer and one worker consumer, on a fixed 48kHz stereo timeline.
// Recreate with a new streamEpoch only after both endpoints have stopped.
class AnalysisFeed {
public:
    using Notifier = void (*)(void*) noexcept;
    static constexpr uint32_t blockFrames = 256;
    static constexpr uint32_t queueBlocks = 16;
    static constexpr uint32_t queueFrames = blockFrames * queueBlocks;
    static constexpr uint32_t maxAgeFrames = 4800;
    // Configure before either endpoint starts; notification must not block the producer.
    explicit AnalysisFeed(uint64_t streamEpoch, Notifier notify = nullptr, void* context = nullptr)
        : epoch_(streamEpoch), resampler_(2), notify_(notify), notifyContext_(context) {}
    void submit(const float* stereo, uint32_t frames, uint64_t sourceStart) noexcept;
    AnalysisRead read(AnalysisChunk& chunk) noexcept;
    // Consumer only; discard the current bounded prefix and invalidate its mappings.
    void discardPending() noexcept;
    // Consumer only. Invalidate old mappings and start the next block with fresh history.
    void restartSegment() noexcept { resetPending_ = true; }
    // Consumer only; permits cancelling a slow detector before the fixed queue fills.
    size_t pendingFrames() const noexcept { return queue_.size(); }
    // Diagnostic units; a partial unit does not mean the frame queue is full.
    size_t pendingBlocks() const noexcept { return (pendingFrames() + blockFrames - 1) / blockFrames; }
    // Worker only. The generation prevents a delayed result from crossing a gap.
    bool mapInterval(uint64_t streamEpoch, uint64_t generation, uint64_t start, uint64_t end,
                     SourceInterval& result) const noexcept;
    AnalysisFeedStatistics statistics() const noexcept;

private:
    struct Block {
        uint64_t start;
        uint32_t frames;
        std::array<float, blockFrames * 2> samples;
    };
    struct Frame {
        // Preserve source gaps independently of producer callback boundaries.
        uint64_t start;
        std::array<float, 2> samples;
    };
    SPSCQueue<Frame, queueFrames + 1> queue_;
    uint64_t epoch_;
    AnalysisResampler resampler_;
    uint64_t generation_ = 0, origin_ = 0, expected_ = 0;
    bool resetPending_ = false;
    std::atomic<uint64_t> latestEnd_{0};
    std::atomic<uint64_t> offered_{0}, queued_{0}, dropped_{0}, skipped_{0};
    std::atomic<uint64_t> processed_{0}, samples_{0}, nonzero_{0}, segments_{0};
    const Notifier notify_;
    void* const notifyContext_;
};

}
