#pragma once

#include "DetectorClient.hpp"
#include "DetectorPacketBuffer.hpp"
#include "DetectorWarmup.hpp"
#include "../Shared/ProcessingStrength.hpp"
#include "hearlo/PlaybackFeed.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>

namespace hearlo {

enum class DetectorState { disabled, configuring, ready, failed, warming, idle };
struct DetectorBacklogSnapshot {
    uint64_t failureCount = 0, pendingBlocks = 0, pollGapUs = 0, previousWaitUs = 0;
    uint64_t requests = 0, completed = 0, pendingRequests = 0;
    bool waitedForDetector = false, clientReady = false;
};
struct DetectorStatistics {
    std::atomic<DetectorState> state{DetectorState::disabled};
    std::atomic<uint64_t> requests{0}, completed{0}, submittedSpans{0}, unmappedSpans{0}, failures{0};
    std::atomic<uint64_t> backpressurePauses{0}, backpressureRecoveries{0}, backpressureAborts{0};
    std::atomic<uint64_t> silencePauses{0}, silenceResumes{0};
    const std::shared_ptr<DetectorRequestMetrics> requestTiming = std::make_shared<DetectorRequestMetrics>();
    const std::shared_ptr<ProcessResourceMailbox> resources = std::make_shared<ProcessResourceMailbox>();
    std::string errorMessage() const;
    void clearError();
    void fail(const std::string& message);
    void recordBacklog(const DetectorBacklogSnapshot& value);
    DetectorBacklogSnapshot backlogSnapshot() const;
private:
    mutable std::mutex mutex_;
    std::string error_;
    DetectorBacklogSnapshot backlog_;
};

// Lives entirely on the analysis worker, inside its autorelease pools. Destroy
// before PlaybackFeed; asynchronous XPC replies never retain either audio feed.
class DetectorPipeline {
public:
    DetectorPipeline(AnalysisFeed& analysis, PlaybackFeed& playback, DetectorStatistics& statistics,
                     float threshold, uint64_t configRevision = 1,
                     float gain = processingGain(ProcessingStrength::strong),
                     std::shared_ptr<AnalysisWake> wake = {}, bool qwen = false);
    ~DetectorPipeline();
    void poll(uint64_t previousWaitUs = 0, bool waitedForDetector = false);
    bool canRead() const;
    void consume(const AnalysisChunk& chunk);

private:
    void fail(const std::string& message);
    AnalysisFeed& analysis_;
    PlaybackFeed& playback_;
    DetectorStatistics& statistics_;
    const uint64_t revision_;
    const float playbackGain_;
    const uint32_t attackFrames_;
    const uint32_t releaseFrames_;
    const FadeCurve fadeCurve_;
    uint64_t droppedFramesSeen_;
    DetectorClient client_;
    DetectorPacketBuffer packets_;
    DetectorWarmup warmup_;
    bool backpressured_ = false;
    static constexpr uint32_t silenceSamples = 16000;
    uint32_t silentSamples_ = silenceSamples;
    uint64_t silenceGeneration_ = 0;
    uint64_t resumeAfterFrame_ = 0;
    std::chrono::steady_clock::time_point lastPoll_{};
};

}
