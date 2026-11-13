#include "DetectorPipeline.hpp"
#include <cmath>
#include <mach/mach_time.h>

namespace hearlo {

std::string DetectorStatistics::errorMessage() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

void DetectorStatistics::fail(const std::string& message) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = message;
    }
    failures.fetch_add(1);
    state.store(DetectorState::failed);
}

void DetectorStatistics::clearError() {
    std::lock_guard<std::mutex> lock(mutex_);
    error_.clear();
}

void DetectorStatistics::recordBacklog(const DetectorBacklogSnapshot& value) {
    std::lock_guard<std::mutex> lock(mutex_);
    backlog_ = value;
}

DetectorBacklogSnapshot DetectorStatistics::backlogSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return backlog_;
}

DetectorPipeline::DetectorPipeline(AnalysisFeed& analysis, PlaybackFeed& playback, DetectorStatistics& statistics,
                                   float threshold, uint64_t configRevision, float gain, std::shared_ptr<AnalysisWake> wake, bool qwen)
    : analysis_(analysis), playback_(playback), statistics_(statistics), revision_(configRevision),
      playbackGain_(gain), attackFrames_(processingAttackFrames(gain)),
      releaseFrames_(processingReleaseFrames(qwen, gain)),
      fadeCurve_(processingUsesDecibelFade(qwen, gain) ? FadeCurve::decibels : FadeCurve::amplitude),
      droppedFramesSeen_(analysis.statistics().droppedFrames),
      client_(threshold, gain == 0 ? processingGain(ProcessingStrength::strong) : gain,
              configRevision, statistics.requestTiming, statistics.resources, std::move(wake), qwen) {
    playback_.setProcessingEnabled(false);
    playback_.setConfigRevision(revision_);
    statistics_.clearError();
    statistics_.state.store(DetectorState::configuring);
}

DetectorPipeline::~DetectorPipeline() {
    playback_.setProcessingEnabled(false);
    playback_.setConfigRevision(revision_ + 1);
    if (backpressured_) statistics_.backpressureAborts.fetch_add(1);
    if (statistics_.state.load() != DetectorState::failed) statistics_.state.store(DetectorState::disabled);
}

void DetectorPipeline::fail(const std::string& message) {
    playback_.setProcessingEnabled(false);
    playback_.setConfigRevision(revision_ + 1);
    packets_.reset();
    statistics_.fail(message);
}

void DetectorPipeline::poll(uint64_t previousWaitUs, bool waitedForDetector) {
    if (statistics_.state.load() == DetectorState::failed) return;
    const auto now = std::chrono::steady_clock::now();
    const auto gap = lastPoll_.time_since_epoch().count() ?
        std::chrono::duration_cast<std::chrono::microseconds>(now - lastPoll_).count() : 0;
    lastPoll_ = now;
    const auto state = statistics_.state.load();
    const auto pending = analysis_.pendingFrames();
    const bool active = state == DetectorState::ready || state == DetectorState::warming;
    const bool full = active && pending >= AnalysisFeed::queueFrames;
    const auto dropped = analysis_.statistics().droppedFrames;
    const bool overflowed = active && dropped != droppedFramesSeen_;
    // Revoke gain before touching a full queue's reply, including an already returned one.
    if (full || overflowed) {
        playback_.setProcessingEnabled(false);
        playback_.setConfigRevision(revision_ + 1);
    }
    DetectorReply reply;
    const bool received = client_.takeReply(reply);
    if (received) {
        EffectSample::Access capture(playback_.effectSample);
        if (capture.data) {
            EffectModelEvent event;
            event.hostTime=mach_absolute_time();
            event.epoch=reply.streamEpoch; event.revision=reply.configRevision; event.generation=reply.generation;
            event.first=reply.firstSample; event.next=reply.nextSample; event.requestID=reply.requestID;
            event.roundTripUS=reply.roundTripUS; event.serviceUS=reply.serviceUS; event.consumerUS=reply.consumerUS;
            event.kind=1; event.state=static_cast<uint32_t>(state); event.spans=reply.count; event.error=!reply.error.empty();
            SourceInterval source{};
            event.mapped=analysis_.mapInterval(reply.streamEpoch,reply.generation,event.first,event.next,source);
            event.sourceStart=source.start; event.sourceEnd=source.end;
            capture.data->model(event);
            for (uint32_t i=0;i<reply.count;++i) {
                event.kind=2; event.first=reply.spans[i].startSample; event.next=reply.spans[i].endSample;
                source={}; event.mapped=analysis_.mapInterval(reply.streamEpoch,reply.generation,event.first,event.next,source);
                event.sourceStart=source.start; event.sourceEnd=source.end;
                capture.data->model(event);
            }
        }
    }
    if (received && !reply.error.empty()) { fail(reply.error); return; }
    if (overflowed || (active && pending >= AnalysisFeed::queueFrames / 2 && (full || !client_.ready()))) {
        if (!backpressured_) {
            playback_.setProcessingEnabled(false);
            playback_.setConfigRevision(revision_ + 1);
            resumeAfterFrame_ = playback_.detectionStatistics().capturedFrames;
            warmup_ = {};
            backpressured_ = true;
            statistics_.backpressurePauses.fetch_add(1);
            statistics_.state.store(DetectorState::warming);
        }
        if (overflowed || (full && !client_.ready())) {
            // Queue pressure is not an RPC failure. Skip old analysis while the
            // client's unchanged deadline still bounds an unresponsive service.
            analysis_.discardPending();
            packets_.reset();
            warmup_ = {};
            droppedFramesSeen_ = dropped;
            const auto blocks = (pending + AnalysisFeed::blockFrames - 1) / AnalysisFeed::blockFrames;
            statistics_.recordBacklog({statistics_.failures.load(), blocks, static_cast<uint64_t>(gap), previousWaitUs,
                statistics_.requests.load(), statistics_.completed.load(), statistics_.requestTiming->snapshot().pending,
                waitedForDetector, client_.ready()});
        }
        if (!client_.ready()) return;
    }
    if (received) {
        statistics_.completed.fetch_add(1);
        if (statistics_.state.load() == DetectorState::warming) {
            SourceInterval source{};
            if (!analysis_.mapInterval(reply.streamEpoch, reply.generation, reply.firstSample, reply.nextSample, source)) {
                warmup_ = {};
                return;
            }
            if (warmup_.observe(reply.streamEpoch, reply.generation, reply.firstSample, reply.nextSample) &&
                (!backpressured_ || (pending < AnalysisFeed::queueFrames / 2 &&
                 playback_.detectionStatistics().playedFrames >= resumeAfterFrame_))) {
                // All pre-pause audio has played before the old revision becomes valid again.
                playback_.setConfigRevision(revision_);
                statistics_.state.store(DetectorState::ready);
                playback_.setProcessingEnabled(true);
                if (backpressured_) {
                    statistics_.backpressureRecoveries.fetch_add(1);
                    backpressured_ = false;
                }
            }
            return;
        }
        for (uint32_t i = 0; i < reply.count; ++i) {
            const auto& span = reply.spans[i];
            SourceInterval source{};
            if (reply.configRevision != revision_ ||
                !analysis_.mapInterval(reply.streamEpoch, reply.generation, span.startSample, span.endSample, source)) {
                statistics_.unmappedSpans.fetch_add(1);
                continue;
            }
            const float appliedGain=playbackGain_ == 0 ? 0 : span.gain;
            if (!playback_.submitDetection({reply.streamEpoch, reply.configRevision, source.start, source.end, appliedGain, releaseFrames_, fadeCurve_, attackFrames_})) {
                fail("Playback decision queue is full");
                return;
            }
            statistics_.submittedSpans.fetch_add(1);
        }
    }
    if (statistics_.state.load() == DetectorState::configuring && client_.ready()) {
        statistics_.state.store(DetectorState::warming);
    }
}

bool DetectorPipeline::canRead() const {
    const auto state = statistics_.state.load();
    return (state != DetectorState::ready && state != DetectorState::warming && state != DetectorState::idle) || client_.ready();
}

void DetectorPipeline::consume(const AnalysisChunk& chunk) {
    // Loading/retry may wait for the OS to launch the service. Drain analysis
    // while retaining original playback; do not queue old audio for the model.
    const auto state = statistics_.state.load();
    if (state != DetectorState::ready && state != DetectorState::warming && state != DetectorState::idle) return;
    if (!chunk.streamEpoch || !chunk.generation || chunk.frames > chunk.samples.size())
        throw std::invalid_argument("Invalid analysis chunk");
    if (silenceGeneration_ && chunk.generation != silenceGeneration_ && state != DetectorState::idle)
        silentSamples_ = 0;
    silenceGeneration_ = chunk.generation;
    const bool silent = chunk.inputSilent && std::all_of(chunk.samples.begin(), chunk.samples.begin() + chunk.frames,
                                                       [](float sample) { return sample == 0; });
    silentSamples_ = silent ? std::min(silenceSamples, silentSamples_ + chunk.frames) : 0;
    if (state == DetectorState::idle) {
        if (silent) return;
        statistics_.silenceResumes.fetch_add(1);
        statistics_.state.store(DetectorState::warming);
    } else if (silentSamples_ >= silenceSamples) {
        playback_.setProcessingEnabled(false);
        playback_.setConfigRevision(revision_ + 1);
        packets_.reset();
        warmup_ = {};
        analysis_.restartSegment();
        if (backpressured_) {
            statistics_.backpressureAborts.fetch_add(1);
            backpressured_ = false;
        }
        statistics_.silencePauses.fetch_add(1);
        statistics_.state.store(DetectorState::idle);
        return;
    }
    if (!chunk.frames) return;
    packets_.append(chunk);
    if (!packets_.ready()) return;
    const auto packet = packets_.take();
    if (!client_.submit(packet.samples.data(), static_cast<uint32_t>(packet.samples.size()),
                        packet.streamEpoch, packet.generation, packet.firstSample)) {
        fail("Detector was not ready for the assembled packet");
        return;
    }
    statistics_.requests.fetch_add(1);
    EffectSample::Access capture(playback_.effectSample);
    if (capture.data) {
        EffectModelEvent event;
        event.hostTime=mach_absolute_time();
        event.epoch=packet.streamEpoch; event.revision=revision_; event.generation=packet.generation;
        event.first=packet.firstSample; event.next=packet.firstSample+packet.samples.size();
        event.state=static_cast<uint32_t>(state);
        SourceInterval source{};
        event.mapped=analysis_.mapInterval(event.epoch,event.generation,event.first,event.next,source);
        event.sourceStart=source.start; event.sourceEnd=source.end;
        capture.data->model(event);
    }
}

}
