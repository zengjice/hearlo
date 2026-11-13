#include "DetectorPipeline.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

struct Endpoint {
    float configuredGain = 0;
    bool hold = false, busy = false, returned = false, failed = false;
    uint64_t id = 0;
    uint64_t nowUs = 0, deadlineUs = 0;
    hearlo::DetectorReply reply;
    hearlo::DetectorRequestMetrics::ReplyTiming timing;
    std::shared_ptr<hearlo::DetectorRequestMetrics> metrics;
    void release(bool error = false) {
        require(busy, "The controlled reply must belong to an outstanding request");
        busy = false; returned = true;
        if (nowUs > deadlineUs) {
            reply.error = "Controlled 100ms request timeout";
            metrics->finish(hearlo::DetectorRequestMetrics::Outcome::timedOut, nowUs - deadlineUs + 100000);
        }
        else if (error) { reply.error = "Controlled service failure"; metrics->finish(hearlo::DetectorRequestMetrics::Outcome::failed, 1); }
        else timing = metrics->finishSuccess(id, 1, 1, 1);
    }
};
Endpoint* endpoint = nullptr;
}

// Link this deterministic endpoint instead of XPC; pipeline, mapping and playback
// are production code. The separate real-XPC probes cover transport deadlines.
namespace hearlo {
struct DetectorClient::Impl { Endpoint endpoint; uint64_t revision; };
DetectorClient::DetectorClient(float threshold, float gain, uint64_t revision,
                               std::shared_ptr<DetectorRequestMetrics> metrics,
                               std::shared_ptr<ProcessResourceMailbox> resources, std::shared_ptr<AnalysisWake> wake, bool qwen)
    : impl_(std::make_unique<Impl>()) {
    (void)threshold; (void)resources; (void)wake; (void)qwen;
    require(!endpoint && metrics != nullptr, "One controlled endpoint per test");
    impl_->revision = revision; impl_->endpoint.metrics = std::move(metrics); endpoint = &impl_->endpoint;
    endpoint->configuredGain = gain;
}
DetectorClient::~DetectorClient() {
    auto& e = impl_->endpoint;
    if (e.busy) e.metrics->finish(DetectorRequestMetrics::Outcome::cancelled, 1);
    if (e.returned && e.reply.error.empty()) e.metrics->settleReply(e.timing, false, 1);
    endpoint = nullptr;
}
bool DetectorClient::ready() const { const auto& e = impl_->endpoint; return !e.busy && !e.returned && !e.failed; }
bool DetectorClient::submit(const float*, uint32_t count, uint64_t epoch, uint64_t generation, uint64_t first) {
    if (!ready()) return false;
    auto& e = impl_->endpoint;
    e.reply = {}; e.reply.streamEpoch = epoch; e.reply.generation = generation;
    e.reply.configRevision = impl_->revision; e.reply.firstSample = first; e.reply.nextSample = first + count;
    e.busy = true; e.id = e.metrics->begin(); e.deadlineUs = e.nowUs + 100000;
    if (!e.hold) e.release();
    return true;
}
bool DetectorClient::takeReply(DetectorReply& reply) {
    auto& e = impl_->endpoint;
    if (e.busy && e.nowUs > e.deadlineUs) e.release();
    if (!e.returned) return false;
    if (e.reply.error.empty()) e.metrics->settleReply(e.timing, true, 1);
    else e.failed = true;
    reply = e.reply; e.returned = false;
    return true;
}
}

namespace {
constexpr uint32_t quantum = 256, delay = 4800;
float sample(uint64_t frame) { return .2f + static_cast<float>(frame % 101) * .0001f; }
struct Fixture {
    hearlo::AnalysisFeed analysis{1};
    std::unique_ptr<hearlo::PlaybackFeed> playback = std::make_unique<hearlo::PlaybackFeed>(48000, quantum, delay, &analysis);
    hearlo::DetectorStatistics stats;
    std::unique_ptr<hearlo::DetectorPipeline> pipeline = std::make_unique<hearlo::DetectorPipeline>(analysis, *playback, stats, .8f);
    std::vector<float> output;
    std::vector<float> inputHistory;
    uint64_t cursor = 0;
    void pump() {
        for (unsigned i = 0; i < 200; ++i) {
            endpoint->nowUs = cursor * 1000000 / 48000;
            pipeline->poll();
            if (!pipeline->canRead()) return;
            hearlo::AnalysisChunk chunk{};
            const auto state = analysis.read(chunk);
            if (state == hearlo::AnalysisRead::empty) return;
            if (state == hearlo::AnalysisRead::ready) pipeline->consume(chunk);
        }
        throw std::runtime_error("Controlled analysis failed to drain within its bound");
    }
    void tick(bool analyze = true, float amplitude = 1, bool opposite = false) {
        std::array<float, quantum * 2> input{}, block{};
        for (uint32_t i = 0; i < quantum; ++i) {
            input[i * 2] = amplitude * sample(cursor + i);
            input[i * 2 + 1] = (opposite ? -1 : -2) * input[i * 2];
        }
        inputHistory.insert(inputHistory.end(), input.begin(), input.end());
        require(playback->exchange(input.data(), block.data(), quantum), "Playback callback must retain its deadline");
        output.insert(output.end(), block.begin(), block.end());
        require(playback->process() == hearlo::PlaybackRead::processed, "Playback must process exactly one block");
        cursor += quantum;
        if (endpoint) endpoint->nowUs = cursor * 1000000 / 48000;
        if (analyze) pump();
    }
    explicit Fixture(bool warm = true) {
        if (!warm) return;
        for (unsigned i = 0; i < 40; ++i) tick();
        require(stats.state == hearlo::DetectorState::ready && endpoint && !endpoint->busy && !endpoint->returned,
                "Warmup must finish before exercising backlog");
    }
    void checkOriginalPCM() const {
        for (uint64_t i = 0; i < output.size(); ++i) {
            const auto offset = static_cast<uint64_t>(delay + quantum) * 2;
            require(output[i] == (i < offset ? 0 : inputHistory[i - offset]),
                    "Silence suspension must preserve every original playback sample and its fixed delay");
        }
        const auto p = playback->statistics();
        require(p.capturedFrames == cursor && p.normalizedFrames == cursor && p.generatedFrames == cursor &&
                p.playedFrames == cursor && p.fault == hearlo::PlaybackFault::none,
                "Silence suspension conserves the complete playback timeline");
    }
    void holdRequest() {
        endpoint->hold = true;
        for (unsigned i = 0; i < 5 && !endpoint->busy; ++i) tick();
        require(endpoint->busy, "A real pipeline packet must reach the controlled endpoint");
    }
    unsigned checkPCM(hearlo::SourceInterval allowed) const {
        unsigned lowered = 0;
        for (uint64_t frame = 0; frame < output.size() / 2; ++frame) {
            const float left = output[frame * 2], right = output[frame * 2 + 1];
            if (frame < delay + quantum) { require(left == 0 && right == 0, "Startup delay must stay fixed"); continue; }
            const uint64_t source = frame - delay - quantum;
            const float original = sample(source);
            require(right == -2 * left, "Both original channels must retain the same gain");
            if (source >= allowed.start && source < allowed.end) {
                require(left >= original * .125f && left <= original, "Gain cannot exceed its requested envelope");
                if (left < original * .8f) ++lowered;
            } else require(left == original, "All samples outside the eligible interval must remain bit exact");
        }
        const auto p = playback->statistics();
        require(p.capturedFrames == cursor && p.normalizedFrames == cursor && p.generatedFrames == cursor &&
                p.playedFrames == cursor && p.fault == hearlo::PlaybackFault::none, "Playback sample counts must be conserved");
        return lowered;
    }
};

void pressureUsesAudioFrames() {
    for (const uint32_t frames : {2047, 2048, 3841, 4095, 4096}) {
        Fixture f;
        f.holdRequest();
        require(f.analysis.pendingBlocks() == 0, "Controlled request starts with no queued audio");
        std::vector<float> input(frames * 2, .2f);
        f.analysis.submit(input.data(), frames, f.cursor);
        f.pipeline->poll();
        require(f.analysis.statistics().droppedFrames == 0, "Partial logical blocks fit the fixed frame budget");
        require(f.stats.failures == 0 && f.stats.state == (frames < 2048 ? hearlo::DetectorState::ready : hearlo::DetectorState::warming),
                "Half/full protection uses audio frames rather than rounded diagnostic units");
        require(f.stats.backpressurePauses == (frames >= 2048 ? 1u : 0u),
                "Half-capacity protection starts at exactly 2048 queued frames");
        require(f.analysis.statistics().skippedFrames == (frames == 4096 ? 4096u : 0u),
                "Only an actually full blocked queue skips its analysis prefix");
    }
}

enum class Case { idle, timely, partial, expired, oldEpoch, oldConfig, missing, fullReply, fullIdle, fullMissing, overflowReply, longPause, error, fullError };
void scenario(Case kind, unsigned backlog) {
    Fixture f;
    const bool idle = kind == Case::idle || kind == Case::fullIdle;
    if (!idle) f.holdRequest();
    hearlo::SourceInterval mapped{};
    if (!idle) {
        auto& reply = endpoint->reply;
        uint64_t end = reply.nextSample, start = end - 320;
        if (kind == Case::partial) start = end - 1600;
        if (kind == Case::expired) { end -= 1600; start = end - 320; }
        require(f.analysis.mapInterval(reply.streamEpoch, reply.generation, start, end, mapped), "Controlled decision must map to real analysis audio");
        reply.count = 1; reply.spans[0] = {start, end, .125f};
        if (kind == Case::oldEpoch) reply.streamEpoch += 1;
        if (kind == Case::oldConfig) reply.configRevision += 1;
    }
    for (unsigned i = 0; i < backlog; ++i) f.tick(false);
    require(f.analysis.pendingBlocks() == std::min(backlog, hearlo::AnalysisFeed::queueBlocks), "Expected bounded backlog must exist");
    if (!idle && kind != Case::missing && kind != Case::fullMissing)
        endpoint->release(kind == Case::error || kind == Case::fullError);
    endpoint->hold = false;
    const uint64_t consumedBefore = f.stats.completed;
    const uint64_t played = f.playback->detectionStatistics().playedFrames;
    if (kind == Case::fullReply || kind == Case::fullIdle)
        require(f.playback->submitDetection({1, 1, f.cursor - 128, f.cursor, .125f}),
                "A pre-bypass decision must enqueue before full-queue recovery");
    f.pump();
    const bool mustFail = kind == Case::missing || kind == Case::fullMissing || kind == Case::longPause ||
                          kind == Case::error || kind == Case::fullError;
    const bool immediateFailure = kind == Case::longPause || kind == Case::error || kind == Case::fullError;
    require((f.stats.state == hearlo::DetectorState::failed) == immediateFailure,
            "Only service errors or expired request deadlines should fail");
    require(f.stats.failures == (immediateFailure ? 1 : 0), "Failure count must reflect the actual failure condition");
    if (kind == Case::missing || kind == Case::fullMissing)
        require(f.stats.state == hearlo::DetectorState::warming && f.stats.backpressurePauses == 1,
                "A pending reply at the high water mark must retain original playback first");
    if (kind == Case::longPause)
        require(f.stats.completed == consumedBefore, "A timed-out request is not a completed reply");
    if (kind == Case::overflowReply)
        require(f.stats.completed == consumedBefore + 1 && f.analysis.statistics().skippedFrames == 4096,
                "Overflow settles the returned reply but discards its analysis history");
    if (kind == Case::fullReply || kind == Case::fullIdle || kind == Case::overflowReply)
        require(f.stats.state == hearlo::DetectorState::warming && f.stats.backpressurePauses == 1 &&
                f.stats.submittedSpans == 0, "Full but available analysis must catch up under original-playback protection");
    if (!mustFail) require(f.analysis.pendingBlocks() == 0, "Available detector must catch up without restarting");
    endpoint->hold = false;
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require((f.stats.state == hearlo::DetectorState::failed) == mustFail,
            "An indefinitely blocked request must still fail at the unchanged RPC deadline");
    if (kind == Case::missing || kind == Case::fullMissing || kind == Case::longPause)
        require(f.stats.requestTiming->snapshot().timedOut == 1, "No-response and long suspension retain timeout accounting");
    if (kind == Case::fullReply || kind == Case::fullIdle || kind == Case::overflowReply)
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.backpressureRecoveries == 1,
                "Full-queue catch-up must recover after warmup without spending a retry");
    const bool gain = kind == Case::timely || kind == Case::partial;
    hearlo::SourceInterval allowed = gain ? hearlo::SourceInterval{std::max(mapped.start, played), mapped.end} : hearlo::SourceInterval{};
    if (kind == Case::partial) require(mapped.start < played && played < mapped.end, "Partial expiry must straddle the real playback cursor");
    if (kind == Case::expired) require(mapped.end <= played, "Expired decision must be wholly behind playback");
    const auto lowered = f.checkPCM(allowed);
    const auto d = f.playback->detectionStatistics();
    require((lowered > 0) == gain && d.acceptedSpans == (gain ? 1 : 0), "Eligible reply must affect output; other cases keep original samples");
    require(d.expiredSpans == (kind == Case::expired ? 1 : 0), "Late result must expire at the playback boundary");
    if (kind == Case::oldEpoch || kind == Case::oldConfig) require(f.stats.unmappedSpans == 1, "Old route or configuration cannot cross into playback");
    require(f.analysis.statistics().droppedFrames == (backlog > 16 ? (backlog - 16) * quantum : 0), "Only an overflowing stall may drop analysis copies");
    require(f.stats.backpressureAborts == 0, "An active or failed pipeline must not be counted as torn down");
    f.pipeline.reset();
    require(f.stats.backpressurePauses == f.stats.backpressureRecoveries + f.stats.backpressureAborts,
            "Teardown must account for every bypass, including failure cleanup");
    require(f.stats.backpressureAborts == (kind == Case::missing || kind == Case::fullMissing ? 1 : 0),
            "Only a still-active bypass becomes an abort on teardown");
    require(f.stats.state == (mustFail ? hearlo::DetectorState::failed : hearlo::DetectorState::disabled),
            "Accounting must preserve failure state");
}

void backpressureRecovery(unsigned backlog, unsigned cycles, bool cancel = false) {
    Fixture f;
    for (unsigned cycle = 0; cycle < cycles; ++cycle) {
        f.holdRequest();
        // A previously accepted but not yet played plan must not reappear after recovery.
        require(f.playback->submitDetection({1, 1, f.cursor - 128, f.cursor, .125f}), "Prior decision must enqueue");
        for (unsigned i = 0; i < 8; ++i) f.tick(false);
        const auto before = f.stats.completed.load();
        const auto captured = f.playback->detectionStatistics().capturedFrames;
        f.pump();
        require(f.stats.state == hearlo::DetectorState::warming && f.stats.failures == 0 &&
                f.stats.backpressurePauses == cycle + 1, "High water must revoke gain without restarting the detector");
        for (unsigned i = 8; i < backlog; ++i) f.tick(i + 1 < hearlo::AnalysisFeed::queueBlocks);
        require(f.analysis.pendingBlocks() == backlog && f.stats.backpressurePauses == cycle + 1,
                "One pending episode must remain bounded and count only once");
        auto& reply = endpoint->reply;
        reply.count = 1; reply.spans[0] = {reply.nextSample - 320, reply.nextSample, .125f};
        if (cancel) {
            f.pipeline.reset();
            for (unsigned i = 0; i < 40; ++i) f.tick(false);
            require(f.stats.backpressureRecoveries == 0, "User pause must not recover processing");
            require(f.stats.backpressureAborts == 1 && f.stats.backpressurePauses == 1 && f.stats.failures == 0,
                    "An explicit pause must end the active bypass exactly once without claiming recovery or failure");
            require(f.checkPCM({}) == 0, "User pause must revoke every old gain");
            return;
        }
        endpoint->release(); endpoint->hold = false;
        f.pump();
        for (unsigned i = 0; i < 50 && f.stats.state != hearlo::DetectorState::ready; ++i) f.tick();
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.failures == 0 &&
                f.stats.backpressureRecoveries == cycle + 1, "A timely reply must recover without a new client");
        require(f.stats.completed >= before + 5 && f.playback->detectionStatistics().playedFrames >= captured,
                "Recovery needs contiguous warmup and all pre-pause audio past the playback cursor");
        require(f.analysis.pendingBlocks() < 8 && f.analysis.statistics().droppedFrames == 0,
                "Catch-up must drain the queue without discarding input");
        require(f.checkPCM({}) == 0, "Pending and pre-pause decisions must remain completely bypassed");
    }
    f.holdRequest();
    auto& reply = endpoint->reply;
    hearlo::SourceInterval allowed{};
    require(f.analysis.mapInterval(reply.streamEpoch, reply.generation, reply.nextSample - 320, reply.nextSample, allowed),
            "A new post-recovery decision must map to current audio");
    reply.count = 1; reply.spans[0] = {reply.nextSample - 320, reply.nextSample, .125f};
    endpoint->release(); endpoint->hold = false; f.pump();
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require(f.checkPCM(allowed) > 0, "Only a new eligible decision may change output after recovery");
    require(f.stats.submittedSpans == 1, "Replies during protected recovery must never submit gain");
    f.pipeline.reset();
    require(f.stats.backpressureAborts == 0 && f.stats.backpressurePauses == f.stats.backpressureRecoveries,
            "Completed recovery must not also be counted as aborted on stop");
}

void recoveryAfterOverflow() {
    Fixture f;
    f.holdRequest();
    for (unsigned i = 0; i < 17; ++i) f.tick(false);
    endpoint->release(); endpoint->hold = false; f.pump();
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require(f.stats.state == hearlo::DetectorState::ready && f.stats.failures == 0 &&
            f.analysis.statistics().droppedFrames == quantum, "An overflowing block recovers on the same client");
    f.holdRequest(); endpoint->release(true); endpoint->hold = false; f.pump();
    require(f.stats.state == hearlo::DetectorState::failed && f.stats.failures == 1,
            "A later actual service error must still fail");
    f.pipeline.reset();
    f.pipeline = std::make_unique<hearlo::DetectorPipeline>(f.analysis, *f.playback, f.stats, .8f);
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require(f.stats.state == hearlo::DetectorState::ready, "A fresh pipeline must warm after a previous failure");
    f.holdRequest();
    for (unsigned i = 0; i < 16; ++i) f.tick(false);
    endpoint->release(); endpoint->hold = false; f.pump();
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require(f.stats.state == hearlo::DetectorState::ready && f.stats.failures == 1 &&
            f.stats.backpressureRecoveries == 2 && f.analysis.statistics().droppedFrames == quantum,
            "Historical drops must not be mistaken for new overflow after a retry");
    f.checkOriginalPCM();
}

void overloadWithoutRestart(bool returned, unsigned cycles, bool cancel = false) {
    Fixture f;
    auto* const originalEndpoint = endpoint;
    for (unsigned cycle = 0; cycle < cycles; ++cycle) {
        f.holdRequest();
        const auto oldGeneration = endpoint->reply.generation;
        const auto sourceBeforePause = f.cursor;
        require(f.playback->submitDetection({1, 1, f.cursor - 128, f.cursor, .125f}), "Old gain must be pending before overload");
        endpoint->reply.count = 1;
        endpoint->reply.spans[0] = {endpoint->reply.nextSample - 320, endpoint->reply.nextSample, .125f};
        for (unsigned i = 0; i < (returned ? 17u : 16u); ++i) f.tick(false);
        if (returned) endpoint->release();
        f.pump();
        require(f.stats.failures == 0 && f.stats.state == hearlo::DetectorState::warming,
                "Analysis overload below the RPC deadline must bypass without failing the detector");
        require(f.analysis.pendingFrames() == 0 && f.analysis.statistics().skippedFrames == (cycle + 1) * 4096,
                "Overload discards a bounded analysis prefix and accounts for every skipped frame");
        hearlo::SourceInterval source{};
        require(!f.analysis.mapInterval(1, oldGeneration, 33, 50, source), "Discard immediately invalidates the old analysis timeline");
        if (cancel) {
            f.pipeline.reset();
            for (unsigned i = 0; i < 40; ++i) f.tick(false);
            require(f.stats.backpressureRecoveries == 0 && f.stats.backpressureAborts == 1 && f.stats.failures == 0,
                    "Cancelling overload recovery never re-enables processing");
            f.checkOriginalPCM();
            return;
        }
        if (!returned) { f.tick(false); endpoint->release(); }
        endpoint->hold = false;
        f.pump();
        for (unsigned i = 0; i < 12; ++i) f.tick();
        require(f.stats.state == hearlo::DetectorState::warming && f.stats.submittedSpans == 0,
                "Discarded history and the old reply cannot satisfy fresh 100ms warmup");
        for (unsigned i = 0; i < 40; ++i) f.tick();
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.failures == 0 && endpoint == originalEndpoint &&
                f.stats.backpressurePauses == cycle + 1 && f.stats.backpressureRecoveries == cycle + 1,
                "Fresh contiguous audio recovers without a new client or consuming fault retries");
        require(endpoint->reply.generation > oldGeneration &&
                f.playback->detectionStatistics().playedFrames > sourceBeforePause,
                "Recovery advances generation and playback beyond the revoked plans");
        f.checkOriginalPCM();
    }
    f.holdRequest();
    auto& reply = endpoint->reply;
    hearlo::SourceInterval allowed{};
    require(f.analysis.mapInterval(1, reply.generation, reply.nextSample - 320, reply.nextSample, allowed),
            "New audio maps after overload recovery");
    reply.count = 1; reply.spans[0] = {reply.nextSample - 320, reply.nextSample, .125f};
    endpoint->release(); endpoint->hold = false; f.pump();
    for (unsigned i = 0; i < 40; ++i) f.tick();
    require(f.checkPCM(allowed) > 0 && f.stats.submittedSpans == 1,
            "Recovery must permit useful fresh gain, not remain in permanent bypass");
    const auto a = f.analysis.statistics();
    require(a.offeredFrames == a.queuedFrames + a.droppedFrames && a.queuedFrames == a.processedFrames + a.skippedFrames,
            "Playback and skipped analysis have separate, complete accounting");
}

void digitalSilence() {
    {
        Fixture f(false);
        for (unsigned i = 0; i < 400; ++i) f.tick(true, 0);
        require(f.stats.state == hearlo::DetectorState::idle && f.stats.requests == 0 && f.stats.silencePauses == 1,
                "Cold digital silence must submit no model inference");
        f.checkOriginalPCM();
    }
    {
        Fixture f;
        const auto oldGeneration = endpoint->reply.generation;
        auto* const sameEndpoint = endpoint;
        for (unsigned i = 0; i < 80; ++i) f.tick(true, 0);
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.silencePauses == 0,
                "Short pauses retain the existing model context");
        for (unsigned i = 0; i < 150; ++i) f.tick(true, 0);
        require(f.stats.state == hearlo::DetectorState::idle && f.stats.silencePauses == 1,
                "Sustained exact silence enters idle after its grace period");
        const auto requests = f.stats.requests.load();
        for (unsigned i = 0; i < 200; ++i) f.tick(true, 0);
        require(f.stats.requests == requests && endpoint == sameEndpoint,
                "Idle submits no inference and retains the configured service");
        hearlo::SourceInterval old{};
        require(!f.analysis.mapInterval(1, oldGeneration, 33, 50, old),
                "Pre-idle results cannot map into the new segment");
        for (unsigned i = 0; i < 12; ++i) f.tick();
        require(f.stats.state == hearlo::DetectorState::warming && f.stats.silenceResumes == 1 &&
                endpoint->reply.generation > oldGeneration && f.stats.submittedSpans == 0,
                "New audio resumes in a fresh generation with original-playback warmup");
        for (unsigned i = 0; i < 40; ++i) f.tick();
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.failures == 0 && endpoint == sameEndpoint,
                "Contiguous successful warmup restores detection without reloading its client");
        f.checkOriginalPCM();
    }
    {
        Fixture f(false);
        for (unsigned i = 0; i < 20; ++i) f.tick(true, 0);
        for (unsigned i = 0; i < 230; ++i) f.tick(true, 1e-9f, true);
        require(f.stats.state == hearlo::DetectorState::ready && f.stats.requests > 50 &&
                f.stats.silencePauses == 1 && f.stats.silenceResumes == 1,
                "Even tiny opposite-phase input wakes and keeps inference active; this is not a noise gate");
        f.checkOriginalPCM();
    }
    {
        Fixture f;
        f.holdRequest(); endpoint->release(true); endpoint->hold = false; f.pump();
        const auto requests = f.stats.requests.load();
        for (unsigned i = 0; i < 400; ++i) f.tick(true, 0);
        require(f.stats.state == hearlo::DetectorState::failed && f.stats.requests == requests && f.stats.silencePauses == 0,
                "Silence cannot clear a detector failure or initiate its own retry");
        f.checkOriginalPCM();
    }
}
}

void zeroOutputRawInputStillWakes() {
    Fixture f(false);
    for (unsigned i = 0; i < 230; ++i) f.tick(true, 0);
    require(f.stats.state == hearlo::DetectorState::idle, "Fixture reaches digital silence idle");
    const std::array<float, 2> silence{0, 0}, voice{1e-9f, -1e-9f};
    hearlo::AnalysisChunk chunk{};
    for (unsigned i = 0; i < 3; ++i) {
        f.analysis.submit(silence.data(), 1, f.cursor++);
        require(f.analysis.read(chunk) == hearlo::AnalysisRead::ready, "One input frame is available");
        f.pipeline->consume(chunk);
        if (chunk.frames == 1) break;
    }
    f.analysis.submit(voice.data(), 1, f.cursor++);
    require(f.analysis.read(chunk) == hearlo::AnalysisRead::ready && chunk.frames == 0 && !chunk.inputSilent,
            "Raw nonzero input can precede the next downsampled output");
    f.pipeline->consume(chunk);
    require(f.stats.state == hearlo::DetectorState::warming && f.stats.silenceResumes == 1,
            "A nonzero raw frame must wake detection even when downsampling produces no output yet");
}

void presetReleasePolicy() {
    for (bool qwen : {false, true}) for (auto strength : {hearlo::ProcessingStrength::gentle, hearlo::ProcessingStrength::strong, hearlo::ProcessingStrength::mute}) {
        Fixture f(false);f.pipeline.reset();
        const auto gain=hearlo::processingGain(strength);
        f.pipeline=std::make_unique<hearlo::DetectorPipeline>(f.analysis,*f.playback,f.stats,.8f,3,gain,std::shared_ptr<hearlo::AnalysisWake>{},qwen);
        const bool mute=strength==hearlo::ProcessingStrength::mute;
        require(endpoint->configuredGain==(mute ? hearlo::processingGain(hearlo::ProcessingStrength::strong) : gain),
                "Mute preserves the model's existing positive-gain inference contract");
        for(unsigned i=0;i<40;++i)f.tick();
        require(f.stats.state==hearlo::DetectorState::ready,"Preset pipeline warms up");
        f.playback->effectSample.start(std::make_unique<hearlo::EffectSampleData>(48000,2,1));
        f.holdRequest();auto& reply=endpoint->reply;
        reply.count=1;reply.spans[0]={reply.nextSample-320,reply.nextSample,endpoint->configuredGain};
        endpoint->release();endpoint->hold=false;f.pump();f.tick();
        auto data=f.playback->effectSample.stop();
        require(data->decisionCount==1 && data->decisions[0].status==hearlo::EffectDecisionStatus::accepted,
                "Production pipeline delivers a real accepted playback decision");
        const uint32_t expected=mute ? 144 : qwen && strength==hearlo::ProcessingStrength::strong ? 384 : 1440;
        require(data->decisions[0].releaseFrames==expected && data->decisions[0].revision==3,
                "Only Qwen strong uses the reviewed release, carried with its configuration revision");
        require(data->decisions[0].decibelFade==(qwen && strength==hearlo::ProcessingStrength::strong),
                "Only Qwen strong selects and records the new decibel curve");
        require(!data->decisions[0].instantMute && data->decisions[0].gain==gain,
                "Mute retains zero gain with a bounded amplitude transition");
        require(data->decisions[0].attackFrames==(mute ? 144u : 720u),
                "Mute carries its 3ms attack; non-mute attacks retain their original policy");
    }
}

int main() {
    try {presetReleasePolicy();std::cout<<"PASS preset_release_policy\n";}
    catch(const std::exception& error){std::cerr<<"FAIL preset_release_policy: "<<error.what()<<"\n";return 1;}
    try {
        Fixture f;
        f.playback->effectSample.start(std::make_unique<hearlo::EffectSampleData>(48000,2,1));
        for(unsigned i=0;i<20;++i) f.tick();
        auto data=f.playback->effectSample.stop();
        bool request=false,reply=false,mapped=false;
        for(size_t i=0;i<data->modelEventCount;++i){const auto& e=data->modelEvents[i];
            request|=e.kind==0;reply|=e.kind==1 && e.spans==0; mapped|=e.mapped && e.sourceEnd>e.sourceStart;}
        require(request && reply && mapped,"Effect capture retains zero-candidate requests/replies and source mapping");
        f.checkOriginalPCM();std::cout<<"PASS effect_sample_model_timeline\n";
    } catch(const std::exception& error) {std::cerr<<"FAIL effect_sample_model_timeline: "<<error.what()<<'\n';return 1;}
    for (const auto strength : {hearlo::ProcessingStrength::gentle, hearlo::ProcessingStrength::strong}) {
        hearlo::AnalysisFeed analysis(1);
        auto playback = std::make_unique<hearlo::PlaybackFeed>(48000, quantum, delay, &analysis);
        hearlo::DetectorStatistics statistics;
        hearlo::DetectorPipeline pipeline(analysis, *playback, statistics, .8f, 2, hearlo::processingGain(strength));
        require(endpoint->configuredGain == hearlo::processingGain(strength), "Pipeline must forward the selected gain to the detector client");
    }
    const std::array<std::pair<const char*, Case>, 14> cases{{
        {"idle", Case::idle}, {"timely", Case::timely}, {"partial", Case::partial}, {"expired", Case::expired},
        {"old_epoch", Case::oldEpoch}, {"old_config", Case::oldConfig}, {"missing", Case::missing},
        {"full_reply", Case::fullReply}, {"full_idle", Case::fullIdle}, {"full_missing", Case::fullMissing},
        {"overflow_reply", Case::overflowReply}, {"long_pause", Case::longPause}, {"error", Case::error}, {"full_error", Case::fullError}}};
    unsigned failures = 0;
    for (const bool returned : {false, true}) {
        try { overloadWithoutRestart(returned, 3); std::cout << "PASS overload_recovery_" << returned << '\n'; }
        catch (const std::exception& error) { ++failures; std::cerr << "FAIL overload_recovery_" << returned << ": " << error.what() << '\n'; }
        try { overloadWithoutRestart(returned, 1, true); std::cout << "PASS cancel_overload_" << returned << '\n'; }
        catch (const std::exception& error) { ++failures; std::cerr << "FAIL cancel_overload_" << returned << ": " << error.what() << '\n'; }
    }
    try { zeroOutputRawInputStillWakes(); std::cout << "PASS zero_output_input_wake\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL zero_output_input_wake: " << error.what() << '\n'; }
    try { pressureUsesAudioFrames(); std::cout << "PASS frame_pressure_boundaries\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL frame_pressure_boundaries: " << error.what() << '\n'; }
    try { digitalSilence(); std::cout << "PASS digital_silence_lifecycle\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL digital_silence_lifecycle: " << error.what() << '\n'; }
    for (const auto& entry : cases) {
        const unsigned blocks = entry.second == Case::longPause ? 75 : entry.second == Case::overflowReply ? 17 :
            (entry.second == Case::fullReply || entry.second == Case::fullIdle ||
             entry.second == Case::fullMissing || entry.second == Case::fullError ? 16 : 8);
        try { scenario(entry.second, blocks); std::cout << "PASS " << entry.first << '\n'; }
        catch (const std::exception& error) { ++failures; std::cerr << "FAIL " << entry.first << ": " << error.what() << '\n'; }
    }
    for (const auto blocks : {8u, 9u, 12u, 15u, 16u}) {
        try { backpressureRecovery(blocks, 1); std::cout << "PASS recover_" << blocks << '\n'; }
        catch (const std::exception& error) { ++failures; std::cerr << "FAIL recover_" << blocks << ": " << error.what() << '\n'; }
    }
    try { backpressureRecovery(9, 3); std::cout << "PASS repeated_backpressure\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL repeated_backpressure: " << error.what() << '\n'; }
    try { backpressureRecovery(16, 3); std::cout << "PASS repeated_full_queue\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL repeated_full_queue: " << error.what() << '\n'; }
    try { backpressureRecovery(9, 1, true); std::cout << "PASS cancel_backpressure\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL cancel_backpressure: " << error.what() << '\n'; }
    try { backpressureRecovery(16, 1, true); std::cout << "PASS cancel_full_queue\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL cancel_full_queue: " << error.what() << '\n'; }
    try { recoveryAfterOverflow(); std::cout << "PASS recovery_after_overflow\n"; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL recovery_after_overflow: " << error.what() << '\n'; }
    return failures ? 1 : 0;
}
