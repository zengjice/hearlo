#include "hearlo/AnalysisFeed.hpp"
#include "hearlo/DelayLine.hpp"
#include "hearlo/RateConverter.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

void normalChunks() {
    hearlo::AnalysisFeed feed(42);
    hearlo::AnalysisResampler reference(2);
    std::vector<float> source(24000 * 2), expected(8000), actual;
    for (size_t i = 0; i < source.size(); ++i) source[i] = std::sin(i * .07) * .2f;
    uint32_t written = 0;
    require(reference.process(source.data(), 24000, expected.data(), 8000, written), "Reference accepts full stream");
    uint32_t offset = 0;
    const std::vector<uint32_t> sizes{0, 1, 255, 511, 128};
    size_t step = 0;
    hearlo::AnalysisChunk chunk{};
    while (offset < 24000) {
        const auto count = std::min(sizes[step++ % sizes.size()], 24000 - offset);
        feed.submit(source.data() + offset * 2, count, offset);
        offset += count;
        for (;;) {
            const auto status = feed.read(chunk);
            if (status == hearlo::AnalysisRead::empty) break;
            require(status == hearlo::AnalysisRead::ready, "Timely analysis never discards data");
            require(chunk.streamEpoch == 42 && chunk.generation == 1 && chunk.sourceOrigin == 0,
                    "Continuous chunks share the same timeline identity");
            require(chunk.firstSample == actual.size(), "Analysis coordinates are continuous");
            actual.insert(actual.end(), chunk.samples.begin(), chunk.samples.begin() + chunk.frames);
        }
    }
    require(actual == expected, "Queued analysis is bit-identical to continuous native resampling");
    const auto stats = feed.statistics();
    require(feed.pendingBlocks() == 0, "Fully consumed analysis has no pending audio");
    require(stats.offeredFrames == 24000 && stats.queuedFrames == 24000 && stats.processedFrames == 24000 &&
            stats.analysisSamples == 8000 && stats.droppedFrames == 0 && stats.skippedFrames == 0 && stats.segments == 1,
            "Queue counters conserve all input and analysis frames");
    hearlo::SourceInterval interval{};
    require(feed.mapInterval(42, 1, 100, 200, interval) && interval.start == 204 && interval.end == 504,
            "Feed coordinates account for analysis filter delay");
    require(!feed.mapInterval(41, 1, 100, 200, interval), "The same generation from a previous audio route cannot map to this stream");
}

void overloadKeepsPlaybackAndResetsAnalysis() {
    hearlo::AnalysisFeed feed(3);
    hearlo::DelayLine playback(48000, 2, 4800);
    playback.reset(3, 1);
    constexpr uint32_t stalledFrames = 256 * 80;
    constexpr uint32_t frames = 512 + stalledFrames + 256;
    std::vector<float> input(frames * 2), output(input.size());
    for (uint32_t i = 0; i < frames - 256; ++i) {
        input[i * 2] = .2f + i * 1e-6f;
        input[i * 2 + 1] = -.5f * input[i * 2];
    }
    uint32_t offset = 0;
    auto capture = [&](uint32_t count) {
        playback.process(input.data() + offset * 2, output.data() + offset * 2, count);
        feed.submit(input.data() + offset * 2, count, offset);
        offset += count;
    };
    hearlo::AnalysisChunk chunk{};
    capture(512);
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && feed.read(chunk) == hearlo::AnalysisRead::ready,
            "Analysis starts before the injected stall");
    const auto oldGeneration = chunk.generation;
    for (uint32_t i = 0; i < stalledFrames; i += 256) capture(256);
    const auto stalled = feed.statistics();
    require(feed.pendingBlocks() == hearlo::AnalysisFeed::queueBlocks,
            "Pending blocks count the bounded queue and exclude rejected input");
    require(stalled.droppedFrames == stalledFrames - hearlo::AnalysisFeed::queueBlocks * 256,
            "A full queue drops analysis only, with fixed capacity");
    uint32_t skipped = 0;
    for (;;) {
        const auto status = feed.read(chunk);
        if (status == hearlo::AnalysisRead::empty) break;
        require(status == hearlo::AnalysisRead::skipped && chunk.frames == 0, "Already expired backlog is not analyzed after recovery");
        ++skipped;
    }
    require(skipped == hearlo::AnalysisFeed::queueBlocks, "Consumer discards the complete stale backlog");
    require(feed.pendingBlocks() == 0, "Discarded stale blocks no longer count as pending audio");
    const auto restart = offset;
    capture(256);
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.sourceOrigin == restart &&
            chunk.generation == oldGeneration + 1 && chunk.firstSample == 0, "A gap starts a new analysis segment at the actual playback position");
    for (uint32_t i = 0; i < chunk.frames; ++i) require(chunk.samples[i] == 0, "No filter history crosses the gap");
    hearlo::SourceInterval interval{};
    require(!feed.mapInterval(3, oldGeneration, 33, 50, interval), "Late results from before a gap are rejected");
    require(feed.mapInterval(3, chunk.generation, 33, 50, interval) && interval.start == restart + 3 && interval.end == restart + 54,
            "New segment maps to absolute playback coordinates without deleting the missing time");
    const auto stats = feed.statistics();
    require(stats.offeredFrames == stats.queuedFrames + stats.droppedFrames &&
            stats.queuedFrames == stats.processedFrames + stats.skippedFrames && stats.segments == 2,
            "Overload counters conserve all frames after draining");
    for (uint32_t i = 0; i < frames; ++i)
        for (uint32_t c = 0; c < 2; ++c)
            require(output[i * 2 + c] == (i < 4800 ? 0 : input[(i - 4800) * 2 + c]),
                    "Analysis pause and data loss never alter or skip a playback sample");
}

void silentInputStillProgresses() {
    hearlo::AnalysisFeed feed(9);
    std::vector<float> silent(512);
    feed.submit(silent.data(), 256, 0);
    hearlo::AnalysisChunk chunk{};
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.frames == 86, "Silent input remains valid analysis");
    require(chunk.inputSilent && feed.statistics().nonzeroSamples == 0 && feed.statistics().processedFrames == 256,
            "Progress does not depend on sound amplitude");
}

void explicitSegmentReset() {
    hearlo::AnalysisFeed feed(10);
    std::vector<float> stereo(512);
    for (unsigned i = 0; i < 256; ++i) { stereo[i * 2] = 1e-9f; stereo[i * 2 + 1] = -1e-9f; }
    feed.submit(stereo.data(), 256, 0);
    hearlo::AnalysisChunk chunk{};
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && !chunk.inputSilent,
            "Tiny opposite-phase stereo is not digitally silent even when its mono sum is zero");
    hearlo::SourceInterval interval{};
    require(feed.mapInterval(10, 1, 33, 50, interval), "Initial generation maps normally");
    feed.restartSegment();
    require(!feed.mapInterval(10, 1, 33, 50, interval), "A reset immediately invalidates old mappings");
    std::fill(stereo.begin(), stereo.end(), 0);
    feed.submit(stereo.data(), 256, 256);
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.generation == 2 &&
            chunk.sourceOrigin == 256 && chunk.firstSample == 0 && chunk.inputSilent,
            "Explicit reset starts at the next real source block without deleting playback time");
    require(feed.mapInterval(10, 2, 33, 50, interval) && interval.start == 259 && interval.end == 310,
            "Restarted analysis still maps to absolute source frames");
    const auto s = feed.statistics();
    require(s.processedFrames == 512 && s.droppedFrames == 0 && s.skippedFrames == 0 && s.segments == 2,
            "An explicit segment boundary does not discard input");
}

void discardPendingStartsFreshHistory() {
    for (const uint32_t count : {0, 1, 557, 4096}) {
        hearlo::AnalysisFeed feed(16);
        std::vector<float> voice(4096 * 2, .5f), silence(256 * 2, 0);
        hearlo::AnalysisChunk chunk{};
        feed.submit(voice.data(), 256, 0);
        require(feed.read(chunk) == hearlo::AnalysisRead::ready, "Initial analysis is available");
        feed.submit(voice.data(), count, 256);
        feed.discardPending();
        hearlo::SourceInterval interval{};
        require(feed.pendingFrames() == 0 && feed.statistics().skippedFrames == count &&
                !feed.mapInterval(16, 1, 33, 50, interval), "Discard accounts for its entire bounded prefix and invalidates mappings");
        feed.submit(silence.data(), 256, 256 + count);
        require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.generation == 2 &&
                chunk.sourceOrigin == 256 + count && chunk.firstSample == 0,
                "Next input retains its source coordinate and starts fresh history");
        require(std::all_of(chunk.samples.begin(), chunk.samples.begin() + chunk.frames, [](float x) { return x == 0; }),
                "Discarded and prior filter samples never leak into new audio");
        const auto s = feed.statistics();
        require(s.droppedFrames == 0 && s.processedFrames == 512 && s.queuedFrames == s.processedFrames + s.skippedFrames,
                "Intentional analysis skips are distinguished from producer overflow");
    }
}

void capacityDoesNotDependOnSubmissionSize() {
    constexpr uint32_t capacity = hearlo::AnalysisFeed::blockFrames * hearlo::AnalysisFeed::queueBlocks;
    std::vector<float> input((capacity + 17) * 2, .25f);
    for (const uint32_t size : {1, 45, 128, 256, 441, 512, 557, 558, 882, 960}) {
        hearlo::AnalysisFeed feed(11);
        for (uint32_t offset = 0; offset < capacity + 17;) {
            const auto count = std::min(size, capacity + 17 - offset);
            feed.submit(input.data() + offset * 2, count, offset);
            offset += count;
        }
        const auto full = feed.statistics();
        require(full.queuedFrames == capacity && full.droppedFrames == 17,
                "Every callback partition must retain exactly the original 4096-frame capacity");
        require(feed.pendingBlocks() == 16, "Diagnostic units describe the fixed frame capacity");
        hearlo::AnalysisChunk chunk{};
        while (feed.read(chunk) != hearlo::AnalysisRead::empty)
            require(chunk.generation == 1 && chunk.sourceOrigin == 0, "Queue packing cannot invent discontinuities");
        require(feed.statistics().processedFrames == capacity && feed.statistics().skippedFrames == 0,
                "The complete accepted prefix drains without a hidden tail buffer");
    }
    hearlo::AnalysisFeed feed(12);
    feed.submit(input.data(), 1, 0);
    hearlo::AnalysisChunk chunk{};
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.frames == 1 &&
            feed.statistics().processedFrames == 1, "A partial block is available immediately without waiting for more audio");
}

void convertedCallbackBacklog() {
    for (const uint32_t rate : {44100, 48000}) {
        hearlo::RateConverter converter(rate, 48000, 2);
        hearlo::AnalysisFeed feed(13);
        std::vector<float> input(1024, .3f), converted(1200);
        uint64_t total = 0;
        for (unsigned callback = 0; callback < 6; ++callback) {
            uint32_t frames = 0;
            require(converter.process(input.data(), 512, converted.data(), 600, frames), "Real callback conversion succeeds");
            feed.submit(converted.data(), frames, total);
            total += frames;
        }
        require(total <= 4096 && feed.statistics().queuedFrames == total && feed.statistics().droppedFrames == 0,
                "Six converted callbacks fit the same frame budget at both device rates");
        hearlo::AnalysisChunk chunk{};
        while (feed.read(chunk) != hearlo::AnalysisRead::empty) {}
        require(feed.statistics().processedFrames == total && feed.statistics().segments == 1,
                "Converted callbacks retain one complete analysis timeline");
    }
}

void queuedGapStartsFreshHistory() {
    hearlo::AnalysisFeed feed(14);
    std::vector<float> voice(150 * 2, .7f), silence(7 * 2, 0);
    feed.submit(voice.data(), 150, 0);
    feed.submit(silence.data(), 7, 200);
    hearlo::AnalysisChunk chunk{};
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.generation == 1 &&
            feed.statistics().processedFrames == 150, "A read must stop at a source-coordinate gap inside the queue");
    require(feed.read(chunk) == hearlo::AnalysisRead::ready && chunk.generation == 2 &&
            chunk.sourceOrigin == 200 && chunk.firstSample == 0 && chunk.inputSilent,
            "The first post-gap frame stays queued and starts a fresh segment");
    require(std::all_of(chunk.samples.begin(), chunk.samples.begin() + chunk.frames, [](float sample) { return sample == 0; }),
            "Audio before a queued gap cannot leak into later filter history");
    require(feed.statistics().processedFrames == 157 && feed.read(chunk) == hearlo::AnalysisRead::empty,
            "Packing neither synthesizes the missing interval nor consumes the next segment twice");
}

void concurrentVariableCallbacks() {
    constexpr uint32_t frames = 100003;
    std::vector<float> input(frames * 2), reference((frames + 2) / 3), actual;
    for (uint32_t i = 0; i < frames; ++i) {
        input[i * 2] = std::sin(i * .031) * .4f;
        input[i * 2 + 1] = -input[i * 2] * .25f;
    }
    hearlo::AnalysisResampler direct(2);
    uint32_t written = 0;
    require(direct.process(input.data(), frames, reference.data(), reference.size(), written), "Reference resamples the complete source");
    hearlo::AnalysisFeed feed(15);
    std::atomic<bool> done{false};
    std::thread consumer([&] {
        hearlo::AnalysisChunk chunk{};
        for (;;) {
            const auto state = feed.read(chunk);
            if (state == hearlo::AnalysisRead::empty) {
                if (done.load()) break;
                std::this_thread::yield();
                continue;
            }
            require(state == hearlo::AnalysisRead::ready && chunk.generation == 1 && chunk.sourceOrigin == 0 &&
                    chunk.firstSample == actual.size(), "Concurrent partial reads preserve coordinates and continuity");
            actual.insert(actual.end(), chunk.samples.begin(), chunk.samples.begin() + chunk.frames);
        }
    });
    const uint32_t sizes[] = {1, 127, 256, 557, 558};
    uint32_t offset = 0, step = 0;
    while (offset < frames) {
        const auto count = std::min(sizes[step++ % 5], frames - offset);
        feed.submit(input.data() + offset * 2, count, offset);
        offset += count;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (feed.statistics().processedFrames < offset) {
            require(std::chrono::steady_clock::now() < deadline, "Concurrent consumer must make bounded progress");
            std::this_thread::yield();
        }
    }
    done.store(true);
    consumer.join();
    require(actual == reference && actual.size() == written, "Concurrent queue wrapping produces byte-identical continuous analysis");
    const auto stats = feed.statistics();
    require(stats.queuedFrames == frames && stats.processedFrames == frames && stats.droppedFrames == 0 && stats.skippedFrames == 0,
            "Concurrent variable callbacks conserve every input frame");
}

void concurrentDiscard() {
    hearlo::AnalysisFeed feed(17);
    constexpr uint32_t total = 200003;
    std::vector<float> input(total * 2, .25f);
    std::atomic<bool> done{false};
    std::thread consumer([&] {
        hearlo::AnalysisChunk chunk{};
        unsigned step = 0;
        while (!done.load() || feed.pendingFrames()) {
            if (++step % 3 == 0) {
                const auto before = feed.statistics().skippedFrames;
                feed.discardPending();
                require(feed.statistics().skippedFrames - before <= 4096, "Concurrent producer cannot extend a discard beyond one queue snapshot");
            } else feed.read(chunk);
        }
    });
    for (uint32_t offset = 0; offset < total;) {
        const auto count = std::min(557u, total - offset);
        feed.submit(input.data() + offset * 2, count, offset);
        offset += count;
    }
    done.store(true);
    consumer.join();
    const auto s = feed.statistics();
    require(s.offeredFrames == total && s.queuedFrames + s.droppedFrames == total &&
            s.processedFrames + s.skippedFrames == s.queuedFrames && feed.pendingFrames() == 0,
            "Concurrent read, bounded discard and overflow conserve every input frame");
}
}

int main() {
    discardPendingStartsFreshHistory();
    concurrentDiscard();
    capacityDoesNotDependOnSubmissionSize();
    convertedCallbackBacklog();
    queuedGapStartsFreshHistory();
    concurrentVariableCallbacks();
    normalChunks();
    overloadKeepsPlaybackAndResetsAnalysis();
    silentInputStillProgresses();
    explicitSegmentReset();
    std::cout << "PASS: bounded analysis queue, stale backlog, gap generations, absolute mapping and unchanged playback\n";
}
