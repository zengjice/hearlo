#include "PlaybackWorker.hpp"
#include <mach/mach_time.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
template <typename Predicate> void await(Predicate ready, const char* message) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ready() && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    require(ready(), message);
}
uint64_t secondTicks() {
    mach_timebase_info_data_t info{}; require(mach_timebase_info(&info) == KERN_SUCCESS, "Clock timebase is available");
    return 1000000000ULL * info.denom / info.numer;
}
void timestampFollowsBlockAcrossWraps() {
    auto feed = std::make_unique<hearlo::PlaybackFeed>(48000, 128, 0);
    std::vector<float> input(256, .01f), output(256);
    uint64_t stamp = 99;
    require(!feed->pendingHostTime(stamp) && stamp == 99, "Empty queue has no fabricated timestamp");
    for (uint64_t block = 0; block < 64; ++block) {
        require(feed->exchange(input.data(), output.data(), 128, 1000 + block), "Enqueue timestamped block");
        require(feed->pendingHostTime(stamp) && stamp == 1000 + block, "Peek belongs to the next PCM block");
        require(feed->pendingHostTime(stamp) && stamp == 1000 + block, "Repeated peek does not consume or advance PCM");
        require(feed->process() == hearlo::PlaybackRead::processed, "Process the peeked block");
        require(!feed->pendingHostTime(stamp), "Consumed timestamp cannot be reused");
    }
}
void asyncProcessing(uint32_t rate, bool group, bool analyze = false) {
    const uint32_t quantum = rate / 50;
    hearlo::AnalysisFeed analysis(1);
    auto feed = std::make_unique<hearlo::PlaybackFeed>(rate, quantum, 0, analyze ? &analysis : nullptr);
    auto reference = std::make_unique<hearlo::PlaybackFeed>(rate, quantum, 0);
    hearlo::PlaybackWorker worker(*feed, rate, quantum, 0, group);
    await([&] { return worker.statistics().ready; }, "Worker establishes scheduling before audio starts");
    require(worker.statistics().schedulingStatus == KERN_SUCCESS && worker.statistics().workgroupStatus == 0,
            "Real-time scheduling and requested AudioWorkInterval are available");
    std::vector<float> input(quantum * 2), output(quantum * 2), expectedPCM(quantum * 2);
    const auto period = secondTicks() * quantum / rate;
    auto nextCallback = mach_absolute_time();
    for (uint32_t block = 0; block < 24; ++block) {
        mach_wait_until(nextCallback);
        std::fill(input.begin(), input.end(), .001f * static_cast<float>(block + 1));
        const auto capturedAt = mach_absolute_time();
        nextCallback = capturedAt + period;
        require(feed->exchange(input.data(), output.data(), quantum, capturedAt), "Callback queues known audio");
        require(reference->exchange(input.data(), expectedPCM.data(), quantum) &&
            reference->process() == hearlo::PlaybackRead::processed && output == expectedPCM,
            "Real worker preserves converted PCM at every supported device rate");
        if (rate == 48000) {
            const auto expected = block ? .001f * static_cast<float>(block) : 0.f;
            for (float sample : output) require(sample == expected, "Workgroup preserves the exact one-block playback queue");
        }
        await([&] { return worker.statistics().workgroupStatus ||
            feed->statistics().generatedFrames >= (block + 1) * quantum - 1; }, "Worker finishes the pending block");
        const auto progress = worker.statistics();
        if (progress.workgroupStatus) {
            std::cerr << "rate=" << rate << " group=" << group << " block=" << block
                      << " status=" << progress.workgroupStatus << " late=" << progress.lateIntervals
                      << " intervals=" << progress.intervals << " finishes=" << progress.finishes
                      << " observed_ms=" << (mach_absolute_time() - capturedAt) * 1000.0 / secondTicks() << '\n';
        }
        require(!progress.workgroupStatus, "Worker meets the original callback-based deadline");
        require(feed->statistics().fault == hearlo::PlaybackFault::none, "No playback fault");
        if (analyze) {
            require(progress.renderDelayUS >= 9999 && progress.renderDelayUS <= 10000 && progress.renderMarginMinUS > 0,
                    "Analysis routes defer half a period while retaining the original deadline");
            hearlo::AnalysisChunk chunk{};
            while (analysis.read(chunk) != hearlo::AnalysisRead::empty) {}
        } else require(progress.renderDelayUS == 0, "Routes without analysis do not defer rendering");
    }
    worker.stop();
    const auto state = worker.statistics();
    require(state.workgroupEnabled == group && state.lateIntervals == 0, "Group mode and deadline accounting match");
    require(state.joins == (group ? 1u : 0u) && state.leaves == state.joins, "Each group is left on its joining worker thread");
    require(state.intervals == (group ? 24u : 0u) && state.finishes == state.intervals, "Only actual PCM blocks create work intervals");
}
void invalidTimingAndIdleShutdown() {
    for (int kind = 0; kind < 4; ++kind) {
        auto feed = std::make_unique<hearlo::PlaybackFeed>(48000, 960, 0);
        hearlo::PlaybackWorker worker(*feed, 48000, 960, 0, true);
        await([&] { return worker.statistics().ready; }, "Worker becomes ready");
        require(!worker.statistics().workgroupStatus && worker.statistics().schedulingStatus == KERN_SUCCESS, "Workgroup initialization succeeds");
        if (kind != 3) {
            const auto stamp = kind == 0 ? 0 : kind == 1 ? mach_absolute_time() + secondTicks() : mach_absolute_time() - secondTicks();
            std::vector<float> input(1920, .01f), output(1920);
            require(feed->exchange(input.data(), output.data(), 960, stamp), "Queue timing control");
            await([&] { return worker.statistics().workgroupStatus != 0; }, "Invalid or expired clock fails explicitly");
            require(worker.statistics().workgroupStatus == (kind == 2 ? ETIMEDOUT : EINVAL), "Error identifies invalid versus overdue timestamp");
        }
        worker.stop();
        const auto state = worker.statistics();
        require(state.joins == 1 && state.leaves == 1 && state.intervals == 0 && state.finishes == 0,
                "Idle/error exit releases the group without inventing work cycles");
        require(feed->statistics().normalizedFrames == 0, "Overdue work is not assigned a fresh deadline");
    }
}
}
int main() {
    timestampFollowsBlockAcrossWraps();
    for (uint32_t rate : {8000,16000,24000,32000,44100,48000})
        for (bool group : {false, true}) {
            asyncProcessing(rate, group);
            asyncProcessing(rate, group, true);
        }
    invalidTimingAndIdleShutdown();
    std::cout << "PASS: timestamp FIFO, unchanged PCM, real workgroup lifecycle, invalid clocks and idle cleanup\n";
}
