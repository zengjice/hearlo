#include "hearlo/PlaybackFeed.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
float ramp(uint64_t index) { return static_cast<float>(index % 100003) / 100003; }

void exact48(uint32_t quantum, bool concurrent) {
    hearlo::AnalysisFeed analysis(1);
    auto feed = std::make_unique<hearlo::PlaybackFeed>(48000, quantum, 4800, &analysis);
    std::atomic<bool> stopping{false};
    std::thread worker;
    if (concurrent) worker = std::thread([&] {
        while (!stopping.load()) {
            require(feed->process() != hearlo::PlaybackRead::failed, "Concurrent worker remains healthy");
            std::this_thread::yield();
        }
    });
    std::vector<float> input(quantum * 2), output(quantum * 2);
    const uint64_t total = quantum * 300;
    for (uint64_t start = 0; start < total; start += quantum) {
        for (uint32_t i = 0; i < quantum; ++i) {
            input[i * 2] = ramp(start + i);
            input[i * 2 + 1] = -input[i * 2];
        }
        require(feed->exchange(input.data(), output.data(), quantum), "Callback exchanges without a deadline miss");
        for (uint32_t i = 0; i < quantum; ++i) {
            const auto position = start + i;
            const auto delay = 4800 + quantum;
            const float expected = position < delay ? 0 : ramp(position - delay);
            require(output[i * 2] == expected && output[i * 2 + 1] == -expected,
                    "48kHz preserves both channels and sample order through fixed delay and ring wrap");
        }
        if (concurrent) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (feed->statistics().normalizedFrames < start + quantum && std::chrono::steady_clock::now() < end)
                std::this_thread::yield();
            require(feed->statistics().normalizedFrames == start + quantum, "Test worker completed the queued block");
        } else require(feed->process() == hearlo::PlaybackRead::processed, "Worker handles one queued block");
    }
    stopping.store(true);
    if (worker.joinable()) worker.join();
    const auto stats = feed->statistics();
    require(stats.capturedFrames == total && stats.playedFrames == total && stats.generatedFrames == total &&
            stats.normalizedFrames == total && stats.fault == hearlo::PlaybackFault::none, "Playback counters conserve samples");
    require(analysis.statistics().droppedFrames > 0, "A stalled analysis consumer cannot stop playback");
}

void convertedRate(uint32_t rate, uint32_t quantum) {
    hearlo::AnalysisFeed analysis(1);
    auto feed = std::make_unique<hearlo::PlaybackFeed>(rate, quantum, 4800, &analysis);
    std::vector<float> input(quantum * 2), output(quantum * 2);
    double error = 0, energy = 0;
    const uint64_t total = quantum * 200;
    const double delay = quantum + rate / 10 + 96 + 96.0 * rate / 48000;
    for (uint64_t start = 0; start < total; start += quantum) {
        for (uint32_t i = 0; i < quantum; ++i)
            for (uint32_t channel = 0; channel < 2; ++channel)
                input[i * 2 + channel] = std::sin(2 * M_PI * (channel + 1) * 1000 * (start + i) / rate);
        require(feed->exchange(input.data(), output.data(), quantum), "Device-rate callback has exactly one output block");
        require(feed->process() == hearlo::PlaybackRead::processed, "Device-rate worker converts through 48kHz");
        hearlo::AnalysisChunk chunk{};
        while (analysis.read(chunk) != hearlo::AnalysisRead::empty) {
            require(chunk.sourceOrigin == 0 && chunk.generation == 1, "Converted analysis preserves one source timeline");
            if (chunk.firstSample + chunk.frames > 32) {
                hearlo::SourceInterval mapped{};
                require(analysis.mapInterval(1, 1, chunk.firstSample, chunk.firstSample + chunk.frames, mapped),
                        "Device-rate device analysis maps back to normalized 48kHz coordinates");
                require(mapped.end <= feed->statistics().normalizedFrames, "Mapped interval cannot extend into future capture");
            }
        }
        for (uint32_t i = 0; i < quantum; ++i) {
            if (start + i < rate / 5) continue;
            for (uint32_t channel = 0; channel < 2; ++channel) {
                const double expected = std::sin(2 * M_PI * (channel + 1) * 1000 * (start + i - delay) / rate);
                error += std::pow(output[i * 2 + channel] - expected, 2);
                energy += expected * expected;
            }
        }
    }
    require(std::sqrt(error / energy) < 1e-4, "Device-rate waveform matches analytical frequency, phase and total delay");
    const auto stats = feed->statistics();
    require(stats.capturedFrames == total && stats.playedFrames == total, "Device timeline retains its frame count");
    require(stats.normalizedFrames == (total * 48000 + rate - 1) / rate, "Normalized timeline uses the exact rate ratio");
    require(stats.generatedFrames >= total && stats.generatedFrames <= total + 1, "Fractional conversion residue is bounded to one frame");
    const auto a = analysis.statistics();
    require(a.offeredFrames == stats.normalizedFrames && a.processedFrames == stats.normalizedFrames &&
            a.droppedFrames == 0 && a.skippedFrames == 0 && a.segments == 1, "Analysis accounting uses 48kHz rather than device frames");
}

void failures() {
    for (const auto rate : {8000U,16000U,24000U,32000U}) {
        hearlo::PlaybackFeed::validateCallback(rate,rate/50);
        bool rejected=false;
        try { hearlo::PlaybackFeed invalid(rate,rate/50+1,4800); }
        catch (const std::invalid_argument& error) {
            rejected=std::string(error.what()).find(std::to_string(rate)) != std::string::npos;
        }
        require(rejected,"Headset rates keep the 20ms queue budget and report the actual format");
    }
    std::vector<float> input(512 * 2, .1f), output(512 * 2, -1);
    auto feed = std::make_unique<hearlo::PlaybackFeed>(48000, 512, 4800);
    require(feed->exchange(input.data(), output.data(), 512), "Prefill is available without waiting for a worker");
    require(!feed->exchange(input.data(), output.data(), 512), "Missing the next deadline is a route fault");
    require(feed->statistics().fault == hearlo::PlaybackFault::outputUnderflow, "Underflow has an explicit reason");
    require(std::all_of(output.begin(), output.end(), [](float f) { return f == 0; }), "Underflow output is initialized");
    require(feed->process() == hearlo::PlaybackRead::failed && !feed->exchange(input.data(), output.data(), 512),
            "A failed route never resumes with stale samples or a larger buffer");
    feed = std::make_unique<hearlo::PlaybackFeed>(48000, 512, 4800);
    require(!feed->exchange(input.data(), output.data(), 256) &&
            feed->statistics().fault == hearlo::PlaybackFault::callbackSize, "Callback size changes require route recreation");
    for (const auto rate : {44100U, 48000U}) {
        bool rejected = false;
        try { hearlo::PlaybackFeed invalid(rate, 1024, 4800); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Queue prefill cannot silently grow past the 20ms budget");
    }
}

void recreatedRoute() {
    for (const auto oldRate : {8000U,16000U,24000U,32000U,44100U,48000U})
    for (const auto newRate : {8000U,16000U,24000U,32000U,44100U,48000U}) {
        const auto oldQuantum = oldRate / 100, newQuantum = newRate / 100;
        auto analysis = std::make_unique<hearlo::AnalysisFeed>(9);
        auto feed = std::make_unique<hearlo::PlaybackFeed>(oldRate, oldQuantum, 4800, analysis.get(), 9);
        std::vector<float> input(1024, .25f), output(1024);
        bool oldOutputObserved = false;
        for (int block = 0; block < 40; ++block) {
            require(feed->exchange(input.data(), output.data(), oldQuantum), "Old route is active before recreation");
            require(feed->process() == hearlo::PlaybackRead::processed, "Old route worker processes samples");
            oldOutputObserved |= std::any_of(output.begin(), output.end(), [](float v) { return v != 0; });
            hearlo::AnalysisChunk chunk{};
            while (analysis->read(chunk) != hearlo::AnalysisRead::empty)
                require(chunk.streamEpoch == 9, "Old analysis belongs to the original route");
        }
        require(oldOutputObserved, "The old delay line contains real nonzero samples");
        feed.reset();
        analysis = std::make_unique<hearlo::AnalysisFeed>(10);
        feed = std::make_unique<hearlo::PlaybackFeed>(newRate, newQuantum, 4800, analysis.get(), 10);
        std::fill(input.begin(), input.end(), 0);
        bool newIntervalMapped = false;
        for (int block = 0; block < 40; ++block) {
            require(feed->exchange(input.data(), output.data(), newQuantum), "Recreated route accepts its new callback size");
            require(feed->process() == hearlo::PlaybackRead::processed, "Recreated route uses its new rate");
            require(std::all_of(output.begin(), output.begin() + newQuantum * 2, [](float v) { return v == 0; }),
                    "Old PCM and FIR history never cross a route recreation");
            hearlo::AnalysisChunk chunk{};
            while (analysis->read(chunk) != hearlo::AnalysisRead::empty) {
                require(chunk.streamEpoch == 10 && chunk.sourceOrigin == 0 && chunk.generation == 1,
                        "New route has a new epoch and fresh analysis coordinates");
                if (chunk.firstSample + chunk.frames > 32) {
                    hearlo::SourceInterval interval{};
                    require(!analysis->mapInterval(9, 1, chunk.firstSample, chunk.firstSample + chunk.frames, interval),
                            "A result from the old route cannot map into the new route");
                    require(analysis->mapInterval(10, 1, chunk.firstSample, chunk.firstSample + chunk.frames, interval),
                            "Current-epoch results retain valid coordinates after recreation");
                    newIntervalMapped = true;
                }
            }
        }
        require(newIntervalMapped, "Recreated route generated mapped analysis samples");
        const auto s = feed->statistics();
        require(s.capturedFrames == 40 * newQuantum && s.playedFrames == 40 * newQuantum,
                "Recreated route counters start at zero without old queued frames");
    }
}
}

int main() {
    for (const auto quantum : {128U, 256U, 512U, 960U}) exact48(quantum, false);
    exact48(512, true);
    for (const auto quantum : {441U, 512U, 882U}) convertedRate(44100,quantum);
    for (const auto rate : {8000U,16000U,24000U,32000U})
        for (const auto quantum : {rate/100, rate/50, 127U}) convertedRate(rate,quantum);
    failures();
    recreatedRoute();
    std::cout << "PASS: playback worker handoff, bounded delay, stereo waveforms, rate coordinates, analysis isolation, deadline faults and fresh route epochs\n";
}
