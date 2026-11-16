#include "hearlo/PlaybackFeed.hpp"
#include "../Shared/ProcessingStrength.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

enum class Case { current, oldEpoch, oldConfig, expired };
float sourceSample(uint64_t frame) { return .2f + static_cast<float>(frame % 101) * .0001f; }

void mappedDetection(Case scenario, float gain = .125f, bool shortTarget = false) {
    constexpr uint32_t quantum = 240, delay = 4800;
    constexpr uint64_t epoch = 7;
    hearlo::AnalysisFeed analysis(epoch);
    auto playback = std::make_unique<hearlo::PlaybackFeed>(48000, quantum, delay, &analysis, epoch);
    playback->setProcessingEnabled(true);
    std::array<float, quantum * 2> input{}, output{};
    std::vector<float> captured;
    hearlo::SourceInterval mapped{};
    uint64_t generation = 0;
    bool submitted = false;
    for (uint64_t start = 0; start < 14400; start += quantum) {
        for (uint32_t i = 0; i < quantum; ++i) {
            input[i * 2] = sourceSample(start + i);
            input[i * 2 + 1] = -2 * input[i * 2];
        }
        require(playback->exchange(input.data(), output.data(), quantum), "Playback callback has its fixed output block");
        captured.insert(captured.end(), output.begin(), output.end());
        require(playback->process() == hearlo::PlaybackRead::processed, "Playback worker handles the normalized block");
        hearlo::AnalysisChunk chunk{};
        while (analysis.read(chunk) != hearlo::AnalysisRead::empty) generation = chunk.generation;
        const uint64_t submitAt = scenario == Case::expired ? 9600 : 4800;
        if (!submitted && start + quantum == submitAt) {
            require(analysis.mapInterval(epoch, generation, 200, shortTarget ? 600 : 1400, mapped), "Analysis interval maps to captured 48kHz audio");
            require(mapped.start == 504 && mapped.end == (shortTarget ? 1704u : 4104u), "Analysis FIR delay is removed from both boundaries");
            hearlo::DetectionSpan span{scenario == Case::oldEpoch ? epoch - 1 : epoch, 1, mapped.start, mapped.end, gain};
            require(playback->submitDetection(span), "Analysis worker can submit a bounded decision");
            if (scenario == Case::oldConfig) playback->setConfigRevision(2);
            submitted = true;
        }
    }
    require(submitted, "The test submitted an actual mapped decision");
    uint32_t lowered = 0;
    uint32_t plateau = 0;
    uint32_t attenuated = 0;
    for (uint64_t frame = 0; frame < captured.size() / 2; ++frame) {
        const float left = captured[frame * 2], right = captured[frame * 2 + 1];
        if (frame < delay + quantum) {
            require(left == 0 && right == 0, "Processing does not shorten the fixed startup buffer");
            continue;
        }
        const auto source = frame - delay - quantum;
        const auto original = sourceSample(source);
        const bool inside = source >= mapped.start && source < mapped.end;
        require(right == -2 * left, "The same gain preserves both original channels");
        if (scenario == Case::current && inside) {
            // The existing envelope computes 1 - (1 - gain), which can round
            // one float step below gain for non-binary-exact attenuation levels.
            constexpr float tolerance = 2 * std::numeric_limits<float>::epsilon();
            require(left / original >= gain - tolerance && left / original <= 1 + tolerance,
                    "Target gain stays within float rounding of the requested bound");
            if (std::abs(left / original - gain) < 1e-6f) ++plateau;
            if (left <= original * .5f) ++lowered;
            if (left < original - 1e-6f) ++attenuated;
        } else {
            require(left == original && right == -2 * original, "Normal samples and rejected decisions preserve the original PCM");
        }
    }
    const auto s = playback->detectionStatistics();
    if (scenario == Case::current) {
        require(s.acceptedSpans == 1 && s.rejectedSpans == 0 && s.expiredSpans == 0 && attenuated > 0,
                "A timely mapped decision actually attenuates the target in the playback output");
        if (shortTarget)
            require(plateau == 0, "A25ms target keeps its fade inside its interval instead of forcing a full-depth plateau");
        else
            require(lowered > 500 && plateau > 100, "A75ms target retains effective depth and a full-gain-reduction plateau");
    }
    else if (scenario == Case::expired)
        require(s.expiredSpans == 1 && s.acceptedSpans == 0, "A late decision cannot change already played audio");
    else
        require(s.rejectedSpans == 1 && s.acceptedSpans == 0, "Old route/configuration decisions are rejected at playback");
    require(s.staleStreamSpans == (scenario == Case::oldEpoch ? 1u : 0u) &&
            s.staleConfigSpans == (scenario == Case::oldConfig ? 1u : 0u) && s.invalidSpans == 0,
            "Playback reports stale route/configuration decisions separately from malformed results");
    const auto p = playback->statistics();
    require(p.capturedFrames == 14400 && p.playedFrames == 14400 && p.normalizedFrames == 14400 &&
            p.generatedFrames == 14400 && p.fault == hearlo::PlaybackFault::none,
            "Detection does not alter sample count, sample order or playback deadlines");
}

void analyzeBeforeRender() {
    hearlo::AnalysisFeed analysis(1);
    auto feed=std::make_unique<hearlo::PlaybackFeed>(48000,960,4800,&analysis);
    feed->setProcessingEnabled(true);
    std::array<float,1920> input{},output{};input.fill(1);
    for (unsigned i=0;i<5;++i) {
        require(feed->exchange(input.data(),output.data(),960,i+1),"Prime source delay");
        require(feed->process()==hearlo::PlaybackRead::processed,"Prime output queue");
    }
    const auto offered=analysis.statistics().offeredFrames;
    require(feed->exchange(input.data(),output.data(),960,6),"Capture the next real block");
    require(feed->prepare()==hearlo::PlaybackRead::processed,"Normalize and submit analysis before rendering");
    require(analysis.statistics().offeredFrames==offered+960 && feed->statistics().generatedFrames==4800,
            "The detector sees new PCM while this block is still uncommitted");
    require(feed->prepare()==hearlo::PlaybackRead::processed && analysis.statistics().offeredFrames==offered+960,
            "Repeated prepare cannot duplicate the same analysis block");
    uint64_t stamp=0;require(feed->pendingHostTime(stamp)&&stamp==6,"Prepared block keeps its callback clock");
    require(feed->submitDetection({1,1,0,960,0,144,hearlo::FadeCurve::amplitude,144}),"Accept a decision between analysis and render");
    require(feed->render()==hearlo::PlaybackRead::processed && feed->render()==hearlo::PlaybackRead::empty,
            "Rendering commits each block exactly once");
    require(feed->exchange(input.data(),output.data(),960,7),"The next original callback receives processed audio");
    require(output[0]==1 && output[1918]==1,"The accepted interval retains its two bounded edges");
    for(unsigned frame=144;frame<815;++frame)
        require(output[frame*2]==0 && output[frame*2+1]==0,"In-period decision reaches this block without more delay");
    require(feed->statistics().generatedFrames==5760 && feed->detectionStatistics().acceptedSpans==1,
            "Split work preserves frame and decision accounting");
}
}

int main() {
    analyzeBeforeRender();
    mappedDetection(Case::current);
    mappedDetection(Case::oldEpoch);
    mappedDetection(Case::oldConfig);
    mappedDetection(Case::expired);
    mappedDetection(Case::current, .125f, true);
    for (const auto strength : {hearlo::ProcessingStrength::gentle, hearlo::ProcessingStrength::strong}) {
        mappedDetection(Case::current, hearlo::processingGain(strength));
        mappedDetection(Case::current, hearlo::processingGain(strength), true);
        mappedDetection(Case::oldConfig, hearlo::processingGain(strength));
    }
    std::cout << "PASS: mapped playback gain, stereo preservation, route/configuration isolation and late-result rejection\n";
}
