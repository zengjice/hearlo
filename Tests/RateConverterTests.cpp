#include "hearlo/RateConverter.hpp"
#include "hearlo/AnalysisResampler.hpp"
#include "hearlo/DelayLine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

std::vector<float> convert(const std::vector<float>& input, uint32_t rate, uint32_t channels,
                           const std::vector<uint32_t>& chunks, uint32_t outputRate = 48000) {
    hearlo::RateConverter capture(rate, outputRate, channels);
    const auto frames = static_cast<uint32_t>(input.size() / channels);
    const auto capacity = capture.outputCapacityFor(frames);
    std::vector<float> result(capacity * channels);
    uint32_t offset = 0, written = 0;
    size_t step = 0;
    while (offset < frames) {
        const auto count = std::min(chunks[step++ % chunks.size()], frames - offset);
        const auto expected = capture.outputCapacityFor(count);
        uint32_t produced = 0;
        require(capture.process(input.data() + offset * channels, count, result.data() + written * channels,
                                static_cast<uint32_t>(capacity) - written, produced), "Capacity accepts chunk");
        require(produced == expected, "Capacity predicts the exact fractional phase output count");
        offset += count;
        written += produced;
    }
    require(written == capacity && capture.inputFrames() == frames && capture.outputFrames() == capacity,
            "Sample counts do not depend on chunk partitioning");
    return result;
}

void chunksAndCausality() {
    for (const uint32_t rate : {44100, 48000}) for (const uint32_t outputRate : {44100, 48000}) {
        std::vector<float> source(rate * 2 + 51);
        for (size_t i = 0; i < source.size(); ++i) source[i] = std::sin(i * .33) * .3f;
        const auto original = source;
        const auto whole = convert(source, rate, 1, {static_cast<uint32_t>(source.size())}, outputRate);
        require(whole == convert(source, rate, 1, {0, 1, 2, 13, 127, 256, 441, 480, 1024}, outputRate) && source == original,
                "Chunks are bit-identical and input is not changed");
        constexpr uint32_t cutoff = 4001;
        std::fill(source.begin() + cutoff, source.end(), -.75f);
        const auto changed = convert(source, rate, 1, {1, 71, 193}, outputRate);
        const auto available = (static_cast<uint64_t>(cutoff) * outputRate + rate - 1) / rate;
        require(std::equal(whole.begin(), whole.begin() + available, changed.begin()), "Future audio cannot alter available output");
        if (rate == outputRate) require(whole == original, "Equal rates are bit-exact with zero added filter delay");
    }
}

void headsetRates() {
    constexpr double pi = 3.14159265358979323846;
    for (const uint32_t deviceRate : {8000,16000,24000,32000}) {
        for (const bool capture : {false,true}) {
            const auto rate = capture ? deviceRate : 48000;
            const auto outputRate = capture ? 48000 : deviceRate;
            for (const bool stopBand : {false,true}) {
                if (capture && stopBand) continue;
                const double hz = stopBand ? .55 * deviceRate : 1000;
                std::vector<float> source(rate * 2);
                for (uint32_t i=0;i<rate;++i) {
                    source[2*i] = .5 * std::cos(2*pi*hz*i/rate);
                    source[2*i+1] = .25f;
                }
                const auto output = convert(source,rate,2,{1,13,128,255,480},outputRate);
                require(output == convert(source,rate,2,{rate},outputRate), "Headset conversion is independent of callback partition");
                double error=0;
                for (uint32_t i=outputRate/10;i<outputRate;++i) {
                    const double expected = stopBand ? 0 : .5*std::cos(2*pi*hz*(double(i)/outputRate-96.0/rate));
                    error += std::pow(output[2*i]-expected,2);
                    require(std::abs(output[2*i+1]-.25f)<1e-6, "Headset phases preserve DC without channel leakage");
                }
                require(std::sqrt(error/(outputRate-outputRate/10))/(.5/std::sqrt(2.0)) < 1e-4,
                        "Headset passband/delay or alias rejection must meet 80dB reference");
                std::fill(source.begin()+8000,source.end(),-.75f);
                const auto changed=convert(source,rate,2,{1,127},outputRate);
                const auto available=(uint64_t(4000)*outputRate+rate-1)/rate;
                require(std::equal(output.begin(),output.begin()+available*2,changed.begin()), "Headset conversion remains causal");
            }
        }
    }
    bool rejected=false;
    try { hearlo::RateConverter invalid(8000,44100,2); } catch (const std::invalid_argument&) { rejected=true; }
    require(rejected, "Unsupported direct pairs cannot overrun the phase table; route through 48kHz");
}

void responseAndChannels() {
    constexpr double pi = 3.14159265358979323846;
    for (const uint32_t rate : {44100, 48000}) {
        const uint32_t outputRate = rate == 44100 ? 48000 : 44100;
        std::vector<float> source(rate * 2);
        for (const double hz : {100., 1000., 6000., 12000., 18000., 22000.}) {
            for (uint32_t i = 0; i < rate; ++i) {
                source[i * 2] = static_cast<float>(.5 * std::cos(2 * pi * hz * i / rate));
                source[i * 2 + 1] = .25f;
            }
            const auto output = convert(source, rate, 2, {1, 127, 256, 441}, outputRate);
            double error = 0;
            for (uint32_t i = outputRate / 10; i < outputRate; ++i) {
                const double expected = hz <= 18000 ? .5 * std::cos(2 * pi * hz * (static_cast<double>(i) / outputRate - 96.0 / rate)) : 0;
                error += std::pow(output[i * 2] - expected, 2);
                require(std::abs(output[i * 2 + 1] - .25f) < 1e-6, "DC is constant in every phase without channel leakage");
            }
            const double relative = std::sqrt(error / (outputRate - outputRate / 10)) / (.5 / std::sqrt(2.0));
            require(relative < 1e-4, "Bandlimited waveform, fractional phase and delay match the analytic signal to 80dB");
        }
        std::fill(source.begin(), source.end(), 0);
        source[441 * 2] = 1;
        const auto impulse = convert(source, rate, 2, {256}, outputRate);
        for (uint32_t i = 0; i < outputRate; ++i) require(impulse[i * 2 + 1] == 0, "A left impulse never leaks into right channel");
    }
}

void capacityAndReset() {
    hearlo::RateConverter capture(44100, 48000, 2);
    std::vector<float> input(882, .2f), output(960, 42.f);
    uint32_t written = 99;
    require(capture.delayInputFrames() == 96 && capture.outputCapacityFor(441) == 480, "Exact 10ms ratio and declared delay");
    require(capture.outputCapacityFor(std::numeric_limits<uint32_t>::max()) > std::numeric_limits<uint32_t>::max(),
            "Capacity does not wrap at 32-bit input counts");
    require(!capture.process(input.data(), 441, output.data(), 479, written) && written == 0 &&
            capture.inputFrames() == 0 && capture.outputFrames() == 0 && output[0] == 42.f,
            "Capacity failure consumes no source or destination");
    require(capture.process(input.data(), 441, output.data(), 480, written) && written == 480, "Retry succeeds");
    capture.reset();
    require(capture.inputFrames() == 0 && capture.outputFrames() == 0, "Reset clears count and phase");
    std::fill(input.begin(), input.end(), 0);
    require(capture.process(input.data(), 441, output.data(), 480, written), "Reset accepts a new stream");
    for (auto value : output) require(value == 0, "Reset cannot leak previous stream history");
    for (const auto rate : {0, 22050, 96000}) {
        bool rejected = false;
        try { hearlo::RateConverter invalid(rate, 48000, 2); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Unsupported formats are rejected explicitly");
        rejected = false;
        try { hearlo::RateConverter invalid(48000, rate, 2); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Unsupported output rates are rejected explicitly");
    }
    for (const auto channels : {0, 3}) {
        bool rejected = false;
        try { hearlo::RateConverter invalid(48000, 44100, channels); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Unsupported channel counts are rejected explicitly");
    }
    hearlo::RateConverter playback(48000, 44100, 2);
    require(playback.delayInputFrames() == 96 && playback.outputCapacityFor(480) == 441,
            "Playback conversion has exact 10ms ratio and 2ms filter delay");
    require(playback.outputCapacityFor(std::numeric_limits<uint32_t>::max()) ==
            (static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) * 147 + 159) / 160,
            "Decimation capacity uses 64-bit arithmetic");
    bool skipped = false;
    std::fill(input.begin(), input.end(), .2f);
    for (uint32_t i = 0; i < 160; ++i) {
        const auto count = playback.outputCapacityFor(1);
        if (count) {
            const auto consumed = playback.inputFrames();
            require(!playback.process(input.data(), 1, nullptr, 0, written) && playback.inputFrames() == consumed,
                    "Insufficient capacity at any phase consumes nothing");
        } else skipped = true;
        require(playback.process(input.data(), 1, count ? output.data() : nullptr, count, written) && written == count,
                "A skipped decimation output consumes input without touching output");
    }
    require(skipped && playback.inputFrames() == 160 && playback.outputFrames() == 147, "All fractional phases conserve duration");
    playback.reset();
    require(playback.inputFrames() == 0 && playback.outputFrames() == 0, "Playback reset clears counts");
    std::fill(input.begin(), input.end(), 0);
    require(playback.process(input.data(), 441, output.data(), 480, written), "Playback restarts after reset");
    for (uint32_t i = 0; i < written * 2; ++i) require(output[i] == 0, "Playback reset clears filter history");
}

void physicalPlaybackTimeline() {
    constexpr double pi = 3.14159265358979323846;
    for (const uint32_t inputRate : {8000,16000,24000,32000,44100,48000}) for (const uint32_t outputRate : {8000,16000,24000,32000,44100,48000}) {
        const auto run = [&](bool attenuate) {
            hearlo::RateConverter capture(inputRate, 48000, 2), output(48000, outputRate, 2);
            hearlo::DelayLine line(48000, 2, 4800);
            line.setEnabled(attenuate);
            line.reset(1, 1);
            std::vector<float> source(inputRate / 100 * 2), normalized(960), delayed(960), played(outputRate * 2);
            uint32_t captured = 0, written = 0, total = 0;
            for (uint32_t block = 0; block < 100; ++block) {
                for (uint32_t i = 0; i < inputRate / 100; ++i) for (uint32_t ch = 0; ch < 2; ++ch) {
                    const double t = (block * (inputRate / 100) + i) / static_cast<double>(inputRate);
                    source[i * 2 + ch] = static_cast<float>(.2 * std::cos(2 * pi * (ch ? 880 : 440) * t));
                }
                require(capture.process(source.data(), inputRate / 100, normalized.data(), 480, captured) && captured == 480,
                        "Capture feeds the common 48kHz timeline");
                line.process(normalized.data(), delayed.data(), captured);
                if (attenuate && block == 29)
                    require(line.submit({1, 1, 12000, 14400, .1f}), "Captured detection enters the fixed playback buffer");
                require(output.process(delayed.data(), captured, played.data() + total * 2, outputRate - total, written),
                        "48kHz delayed PCM reaches the requested output rate");
                total += written;
            }
            require(total == outputRate && line.statistics().capturedFrames == 48000, "One source second produces exactly one output second");
            if (attenuate) require(line.statistics().acceptedSpans == 1, "Detection is applied exactly once");
            return played;
        };
        const auto raw = run(false), processed = run(true);
        const double delay = .1 + (inputRate != 48000 ? 96.0 / inputRate : 0) + (outputRate != 48000 ? .002 : 0);
        for (uint32_t ch = 0; ch < 2; ++ch) {
            double error = 0, originalPower = 0, processedPower = 0;
            uint32_t count = 0;
            for (uint32_t i = outputRate / 5; i < outputRate * 4 / 5; ++i) {
                const double t = static_cast<double>(i) / outputRate;
                const double expected = .2 * std::cos(2 * pi * (ch ? 880 : 440) * (t - delay));
                error += std::pow(raw[i * 2 + ch] - expected, 2);
                ++count;
                if (t >= .36 && t < .375) {
                    originalPower += std::pow(raw[i * 2 + ch], 2);
                    processedPower += std::pow(processed[i * 2 + ch], 2);
                }
                if (t < .35 || t >= .405)
                    require(raw[i * 2 + ch] == processed[i * 2 + ch], "Gain changes stay inside the interval plus finite output FIR support");
            }
            require(std::sqrt(error / count) / (.2 / std::sqrt(2.0)) < 1e-4,
                    "Physical output waveform includes the fixed 100ms buffer and only declared filter delays");
            require(std::abs(std::sqrt(processedPower / originalPower) - .1) < 1e-5,
                    "Both physical output channels retain the intended 20dB plateau attenuation");
        }
    }
}

void analysisAndPlaybackTimeline() {
    std::vector<float> input(4410 * 2, .25f);
    auto captured = convert(input, 44100, 2, {127, 256});
    hearlo::AnalysisResampler analysis(2);
    analysis.reset(8);
    std::vector<float> mono(1600), played(captured.size());
    uint32_t written = 0;
    require(analysis.process(captured.data(), 4800, mono.data(), 1600, written), "44.1kHz capture reaches the existing analysis chain");
    hearlo::SourceInterval interval{};
    require(analysis.mapInterval(8, 1000, 1200, interval), "Analysis maps to the converted 48kHz playback timeline");
    require(interval.start == 2904 && interval.end == 3504, "Capture delay is already in playback; do not subtract it twice");
    hearlo::DelayLine playback(48000, 2, 4800);
    playback.setEnabled(true);
    playback.reset(8, 1);
    playback.process(captured.data(), played.data(), 4800);
    require(playback.submit({8, 1, interval.start, interval.end, .1f}), "Mapped detection is accepted");
    playback.process(captured.data(), played.data(), 4800);
    for (uint32_t frame = 0; frame < 4800; ++frame) {
        if (frame < interval.start || frame >= interval.end)
            require(played[frame * 2] == captured[frame * 2], "Outside the detection, converted source remains unchanged");
        require(played[frame * 2] == played[frame * 2 + 1], "Both original channels use the same gain");
    }
    require(played[3200 * 2] < .125f, "Converted source receives the intended attenuation");
    analysis.reset(9);
    playback.reset(9, 1);
    require(!analysis.mapInterval(8, 1000, 1200, interval), "Timeline reset invalidates old analysis");
    std::fill(input.begin(), input.end(), 0);
    input[345 * 2] = 1;
    input[345 * 2 + 1] = -.5f;
    captured = convert(input, 44100, 2, {127, 256});
    require(analysis.process(captured.data(), 4800, mono.data(), 1600, written), "Cascade accepts a known impulse");
    const auto peak = static_cast<uint64_t>(std::max_element(mono.begin(), mono.end()) - mono.begin());
    require(peak == 192, "Cascade impulse includes 96/44100 seconds plus 96/48000 seconds of filter delay");
    require(analysis.mapInterval(9, peak, peak + 1, interval) && interval.start == 480 && interval.end == 483,
            "Analysis impulse maps back to the actual converted playback impulse");
    require(captured[480 * 2] > captured[479 * 2] && captured[480 * 2] > captured[481 * 2],
            "Converted playback peak has only the capture filter delay");
}
}

int main() {
    chunksAndCausality();
    headsetRates();
    responseAndChannels();
    capacityAndReset();
    analysisAndPlaybackTimeline();
    physicalPlaybackTimeline();
    std::cout << "PASS: bidirectional rate conversion, phase, stereo, causality, reset, analysis mapping and physical-rate gain\n";
}
