#include "hearlo/AnalysisResampler.hpp"
#include "hearlo/DelayLine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

std::vector<float> convert(const std::vector<float>& input, uint32_t channels,
                           const std::vector<uint32_t>& chunks) {
    hearlo::AnalysisResampler resampler(channels);
    resampler.reset(7);
    const auto frames = static_cast<uint32_t>(input.size() / channels);
    std::vector<float> output((frames + 2) / 3);
    uint32_t offset = 0, written = 0;
    size_t step = 0;
    while (offset < frames) {
        const auto count = std::min(chunks[step++ % chunks.size()], frames - offset);
        uint32_t produced = 0;
        const auto expected = resampler.outputCapacityFor(count);
        require(resampler.process(input.data() + offset * channels, count, output.data() + written,
                                  static_cast<uint32_t>(output.size()) - written, produced), "Output capacity suffices");
        require(produced == expected, "Output sizing follows the decimation phase");
        offset += count;
        written += produced;
    }
    require(written == output.size() && resampler.inputFrames() == frames && resampler.outputFrames() == written,
            "Sample counts do not drift across chunk boundaries");
    return output;
}

void chunkingAndCausality() {
    std::vector<float> source(10001);
    for (size_t i = 0; i < source.size(); ++i) source[i] = std::sin(i * .131) * .3f;
    const auto original = source;
    const auto whole = convert(source, 1, {10001});
    const auto chunked = convert(source, 1, {0, 1, 2, 7, 128, 256, 480, 1024});
    require(whole == chunked && source == original, "Arbitrary partitioning is bit exact and input is immutable");
    constexpr uint32_t cutoff = 4001;
    std::fill(source.begin() + cutoff, source.end(), 1.0f);
    const auto changed = convert(source, 1, {256});
    require(std::equal(whole.begin(), whole.begin() + (cutoff + 2) / 3, changed.begin()),
            "Uncaptured future samples cannot change any available analysis output");
}

void responseAndDownmix() {
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> mono(48000, .25f), stereo(mono.size() * 2);
    auto dc = convert(mono, 1, {256});
    for (size_t i = 1600; i < dc.size(); ++i) require(std::abs(dc[i] - .25f) < 1e-6f, "DC gain is unity");
    for (const double hz : {100., 1000., 6000., 8000., 9000., 12000., 20000., 23000.}) {
        for (size_t i = 0; i < mono.size(); ++i) mono[i] = static_cast<float>(std::cos(2 * pi * hz * i / 48000));
        const auto output = convert(mono, 1, {480});
        double energy = 0;
        for (size_t i = 1600; i < output.size(); ++i) energy += output[i] * output[i];
        const double gain = std::sqrt(energy / (output.size() - 1600)) * std::sqrt(2.0);
        if (hz <= 6000) require(std::abs(gain - 1) < .001, "Speech passband is within 0.1 percent amplitude");
        else require(gain < 1e-4, "Aliased high-frequency tones are suppressed by at least 80dB");
    }
    for (size_t i = 0; i < mono.size(); ++i) {
        stereo[i * 2] = mono[i];
        stereo[i * 2 + 1] = -mono[i];
    }
    for (float sample : convert(stereo, 2, {127})) require(sample == 0, "Opposite stereo channels cancel only in analysis");
    for (size_t i = 0; i < mono.size(); ++i) stereo[i * 2 + 1] = mono[i];
    require(convert(stereo, 2, {128}) == convert(mono, 1, {256}), "Equal stereo channels retain mono level");
}

void capacityResetAndCoordinates() {
    hearlo::AnalysisResampler resampler(1);
    resampler.reset(10);
    std::vector<float> source(1200), output(400, 42);
    source[300] = 1;
    uint32_t written = 99;
    require(!resampler.process(source.data(), 1200, output.data(), 399, written) && written == 0,
            "Insufficient output capacity fails without consuming input");
    require(resampler.inputFrames() == 0 && resampler.outputFrames() == 0 && output[0] == 42,
            "Capacity failure leaves all state and destination unchanged");
    require(resampler.process(source.data(), 1200, output.data(), 400, written), "Impulse is accepted after retry");
    const auto peak = static_cast<uint64_t>(std::max_element(output.begin(), output.end()) - output.begin());
    require(peak == 132, "Impulse group delay is 96 source frames (2ms)");
    hearlo::SourceInterval mapped{};
    require(resampler.mapInterval(10, peak, peak + 1, mapped) && mapped.start == 300 && mapped.end == 303,
            "Analysis peak maps to the original impulse rather than its delayed index");
    require(resampler.mapInterval(10, 0, 33, mapped) && mapped.start == 0 && mapped.end == 3,
            "Startup coordinates clip negative time to zero");
    require(!resampler.mapInterval(10, 0, 32, mapped), "Entirely negative startup interval is empty");
    require(!resampler.mapInterval(9, 100, 200, mapped), "Old epoch is rejected");
    require(!resampler.mapInterval(10, 200, 200, mapped), "Empty interval is rejected");
    require(!resampler.mapInterval(10, 200, 199, mapped), "Reversed interval is rejected");
    require(!resampler.mapInterval(10, 100, 401, mapped), "Not-yet-produced analysis cannot map to playback");
    require(!resampler.mapInterval(10, 0, std::numeric_limits<uint64_t>::max(), mapped), "Untrusted huge index is rejected");
    require(resampler.mapInterval(10, 300, 400, mapped) && mapped.end <= resampler.inputFrames(),
            "Valid endpoint cannot extend past captured audio");
    resampler.reset(11);
    std::fill(source.begin(), source.end(), 0);
    require(resampler.process(source.data(), 1200, output.data(), 400, written), "New epoch accepts audio");
    for (const auto sample : output) require(sample == 0, "Reset erases old filter history");
    require(!resampler.mapInterval(10, 100, 200, mapped), "Reset invalidates pending old analysis");
}

void nativePlaybackMapping() {
    hearlo::AnalysisResampler analysis(2);
    hearlo::DelayLine playback(48000, 2, 4800);
    analysis.reset(8);
    playback.setEnabled(true);
    playback.reset(8, 1);
    std::vector<float> source(4800 * 2), played(source.size()), mono(1600);
    for (size_t i = 0; i < source.size() / 2; ++i) { source[i * 2] = .5f; source[i * 2 + 1] = -.25f; }
    playback.process(source.data(), played.data(), 4800);
    uint32_t written = 0;
    require(analysis.process(source.data(), 4800, mono.data(), 1600, written), "Analysis consumes captured stereo copy");
    hearlo::SourceInterval mapped{};
    require(analysis.mapInterval(8, 1000, 1200, mapped), "Observed interval is mapped");
    require(mapped.start == 2904 && mapped.end == 3504, "Both interval endpoints include filter delay");
    require(playback.submit({8, 1, mapped.start, mapped.end, .1f}), "Native playback receives mapped detection");
    playback.process(source.data(), played.data(), 4800);
    for (size_t frame = 0; frame < 4800; ++frame) {
        require(played[frame * 2 + 1] == played[frame * 2] * -.5f, "Playback preserves original stereo relationship");
        if (frame < mapped.start || frame >= mapped.end)
            require(played[frame * 2] == .5f, "Mapped processing never attenuates outside the confirmed source interval");
    }
    require(played[3200 * 2] < .25f, "Mapped 48kHz interval receives audible-depth attenuation");
    require(playback.submit({8, 1, mapped.start, mapped.end, .1f}), "Expired result can be queued for validation");
    playback.process(source.data(), played.data(), 4800);
    require(played == source && playback.statistics().expiredSpans == 1, "Late mapped results retain raw stereo output");
}
}

int main() {
    chunkingAndCausality();
    responseAndDownmix();
    capacityResetAndCoordinates();
    nativePlaybackMapping();
    std::cout << "PASS: causal decimation, phase/count stability, frequency response, reset, coordinates, 48kHz stereo gain\n";
}
