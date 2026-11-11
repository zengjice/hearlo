#include "MeasurementBuffer.hpp"
#include <array>
#include <cstdlib>
#include <iostream>

namespace {
using namespace hearlo::measurement;
void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
AudioTimeStamp stamp(uint64_t frame) {
    AudioTimeStamp result{};
    result.mFlags = kAudioTimeStampSampleHostTimeValid;
    result.mSampleTime = 12345.5 + frame;
    result.mHostTime = 900000 + 500 * frame;
    return result;
}
void recordsRealSamplesAndHardwareTimes() {
    std::array<float, 8> pcm{.1f, .9f, .2f, .8f, .3f, .7f, .4f, .6f};
    AudioBufferList input{1, {{2, sizeof(pcm), pcm.data()}}};
    InputRecording capture(4, 8, 2);
    for (uint64_t f : {0, 4}) {
        const auto t = stamp(f); capture.record(&input, &t);
    }
    require(capture.log.frameCount == 8 && capture.log.blockCount == 2, "Capture accounts for every block");
    for (size_t i = 0; i < 8; ++i) require(capture.samples[i] == pcm[(i % 4) * 2], "Explicit first channel is captured");
    require(capture.log.blocks[1].sampleTime == 12349.5 && capture.log.blocks[1].hostTicks == 902000,
            "Input hardware timestamps survive unchanged");
    const auto t = stamp(8); capture.record(&input, &t);
    require(capture.log.failure == Failure::capacity && capture.log.frameCount == 8, "Capture is bounded without overwrite");
}
void stimulusStartAndTail() {
    std::array<float, 8> pcm{};
    AudioBufferList output{1, {{2, sizeof(pcm), pcm.data()}}};
    const std::vector<float> reference{.001f, -.002f, .003f, -.004f, .005f, -.006f};
    StimulusPlayback source(4, 20, 2, reference);
    auto t = stamp(0); source.render(&output, &t);
    require(source.startFrame == StimulusPlayback::notStarted, "No sound before explicit GO");
    for (float value : pcm) require(value == 0, "Waiting output is silence");
    source.requested = true;
    for (uint64_t f : {4, 8, 12}) {
        t = stamp(f); source.render(&output, &t);
        for (size_t n = 0; n < 4; ++n) {
            const auto index = f - 4 + n;
            const float expected = index < reference.size() ? reference[index] : 0.f;
            require(pcm[n * 2] == expected && pcm[n * 2 + 1] == expected, "Stimulus crosses callback boundaries exactly");
        }
    }
    require(source.startFrame == 4 && source.log.blocks[1].frame == 4, "Onset uses the output callback sample coordinate");
}
void planarOutputAndBadLayouts() {
    struct TwoBuffers { UInt32 count; AudioBuffer buffers[2]; };
    std::array<float, 4> left{}, right{};
    TwoBuffers data{2, {{1, sizeof(left), left.data()}, {1, sizeof(right), right.data()}}};
    auto* output = reinterpret_cast<AudioBufferList*>(&data);
    StimulusPlayback source(4, 12, 2, {.001f, .002f, .003f, .004f});
    source.requested = true;
    auto t = stamp(0); source.render(output, &t);
    require(left == right && left[2] == .003f, "Planar output preserves both channels");
    data.buffers[1].mDataByteSize = sizeof(float) * 3;
    t = stamp(4); source.render(output, &t);
    require(source.log.failure == Failure::layout && source.log.frameCount == 4, "Changed layout stops measurement");
    for (float value : left) require(value == 0, "Bad output layout is silenced");
}
void invalidTimesAndPCM() {
    std::array<float, 4> pcm{};
    AudioBufferList input{1, {{1, sizeof(pcm), pcm.data()}}};
    for (int variant = 0; variant < 3; ++variant) {
        InputRecording capture(4, 8, 1); auto t = stamp(0);
        if (variant == 0) t.mFlags = kAudioTimeStampSampleTimeValid;
        if (variant == 1) t.mHostTime = 0;
        if (variant == 2) t.mSampleTime = std::numeric_limits<double>::quiet_NaN();
        capture.record(&input, &t);
        require(capture.log.failure == Failure::timestamp && capture.log.frameCount == 0, "Missing or invalid clock fails");
    }
    InputRecording capture(4, 8, 1); const auto t = stamp(0);
    pcm[2] = std::numeric_limits<float>::infinity(); capture.record(&input, &t);
    require(capture.log.failure == Failure::nonfinite && capture.log.frameCount == 0, "Invalid input is not a complete capture");
    for (float bad : {.02f, std::numeric_limits<float>::quiet_NaN()}) {
        bool rejected = false;
        try { StimulusPlayback source(4, 8, 1, {bad}); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Stimulus cannot exceed its fixed level");
    }
}
} // namespace
int main() {
    recordsRealSamplesAndHardwareTimes(); stimulusStartAndTail(); planarOutputAndBadLayouts(); invalidTimesAndPCM();
    std::cout << "Measurement buffer: capture, timestamps, bounded storage, stimulus and failure controls passed\n";
}
