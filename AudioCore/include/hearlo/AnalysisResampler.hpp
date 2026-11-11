#pragma once

#include <array>
#include <cstdint>

namespace hearlo {

struct SourceInterval {
    uint64_t start;
    uint64_t end;
};

// Single worker-thread owner. Input is contiguous 48kHz mono/interleaved stereo;
// output is 16kHz mono. Playback never uses these filtered samples.
class AnalysisResampler {
public:
    static constexpr uint32_t inputRate = 48000;
    static constexpr uint32_t outputRate = 16000;
    static constexpr uint32_t ratio = 3;
    static constexpr uint32_t taps = 193;
    static constexpr uint32_t groupDelay = (taps - 1) / 2;

    explicit AnalysisResampler(uint32_t channels);
    // Reset alongside the detector and playback timeline on discontinuity.
    void reset(uint64_t streamEpoch) noexcept;
    uint32_t outputCapacityFor(uint32_t inputFrames) const noexcept;
    // Insufficient capacity leaves the stream untouched. Buffers must not overlap.
    bool process(const float* input, uint32_t frames, float* output,
                 uint32_t capacity, uint32_t& written) noexcept;
    // Half-open analysis indices, including startup samples; no tail flush.
    // Returns false for stale, empty or unobserved intervals.
    bool mapInterval(uint64_t streamEpoch, uint64_t start, uint64_t end,
                     SourceInterval& result) const noexcept;
    uint64_t inputFrames() const noexcept { return inputFrames_; }
    uint64_t outputFrames() const noexcept { return outputFrames_; }

private:
    uint32_t channels_;
    std::array<float, taps> coefficients_{};
    std::array<float, taps> history_{};
    uint32_t position_ = 0;
    uint32_t phase_ = 0;
    uint64_t epoch_ = 0;
    uint64_t inputFrames_ = 0;
    uint64_t outputFrames_ = 0;
};

}
