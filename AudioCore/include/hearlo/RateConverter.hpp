#pragma once

#include <array>
#include <cstdint>

namespace hearlo {

// Single worker owner. Converts device PCM to/from the 48kHz processing timeline,
// preserving channels. Equal rates are copied without filtering.
class RateConverter {
public:
    static constexpr uint32_t taps = 193;
    static constexpr uint32_t groupDelay = (taps - 1) / 2;
    static constexpr uint32_t maxPhases = 160;
    static constexpr bool supportsDeviceRate(double rate) noexcept {
        return rate == 8000 || rate == 16000 || rate == 24000 || rate == 32000 || rate == 44100 || rate == 48000;
    }

    RateConverter(uint32_t inputRate, uint32_t outputRate, uint32_t channels);
    void reset() noexcept;
    uint64_t outputCapacityFor(uint32_t frames) const noexcept;
    // Insufficient capacity consumes nothing. Input/output buffers must not overlap.
    bool process(const float* input, uint32_t frames, float* output,
                 uint32_t capacity, uint32_t& written) noexcept;
    uint64_t inputFrames() const noexcept { return inputFrames_; }
    uint64_t outputFrames() const noexcept { return outputFrames_; }
    uint32_t delayInputFrames() const noexcept { return inputRate_ == outputRate_ ? 0 : groupDelay; }

private:
    uint32_t inputRate_;
    uint32_t outputRate_;
    uint32_t channels_;
    uint32_t phases_;
    uint32_t step_;
    std::array<std::array<float, taps>, maxPhases> coefficients_{};
    std::array<std::array<float, 2>, taps> history_{};
    uint32_t position_ = 0;
    uint32_t phase_ = 0;
    uint64_t inputFrames_ = 0;
    uint64_t outputFrames_ = 0;
};

}
