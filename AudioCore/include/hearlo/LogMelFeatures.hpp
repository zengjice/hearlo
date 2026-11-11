#pragma once

#include <Accelerate/Accelerate.h>
#include <array>
#include <cstdint>

namespace hearlo {

// Single worker owner; 16kHz mono input. Matches the research model's trailing
// 20ms Hann window, 10ms hop and 40 unnormalized Mel filters (60..7600Hz).
class LogMelFeatures {
public:
    static constexpr uint32_t hop = 160;
    static constexpr uint32_t window = 320;
    static constexpr uint32_t bins = 40;
    static constexpr uint32_t fftSize = 512;

    LogMelFeatures();
    ~LogMelFeatures();
    LogMelFeatures(const LogMelFeatures&) = delete;
    LogMelFeatures& operator=(const LogMelFeatures&) = delete;

    void reset() noexcept;
    uint32_t outputCapacityFor(uint32_t samples) const noexcept;
    // Capacity/written count feature rows, each containing `bins` floats.
    // Short capacity consumes nothing. Buffers must not overlap. No tail padding:
    // only complete hops emit rows; reset discards partial input and past history.
    bool process(const float* input, uint32_t samples, float* output,
                 uint32_t capacity, uint32_t& written) noexcept;

private:
    void emit(float* output) noexcept;
    vDSP_DFT_SetupD setup_;
    std::array<float, window> history_{};
    std::array<float, window> hann_{};
    std::array<std::array<float, fftSize / 2 + 1>, bins> filters_{};
    alignas(64) std::array<double, fftSize> realInput_{};
    alignas(64) std::array<double, fftSize> imaginaryInput_{};
    alignas(64) std::array<double, fftSize> realOutput_{};
    alignas(64) std::array<double, fftSize> imaginaryOutput_{};
    uint32_t pending_ = 0;
};

}
