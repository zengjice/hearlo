#include "hearlo/LogMelFeatures.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hearlo {

LogMelFeatures::LogMelFeatures()
    : setup_(vDSP_DFT_zop_CreateSetupD(nullptr, fftSize, vDSP_DFT_FORWARD)) {
    if (!setup_) throw std::runtime_error("Cannot create log-Mel DFT setup");
    constexpr double pi = 3.14159265358979323846;
    for (uint32_t i = 0; i < window; ++i)
        hann_[i] = static_cast<float>(.5 - .5 * std::cos(2 * pi * i / (window - 1)));

    const double low = 2595 * std::log10(1 + 60.0 / 700);
    const double high = 2595 * std::log10(1 + 7600.0 / 700);
    std::array<double, bins + 2> centers{};
    for (uint32_t i = 0; i < centers.size(); ++i)
        centers[i] = 700 * (std::pow(10, (low + (high - low) * i / (bins + 1)) / 2595) - 1);
    for (uint32_t bin = 0; bin < bins; ++bin) {
        for (uint32_t k = 0; k <= fftSize / 2; ++k) {
            const double hz = k * 16000.0 / fftSize;
            const double rising = (hz - centers[bin]) / (centers[bin + 1] - centers[bin]);
            const double falling = (centers[bin + 2] - hz) / (centers[bin + 2] - centers[bin + 1]);
            filters_[bin][k] = static_cast<float>(std::max(0.0, std::min(rising, falling)));
        }
    }
}

LogMelFeatures::~LogMelFeatures() { vDSP_DFT_DestroySetupD(setup_); }

void LogMelFeatures::reset() noexcept {
    history_.fill(0);
    pending_ = 0;
}

uint32_t LogMelFeatures::outputCapacityFor(uint32_t samples) const noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(pending_) + samples) / hop);
}

bool LogMelFeatures::process(const float* input, uint32_t samples, float* output,
                             uint32_t capacity, uint32_t& written) noexcept {
    written = 0;
    if (capacity < outputCapacityFor(samples)) return false;
    uint32_t offset = 0;
    while (offset < samples) {
        const uint32_t count = std::min(hop - pending_, samples - offset);
        std::copy_n(input + offset, count, history_.data() + hop + pending_);
        offset += count;
        pending_ += count;
        if (pending_ == hop) {
            emit(output + static_cast<size_t>(written++) * bins);
            std::copy_n(history_.data() + hop, hop, history_.data());
            pending_ = 0;
        }
    }
    return true;
}

void LogMelFeatures::emit(float* output) noexcept {
    // Match float32 window multiplication and complex64 rounding in NumPy 2.2.
    // Complex DFT avoids the factor-of-two scaling of vDSP's real DFT API.
    for (uint32_t i = 0; i < window; ++i) realInput_[i] = history_[i] * hann_[i];
    vDSP_DFT_ExecuteD(setup_, realInput_.data(), imaginaryInput_.data(),
                      realOutput_.data(), imaginaryOutput_.data());
    std::array<float, fftSize / 2 + 1> power{};
    for (uint32_t i = 0; i < power.size(); ++i) {
        const float magnitude = std::hypot(static_cast<float>(realOutput_[i]),
                                           static_cast<float>(imaginaryOutput_[i]));
        power[i] = magnitude * magnitude;
    }
    for (uint32_t bin = 0; bin < bins; ++bin) {
        float energy = 0;
        for (uint32_t i = 0; i < power.size(); ++i) energy += power[i] * filters_[bin][i];
        output[bin] = std::log(std::max(energy, 1e-8f));
    }
}

}
