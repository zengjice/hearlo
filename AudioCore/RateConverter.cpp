#include "hearlo/RateConverter.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace hearlo {

RateConverter::RateConverter(uint32_t inputRate, uint32_t outputRate, uint32_t channels)
    : inputRate_(inputRate), outputRate_(outputRate), channels_(channels) {
    if (!supportsDeviceRate(inputRate) || !supportsDeviceRate(outputRate) ||
        (inputRate != outputRate && inputRate != 48000 && outputRate != 48000) ||
        (channels != 1 && channels != 2))
        throw std::invalid_argument("Rate conversion requires a supported device rate and the 48kHz processing rate");
    const auto divisor = std::gcd(inputRate, outputRate);
    phases_ = outputRate / divisor;
    step_ = inputRate / divisor;
    if (inputRate == outputRate) return;
    constexpr double pi = 3.14159265358979323846;
    const auto lowerRate = std::min(inputRate, outputRate);
    // Keep the existing 44.1/48kHz filter, and suppress aliases for headset rates.
    const double cutoff = (lowerRate >= 44100 ? 20000.0 : .4 * lowerRate) / inputRate;
    for (uint32_t phase = 0; phase < phases_; ++phase) {
        double sum = 0;
        for (uint32_t tap = 0; tap < taps; ++tap) {
            const double index = tap + static_cast<double>(phase) / phases_;
            if (index > taps - 1) continue;
            const double offset = index - groupDelay;
            const double angle = 2 * pi * index / (taps - 1);
            const double window = .35875 - .48829 * std::cos(angle) +
                                  .14128 * std::cos(2 * angle) - .01168 * std::cos(3 * angle);
            const double sinc = offset == 0 ? 2 * cutoff : std::sin(2 * pi * cutoff * offset) / (pi * offset);
            coefficients_[phase][tap] = static_cast<float>(sinc * window);
            sum += coefficients_[phase][tap];
        }
        for (auto& value : coefficients_[phase]) value = static_cast<float>(value / sum);
    }
}

void RateConverter::reset() noexcept {
    history_ = {};
    position_ = phase_ = 0;
    inputFrames_ = outputFrames_ = 0;
}

uint64_t RateConverter::outputCapacityFor(uint32_t frames) const noexcept {
    if (inputRate_ == outputRate_ || frames == 0) return frames;
    const auto available = static_cast<uint64_t>(frames) * phases_;
    return available <= phase_ ? 0 : (available - phase_ + step_ - 1) / step_;
}

bool RateConverter::process(const float* input, uint32_t frames, float* output,
                            uint32_t capacity, uint32_t& written) noexcept {
    written = 0;
    if (capacity < outputCapacityFor(frames)) return false;
    if (inputRate_ == outputRate_) {
        if (frames != 0) std::copy_n(input, static_cast<size_t>(frames) * channels_, output);
        written = frames;
        inputFrames_ += frames;
        outputFrames_ += frames;
        return true;
    }
    for (uint32_t frame = 0; frame < frames; ++frame) {
        for (uint32_t channel = 0; channel < channels_; ++channel)
            history_[position_][channel] = input[static_cast<size_t>(frame) * channels_ + channel];
        // Output m is centered at source m*step/phases - 96; the newest
        // required sample is floor(m*step/phases). Decimation can skip an output.
        while (phase_ < phases_) {
            std::array<double, 2> value{};
            // Fixed storage lanes allow vectorization; the unused mono lane stays zero.
            // Split at the ring boundary without changing the accumulation order.
            const auto first = position_ + 1;
            for (uint32_t tap = 0; tap < first; ++tap)
                for (uint32_t channel = 0; channel < 2; ++channel)
                    value[channel] += static_cast<double>(history_[position_ - tap][channel]) * coefficients_[phase_][tap];
            for (uint32_t tap = first; tap < taps; ++tap)
                for (uint32_t channel = 0; channel < 2; ++channel)
                    value[channel] += static_cast<double>(history_[taps + position_ - tap][channel]) * coefficients_[phase_][tap];
            for (uint32_t channel = 0; channel < channels_; ++channel)
                output[static_cast<size_t>(written) * channels_ + channel] = static_cast<float>(value[channel]);
            ++written;
            phase_ += step_;
        }
        phase_ -= phases_;
        position_ = (position_ + 1) % taps;
    }
    inputFrames_ += frames;
    outputFrames_ += written;
    return true;
}

}
