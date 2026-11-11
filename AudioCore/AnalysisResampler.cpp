#include "hearlo/AnalysisResampler.hpp"
#include <cmath>
#include <stdexcept>

namespace hearlo {

AnalysisResampler::AnalysisResampler(uint32_t channels) : channels_(channels) {
    if (channels != 1 && channels != 2) throw std::invalid_argument("Analysis requires mono or stereo input");
    constexpr double pi = 3.14159265358979323846;
    constexpr double cutoff = 7000.0 / inputRate;
    double sum = 0;
    for (uint32_t i = 0; i < taps; ++i) {
        const double offset = static_cast<double>(i) - groupDelay;
        const double angle = 2 * pi * i / (taps - 1);
        const double window = .35875 - .48829 * std::cos(angle) +
                              .14128 * std::cos(2 * angle) - .01168 * std::cos(3 * angle);
        const double sinc = offset == 0 ? 2 * cutoff : std::sin(2 * pi * cutoff * offset) / (pi * offset);
        coefficients_[i] = static_cast<float>(sinc * window);
        sum += coefficients_[i];
    }
    for (auto& value : coefficients_) value = static_cast<float>(value / sum);
}

void AnalysisResampler::reset(uint64_t streamEpoch) noexcept {
    history_.fill(0);
    position_ = phase_ = 0;
    epoch_ = streamEpoch;
    inputFrames_ = outputFrames_ = 0;
}

uint32_t AnalysisResampler::outputCapacityFor(uint32_t frames) const noexcept {
    const auto offset = (ratio - phase_) % ratio;
    return frames <= offset ? 0 : 1 + (frames - offset - 1) / ratio;
}

bool AnalysisResampler::process(const float* input, uint32_t frames, float* output,
                                uint32_t capacity, uint32_t& written) noexcept {
    written = 0;
    if (capacity < outputCapacityFor(frames)) return false;
    for (uint32_t frame = 0; frame < frames; ++frame) {
        history_[position_] = channels_ == 1 ? input[frame] :
            input[static_cast<size_t>(frame) * 2] * .5f + input[static_cast<size_t>(frame) * 2 + 1] * .5f;
        if (phase_ == 0) {
            double value = 0;
            // Split at the ring boundary while preserving the accumulation order.
            const auto first = position_ + 1;
            for (uint32_t tap = 0; tap < first; ++tap)
                value += static_cast<double>(history_[position_ - tap]) * coefficients_[tap];
            for (uint32_t tap = first; tap < taps; ++tap)
                value += static_cast<double>(history_[taps + position_ - tap]) * coefficients_[tap];
            output[written++] = static_cast<float>(value);
            ++outputFrames_;
        }
        position_ = (position_ + 1) % taps;
        phase_ = (phase_ + 1) % ratio;
        ++inputFrames_;
    }
    return true;
}

bool AnalysisResampler::mapInterval(uint64_t streamEpoch, uint64_t start, uint64_t end,
                                    SourceInterval& result) const noexcept {
    if (streamEpoch != epoch_ || end <= start || end > outputFrames_) return false;
    // Output sample k is centered on source frame 3*k - 96. Subtract before
    // multiplying to avoid unsigned underflow during zero-padded startup.
    constexpr uint64_t delay = groupDelay / ratio;
    static_assert(groupDelay % ratio == 0);
    const auto first = start <= delay ? 0 : (start - delay) * ratio;
    const auto last = end <= delay ? 0 : (end - delay) * ratio;
    if (last <= first || last > inputFrames_) return false;
    result = {first, last};
    return true;
}

}
