#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace hearlo {

struct DetectorSpan {
    uint64_t startSample, endSample; // 16kHz analysis coordinates within one generation.
    float gain;
};

// Matches AcousticBaseline/native_render.py: one class must win for three 10ms
// frames. The caller resets both the model and policy when analysis has a gap.
class AcousticDecisionPolicy {
public:
    AcousticDecisionPolicy(float threshold, float gain) : threshold_(threshold), gain_(gain) {
        if (!std::isfinite(threshold) || threshold <= 0 || threshold > 1 ||
            !std::isfinite(gain) || gain <= 0 || gain > 1)
            throw std::invalid_argument("Invalid acoustic decision threshold or gain");
    }

    void reset(uint64_t firstSample = 0) noexcept {
        nextSample_ = startSample_ = firstSample;
        streak_ = 0;
    }

    std::optional<DetectorSpan> observe(const std::array<float, 5>& probabilities) {
        for (float value : probabilities)
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("Invalid detector probability");
        const auto frameStart = nextSample_;
        nextSample_ += 160;
        const auto winner = std::max_element(probabilities.begin(), probabilities.end());
        if (winner - probabilities.begin() < 2 || *winner < threshold_) {
            streak_ = 0;
            return std::nullopt;
        }
        if (!streak_) startSample_ = frameStart;
        if (streak_ < 3) ++streak_;
        if (streak_ < 3) return std::nullopt;
        const auto oldest = nextSample_ > 1600 ? nextSample_ - 1600 : 0;
        return DetectorSpan{std::max(startSample_, oldest), nextSample_, gain_};
    }

private:
    float threshold_, gain_;
    uint64_t nextSample_ = 0, startSample_ = 0;
    unsigned streak_ = 0;
};

}
