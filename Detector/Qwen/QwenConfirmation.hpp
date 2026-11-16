#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace hearlo {

// The original head owns entry. The adapted head may only sustain an adjacent sound.
class QwenConfirmation {
public:
    static constexpr double acceptancePoint = 0.005040474721221557;
    void reset() noexcept { lastEndCell_ = -1; }

    double observe(int64_t cell, const std::array<double, 3>& original,
                   const std::array<double, 3>& continuation) noexcept {
        const double pair = std::min(original[0], original[1]);
        const bool adjacent = lastEndCell_ >= 0 && cell - 2 <= lastEndCell_;
        const double confidence = adjacent ? std::max(pair, std::min(continuation[0], continuation[1]))
                                           : std::min(pair, original[2]);
        if (confidence >= acceptancePoint) lastEndCell_ = cell;
        return confidence;
    }

private:
    int64_t lastEndCell_ = -1;
};

}
