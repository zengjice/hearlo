#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace hearlo {

// Cells arrive in increasing order within a generation. Entry needs the guard;
// an adjacent accepted sound can continue on its two current target cells.
class QwenConfirmation {
public:
    static constexpr double acceptancePoint = 0.005040474721221557;
    void reset() noexcept { lastEndCell_ = -1; }

    double observe(int64_t cell, const std::array<double, 3>& probabilities) noexcept {
        const double pair = std::min(probabilities[0], probabilities[1]);
        const bool adjacent = lastEndCell_ >= 0 && cell - 2 <= lastEndCell_;
        const double confidence = adjacent ? pair : std::min(pair, probabilities[2]);
        if (confidence >= acceptancePoint) lastEndCell_ = cell;
        return confidence;
    }

private:
    int64_t lastEndCell_ = -1;
};

}
