#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace hearlo {

struct Raw10Span { uint64_t startSample, endSample; float gain; };
struct Raw10Decision {
    bool permitted = false, positive = false;
    std::optional<Raw10Span> span;
};

// Source coordinates are 16kHz samples within one analysis generation.
class Raw10DecisionPolicy {
public:
    void reset() noexcept { *this = Raw10DecisionPolicy{}; }

    Raw10Decision observe(uint64_t start, uint64_t end, const std::array<float, 6>& logits) {
        if (end <= start || end - start != 160)
            throw std::invalid_argument("Raw10 requires one 10ms source cell");
        for (float value : logits)
            if (!std::isfinite(value)) throw std::invalid_argument("Non-finite Raw10 logit");
        if (lastEnd_ && start != *lastEnd_) reset();
        lastEnd_ = end;
        const bool action = accepted(logits[0], logits[1]);
        const bool onset = accepted(logits[2], logits[3]);
        const bool ending = accepted(logits[4], logits[5]);
        bool permitted = false;
        if (ending) {
            pendingUntil_.reset();
            active_ = confirmed_ = false;
            eventStart_ = 0;
        } else if (active_) {
            if (!action) {
                if (confirmed_ || (pendingUntil_ && start >= *pendingUntil_)) pendingUntil_.reset();
                active_ = confirmed_ = false;
                eventStart_ = 0;
            } else {
                if (end - eventStart_ >= 480) { confirmed_ = true; pendingUntil_.reset(); }
                permitted = true;
            }
        } else {
            if (onset) pendingUntil_ = start + 1600;
            if (pendingUntil_ && start >= *pendingUntil_) pendingUntil_.reset();
            if (action && pendingUntil_) {
                active_ = true;
                eventStart_ = start;
                confirmed_ = end - start >= 480;
                if (confirmed_) pendingUntil_.reset();
                permitted = true;
            }
        }
        Raw10Decision result{permitted, permitted && action, std::nullopt};
        if (!result.positive) positiveStart_.reset();
        else {
            if (!positiveStart_) positiveStart_ = start;
            if (end - *positiveStart_ >= 960)
                result.span = Raw10Span{std::max(*positiveStart_, end > 1600 ? end - 1600 : 0), end, .12589254f};
        }
        return result;
    }

    // Call at submission, using the actual next playback callback in source coordinates.
    static std::optional<Raw10Span> clipToCallback(Raw10Span span, uint64_t callbackSample) noexcept {
        span.startSample = std::max(span.startSample, callbackSample > 1600 ? callbackSample - 1600 : 0);
        if (span.startSample >= span.endSample) return std::nullopt;
        return span;
    }

private:
    static bool accepted(float negative, float positive) noexcept {
        return positive > negative && 1.0 / (1.0 + std::exp(double(negative) - double(positive))) >= .995;
    }
    std::optional<uint64_t> lastEnd_, pendingUntil_, positiveStart_;
    uint64_t eventStart_ = 0;
    bool active_ = false, confirmed_ = false;
};

}
