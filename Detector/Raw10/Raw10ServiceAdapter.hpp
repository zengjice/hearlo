#pragma once
#include "Raw10Worker.hpp"
#include "../AcousticDecisionPolicy.hpp"
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace hearlo {

struct Raw10ServiceFrame { std::optional<DetectorSpan> span; };
struct Raw10ServiceBatch {
    std::array<Raw10ServiceFrame, 2> frames{};
    uint32_t count = 0;
};

// Retains the existing RPC's capture clock and source-span-only result schema.
class Raw10ServiceAdapter {
public:
    Raw10ServiceAdapter(const std::string& path, float threshold, float gain) : worker_(path) {
        configure(threshold, gain);
        worker_.setEnabled(true);
    }
    void configure(float threshold, float gain) {
        if (threshold != .995f || !std::isfinite(gain) || std::abs(gain - .12589254f) > 1e-7f)
            throw std::invalid_argument("Raw10 experimental model requires threshold0.995 and strong attenuation");
        worker_.reset(1, 1, worker_.nextSample());
    }
    void reset(uint64_t firstSample) { worker_.reset(1, 1, firstSample); }
    uint64_t nextSample() const noexcept { return worker_.nextSample(); }
    Raw10ServiceBatch process(const float* samples, uint32_t count) {
        const auto batch = worker_.process(1, 1, worker_.nextSample(), samples, count);
        Raw10ServiceBatch result;
        result.count = batch.count;
        for (uint32_t k = 0; k < batch.count; ++k) {
            const auto& span = batch.frames[k].decision.span;
            if (span) result.frames[k].span = DetectorSpan{span->startSample, span->endSample, span->gain};
        }
        return result;
    }
private:
    Raw10Worker worker_;
};

}
