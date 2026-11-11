#pragma once

#include "MfccFrontend.hpp"
#include "../AcousticDecisionPolicy.hpp"
#include <onnxruntime_cxx_api.h>
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace hearlo {

struct MfaLinearFrame {
    std::array<float, 6> logits{};
    uint64_t sourceStart = 0, sourceEnd = 0;
    std::optional<DetectorSpan> span;
};
struct MfaLinearBatch {
    std::array<MfaLinearFrame, 2> frames{};
    uint32_t count = 0;
};

// Runs on the existing detector service, never on the audio callback.
class MfaLinearDetector {
public:
    static constexpr double acceptancePoint = 0.9872376885394987;
    MfaLinearDetector(const std::string& path, float threshold, float gain);
    void configure(float threshold, float gain);
    void reset(uint64_t firstSample);
    MfaLinearBatch process(const float* samples, uint32_t count);
    uint64_t nextSample() const noexcept { return frontend_.nextSample(); }

private:
    Ort::Env environment_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_;
    MfccFrontend frontend_;
    std::array<std::array<float, 13>, 7> history_{};
    std::array<double, 13> sum_{};
    std::array<float, 13> firstFrame_{};
    std::array<float, 32> hidden_{};
    uint64_t origin_ = 0, frameCount_ = 0;
    uint32_t positiveFrames_ = 0;
    uint64_t positiveStart_ = 0;
    float gain_ = 1;
};

}
