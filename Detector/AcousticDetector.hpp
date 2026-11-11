#pragma once

#include "AcousticDecisionPolicy.hpp"
#include "hearlo/LogMelFeatures.hpp"
#include <onnxruntime_cxx_api.h>
#include <array>
#include <cstdint>
#include <string>

namespace hearlo {

struct AcousticFrame {
    uint64_t endSample = 0;
    std::array<float, 5> probabilities{};
    std::optional<DetectorSpan> span;
};

struct AcousticBatch {
    std::array<AcousticFrame, 2> frames{};
    uint32_t count = 0;
};

// One non-real-time owner. Inference uses the existing five-class ONNX model;
// normalization is part of that graph, not a second frontend transform.
class AcousticDetector {
public:
    AcousticDetector(const std::string& modelPath, float threshold, float gain);
    void reset(uint64_t firstSample = 0) noexcept;
    void configure(float threshold, float gain);
    AcousticBatch process(const float* samples, uint32_t count);
    uint64_t nextSample() const noexcept { return nextSample_; }

private:
    static constexpr uint32_t contextFrames = 63;
    static constexpr uint32_t stateWidth = 256;
    Ort::Env environment_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_;
    LogMelFeatures features_;
    AcousticDecisionPolicy policy_;
    std::array<float, LogMelFeatures::bins * contextFrames> history_{};
    std::array<float, stateWidth * (contextFrames - 1)> layerHistory_{};
    bool stateful_ = false;
    uint64_t nextSample_ = 0;
    uint32_t historyFrames_ = 0;
};

}
