#pragma once
#include "/Users/zengjice/Projects/hearlo/Detector/AcousticDecisionPolicy.hpp"
#include "QwenConfirmation.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>

namespace hearlo {
struct QwenFrame {
    double probability = 0;
    uint64_t cell = 0;
    std::optional<DetectorSpan> span;
};
struct QwenBatch { std::array<QwenFrame, 8> frames{}; uint32_t count = 0; };
class QwenFrontend {
public:
    explicit QwenFrontend(const std::string& path);
    std::vector<float> extract(const std::vector<float>& pcm) const;
private:
    std::vector<float> coefficients_;
};
// Analysis service only: one frozen audio encoder on Metal, two CPU action heads.
class QwenDetector {
public:
    static constexpr double acceptancePoint = QwenConfirmation::acceptancePoint;
    QwenDetector(const std::string& directory, float gain);
    void configure(float gain);
    void reset(uint64_t firstSample);
    QwenBatch process(const float* samples, uint32_t count);
    uint64_t nextSample() const { return origin_ + samples_; }
    const char* backend() const;
    static int64_t ready(int64_t cell);
private:
    std::vector<float> encode(const std::vector<float>& pcm);
    Ort::Env environment_;
    Ort::Session head_{nullptr};
    Ort::MemoryInfo memory_;
    QwenFrontend frontend_;
    std::unique_ptr<void, void(*)(void*)> encoder_;
    std::vector<float> pcm_;
    std::map<int64_t, std::vector<float>> history_;
    QwenConfirmation confirmation_;
    uint64_t origin_ = 0, samples_ = 0;
    float gain_ = 1;
};
}
