#pragma once
#include "Raw10DecisionPolicy.hpp"
#include <kaldi-native-fbank/csrc/online-feature.h>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace hearlo {

struct Raw10Frame {
    uint64_t featureIndex = 0, sourceStart = 0, sourceEnd = 0;
    bool hasSourceCell = false;
    std::array<float, 80> features{};
    std::array<float, 6> logits{};
    Raw10Decision decision;
};

struct Raw10Batch {
    uint64_t streamEpoch = 0, generation = 0;
    std::array<Raw10Frame, 2> frames{};
    uint32_t count = 0;
};

// Non-real-time owner. Explicit opt-in; no audio devices, threads, IPC or playback.
class Raw10Worker {
public:
    explicit Raw10Worker(const std::string& modelPath);
    void reset(uint64_t epoch, uint64_t generation, uint64_t firstSample);
    void setEnabled(bool enabled);
    Raw10Batch process(uint64_t epoch, uint64_t generation, uint64_t firstSample,
                       const float* samples, uint32_t count);
    uint64_t nextSample() const noexcept { return nextSample_; }
    uint64_t featureFrames() const noexcept { return nextFeature_; }
    uint64_t retainedFeatureFrames() const noexcept;
    const std::array<float, 320>& normalizedCache() const noexcept { return cache_; }
    const std::array<float, 32>& hidden() const noexcept { return hidden_; }

private:
    Ort::Env environment_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_;
    std::unique_ptr<knf::OnlineFbank> frontend_;
    Raw10DecisionPolicy policy_;
    std::array<float, 320> cache_{};
    std::array<float, 32> hidden_{};
    uint64_t epoch_ = 0, generation_ = 0, origin_ = 0, nextSample_ = 0, nextFeature_ = 0, popped_ = 0;
    bool enabled_ = false;
    void infer(Raw10Frame& frame);
};

}
