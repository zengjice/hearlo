#include "MfaLinearDetector.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hearlo {

MfaLinearDetector::MfaLinearDetector(const std::string& path, float threshold, float gain)
    : environment_(ORT_LOGGING_LEVEL_WARNING, "HearloMfaLinear"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    environment_.DisableTelemetryEvents();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
    session_ = Ort::Session(environment_, path.c_str(), options);
    if (session_.GetInputCount() != 3 || session_.GetOutputCount() != 2)
        throw std::runtime_error("Expected MFCC window, prefix mean and recurrent state");
    const char* inputs[] = {"window", "mean", "hidden"};
    const std::vector<int64_t> shapes[] = {{1,7,13}, {1,13}, {1,1,32}};
    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t k = 0; k < 3; ++k) {
        const auto name = session_.GetInputNameAllocated(k, allocator);
        const auto type = session_.GetInputTypeInfo(k);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (std::strcmp(name.get(), inputs[k]) || tensor.GetShape() != shapes[k] ||
            tensor.GetElementType() != (k == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))
            throw std::runtime_error("MFCC linear model input schema mismatch");
    }
    const char* outputs[] = {"logits", "next_hidden"};
    const std::vector<int64_t> outputShapes[] = {{1,1,6}, {1,1,32}};
    for (size_t k = 0; k < 2; ++k) {
        const auto name = session_.GetOutputNameAllocated(k, allocator);
        const auto type = session_.GetOutputTypeInfo(k);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (std::strcmp(name.get(), outputs[k]) || tensor.GetShape() != outputShapes[k] ||
            tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("MFCC linear model output schema mismatch");
    }
    configure(threshold, gain);
}

void MfaLinearDetector::configure(float threshold, float gain) {
    if (!std::isfinite(threshold) || std::abs(double(threshold)-acceptancePoint) > 1e-6 ||
        !std::isfinite(gain) || gain <= 0 || gain > 1)
        throw std::invalid_argument("MFCC linear trial requires the fixed acceptance point and gain in (0,1]");
    gain_ = gain;
    reset(nextSample());
}

void MfaLinearDetector::reset(uint64_t firstSample) {
    frontend_.reset(1, 1, firstSample);
    history_ = {};
    sum_.fill(0);
    hidden_.fill(0);
    origin_ = firstSample;
    frameCount_ = positiveFrames_ = 0;
    positiveStart_ = 0;
}

MfaLinearBatch MfaLinearDetector::process(const float* samples, uint32_t count) {
    const auto batch = frontend_.process(1, 1, nextSample(), samples, count);
    MfaLinearBatch result;
    for (uint32_t k = 0; k < batch.count; ++k) {
        const auto& mfcc = batch.frames[k].values;
        const uint64_t j = frameCount_++;
        history_[j % 7] = mfcc;
        if (!j) firstFrame_ = mfcc;
        for (size_t c = 0; c < 13; ++c) sum_[c] += mfcc[c];
        if (j < 3) continue;
        std::array<float, 91> window{};
        std::array<double, 13> mean{};
        for (int t = 0; t < 7; ++t) {
            const auto index = static_cast<int64_t>(j) + t - 6;
            const auto& row = index < 0 ? firstFrame_ : history_[static_cast<uint64_t>(index) % 7];
            std::copy(row.begin(), row.end(), window.begin()+t*13);
        }
        for (size_t c = 0; c < 13; ++c) mean[c] = sum_[c]/double(frameCount_);
        const std::array<int64_t, 3> wShape{1,7,13}, hShape{1,1,32};
        const std::array<int64_t, 2> mShape{1,13};
        std::array<Ort::Value, 3> values{
            Ort::Value::CreateTensor<float>(memory_, window.data(), window.size(), wShape.data(), 3),
            Ort::Value::CreateTensor<double>(memory_, mean.data(), mean.size(), mShape.data(), 2),
            Ort::Value::CreateTensor<float>(memory_, hidden_.data(), hidden_.size(), hShape.data(), 3)};
        const char* inputNames[] = {"window", "mean", "hidden"};
        const char* outputNames[] = {"logits", "next_hidden"};
        auto outputs = session_.Run(Ort::RunOptions{nullptr}, inputNames, values.data(), 3, outputNames, 2);
        auto& frame = result.frames[result.count++];
        std::copy_n(outputs[0].GetTensorData<float>(), 6, frame.logits.begin());
        std::copy_n(outputs[1].GetTensorData<float>(), 32, hidden_.begin());
        if (!std::all_of(frame.logits.begin(), frame.logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("MFCC linear model returned a nonfinite logit");
        frame.sourceStart = origin_+(j-3)*160;
        frame.sourceEnd = frame.sourceStart+160;
        const double probability = 1/(1+std::exp(double(frame.logits[0])-double(frame.logits[1])));
        if (probability < acceptancePoint) positiveFrames_ = 0;
        else {
            if (!positiveFrames_) positiveStart_ = frame.sourceStart;
            if (positiveFrames_ < 6) ++positiveFrames_;
            if (positiveFrames_ == 6) {
                const uint64_t first = std::max(positiveStart_, frame.sourceEnd-origin_ > 1600 ? frame.sourceEnd-1600 : origin_);
                frame.span = DetectorSpan{first, frame.sourceEnd, gain_};
            }
        }
    }
    return result;
}

}
