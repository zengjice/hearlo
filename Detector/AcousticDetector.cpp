#include "AcousticDetector.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hearlo {

AcousticDetector::AcousticDetector(const std::string& modelPath, float threshold, float gain)
    : environment_(ORT_LOGGING_LEVEL_WARNING, "HearloDetector"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      policy_(threshold, gain) {
    environment_.DisableTelemetryEvents();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
    session_ = Ort::Session(environment_, modelPath.c_str(), options);
    stateful_ = session_.GetInputCount() == 2;
    if (session_.GetInputCount() != (stateful_ ? 2u : 1u) ||
        session_.GetOutputCount() != session_.GetInputCount())
        throw std::runtime_error("Expected window or stateful acoustic model inputs and outputs");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto inputName = session_.GetInputNameAllocated(0, allocator);
    const auto outputName = session_.GetOutputNameAllocated(0, allocator);
    const auto inputType = session_.GetInputTypeInfo(0);
    const auto outputType = session_.GetOutputTypeInfo(0);
    const auto input = inputType.GetTensorTypeAndShapeInfo();
    const auto output = outputType.GetTensorTypeAndShapeInfo();
    if (std::strcmp(inputName.get(), "features") || std::strcmp(outputName.get(), "probabilities") ||
        input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input.GetShape() != std::vector<int64_t>{1, LogMelFeatures::bins, stateful_ ? 1 : contextFrames} ||
        output.GetShape() != std::vector<int64_t>{1, 5})
        throw std::runtime_error("Acoustic model schema does not match the streaming frontend");
    if (stateful_) {
        const auto stateInputName = session_.GetInputNameAllocated(1, allocator);
        const auto stateOutputName = session_.GetOutputNameAllocated(1, allocator);
        const auto stateInputType = session_.GetInputTypeInfo(1);
        const auto stateOutputType = session_.GetOutputTypeInfo(1);
        const auto stateInput = stateInputType.GetTensorTypeAndShapeInfo();
        const auto stateOutput = stateOutputType.GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> shape{1, stateWidth, contextFrames - 1};
        if (std::strcmp(stateInputName.get(), "history") || std::strcmp(stateOutputName.get(), "next_history") ||
            stateInput.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            stateOutput.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            stateInput.GetShape() != shape || stateOutput.GetShape() != shape)
            throw std::runtime_error("Acoustic layer history schema is invalid");
    }
}

void AcousticDetector::reset(uint64_t firstSample) noexcept {
    features_.reset();
    policy_.reset(firstSample);
    history_.fill(0);
    layerHistory_.fill(0);
    nextSample_ = firstSample;
    historyFrames_ = 0;
}

void AcousticDetector::configure(float threshold, float gain) {
    policy_ = AcousticDecisionPolicy(threshold, gain);
    policy_.reset(nextSample_);
}

AcousticBatch AcousticDetector::process(const float* samples, uint32_t count) {
    if (!samples || (count != LogMelFeatures::hop && count != 2 * LogMelFeatures::hop))
        throw std::invalid_argument("Detector requires 10ms or 20ms of 16kHz mono audio");
    if (!std::all_of(samples, samples + count, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Detector audio contains a non-finite sample");
    std::array<float, 2 * LogMelFeatures::bins> rows{};
    AcousticBatch result;
    if (!features_.process(samples, count, rows.data(), 2, result.count) || result.count != count / 160)
        throw std::runtime_error("Unexpected acoustic frontend frame count");
    for (uint32_t frame = 0; frame < result.count; ++frame) {
        if (historyFrames_ < contextFrames) ++historyFrames_;
        auto& output = result.frames[frame];
        output.probabilities[1] = 1;
        if (stateful_) {
            const std::array<int64_t, 3> featureShape{1, LogMelFeatures::bins, 1};
            const std::array<int64_t, 3> historyShape{1, stateWidth, contextFrames - 1};
            std::array<Ort::Value, 2> inputs{
                Ort::Value::CreateTensor<float>(memory_, rows.data() + frame * LogMelFeatures::bins,
                    LogMelFeatures::bins, featureShape.data(), featureShape.size()),
                Ort::Value::CreateTensor<float>(memory_, layerHistory_.data(), layerHistory_.size(),
                    historyShape.data(), historyShape.size())};
            const char* inputNames[] = {"features", "history"};
            const char* outputNames[] = {"probabilities", "next_history"};
            auto values = session_.Run(Ort::RunOptions{nullptr}, inputNames, inputs.data(), inputs.size(), outputNames, 2);
            std::copy_n(values[1].GetTensorData<float>(), layerHistory_.size(), layerHistory_.begin());
            // Advance every layer during warmup, but preserve the original 63-frame decision boundary.
            if (historyFrames_ == contextFrames)
                std::copy_n(values[0].GetTensorData<float>(), output.probabilities.size(), output.probabilities.begin());
        } else {
            for (uint32_t bin = 0; bin < LogMelFeatures::bins; ++bin) {
                auto* channel = history_.data() + bin * contextFrames;
                std::memmove(channel, channel + 1, (contextFrames - 1) * sizeof(float));
                channel[contextFrames - 1] = rows[frame * LogMelFeatures::bins + bin];
            }
        }
        if (!stateful_ && historyFrames_ == contextFrames) {
            const std::array<int64_t, 3> shape{1, LogMelFeatures::bins, contextFrames};
            auto input = Ort::Value::CreateTensor<float>(memory_, history_.data(), history_.size(), shape.data(), shape.size());
            const char* inputNames[] = {"features"};
            const char* outputNames[] = {"probabilities"};
            auto values = session_.Run(Ort::RunOptions{nullptr}, inputNames, &input, 1, outputNames, 1);
            if (values[0].GetTensorTypeAndShapeInfo().GetElementCount() != output.probabilities.size())
                throw std::runtime_error("Unexpected detector output size");
            std::copy_n(values[0].GetTensorData<float>(), output.probabilities.size(), output.probabilities.begin());
        }
        nextSample_ += 160;
        output.endSample = nextSample_;
        output.span = policy_.observe(output.probabilities);
    }
    return result;
}

}
