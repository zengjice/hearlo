#include "Raw10Worker.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hearlo {

Raw10Worker::Raw10Worker(const std::string& modelPath)
    : environment_(ORT_LOGGING_LEVEL_WARNING, "HearloRaw10"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    environment_.DisableTelemetryEvents();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
    session_ = Ort::Session(environment_, modelPath.c_str(), options);
    if (session_.GetInputCount() != 3 || session_.GetOutputCount() != 3)
        throw std::runtime_error("Expected stateful Raw10 three-input/three-output model");
    const char* inputs[] = {"features", "cache", "hidden"};
    const char* outputs[] = {"logits", "next_cache", "next_hidden"};
    const std::vector<int64_t> inShapes[] = {{1,1,80}, {1,4,80}, {1,1,32}};
    const std::vector<int64_t> outShapes[] = {{1,1,6}, {1,4,80}, {1,1,32}};
    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < 3; ++i) {
        const auto inName = session_.GetInputNameAllocated(i, allocator);
        const auto outName = session_.GetOutputNameAllocated(i, allocator);
        const auto inType = session_.GetInputTypeInfo(i);
        const auto outType = session_.GetOutputTypeInfo(i);
        const auto in = inType.GetTensorTypeAndShapeInfo();
        const auto out = outType.GetTensorTypeAndShapeInfo();
        if (std::strcmp(inName.get(), inputs[i]) || std::strcmp(outName.get(), outputs[i]) ||
            in.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            in.GetShape() != inShapes[i] || out.GetShape() != outShapes[i])
            throw std::runtime_error("Raw10 model schema does not match the 80-bin stateful frontend");
    }
    reset(0, 0, 0);
}

void Raw10Worker::reset(uint64_t epoch, uint64_t generation, uint64_t firstSample) {
    knf::FbankOptions options;
    options.frame_opts.samp_freq = 16000;
    options.frame_opts.dither = 0;
    options.frame_opts.snip_edges = false;
    options.mel_opts.num_bins = 80;
    options.mel_opts.low_freq = 20;
    options.mel_opts.high_freq = -400;
    frontend_ = std::make_unique<knf::OnlineFbank>(options);
    cache_.fill(0);
    hidden_.fill(0);
    policy_.reset();
    epoch_ = epoch;
    generation_ = generation;
    origin_ = nextSample_ = firstSample;
    nextFeature_ = popped_ = 0;
}

void Raw10Worker::setEnabled(bool enabled) {
    if (enabled_ == enabled) return;
    reset(epoch_, generation_, nextSample_);
    enabled_ = enabled;
}

uint64_t Raw10Worker::retainedFeatureFrames() const noexcept {
    return static_cast<uint64_t>(frontend_->NumFramesReady()) - popped_;
}

void Raw10Worker::infer(Raw10Frame& frame) {
    const std::array<int64_t, 3> featureShape{1,1,80}, cacheShape{1,4,80}, hiddenShape{1,1,32};
    std::array<Ort::Value, 3> inputs{
        Ort::Value::CreateTensor<float>(memory_, frame.features.data(), frame.features.size(), featureShape.data(), 3),
        Ort::Value::CreateTensor<float>(memory_, cache_.data(), cache_.size(), cacheShape.data(), 3),
        Ort::Value::CreateTensor<float>(memory_, hidden_.data(), hidden_.size(), hiddenShape.data(), 3)};
    const char* names[] = {"features", "cache", "hidden"};
    const char* outputs[] = {"logits", "next_cache", "next_hidden"};
    auto values = session_.Run(Ort::RunOptions{nullptr}, names, inputs.data(), inputs.size(), outputs, 3);
    std::copy_n(values[0].GetTensorData<float>(), frame.logits.size(), frame.logits.begin());
    std::copy_n(values[1].GetTensorData<float>(), cache_.size(), cache_.begin());
    std::copy_n(values[2].GetTensorData<float>(), hidden_.size(), hidden_.begin());
}

Raw10Batch Raw10Worker::process(uint64_t epoch, uint64_t generation, uint64_t firstSample,
                               const float* samples, uint32_t count) {
    if (!samples || !count || count > 320)
        throw std::invalid_argument("Raw10 requires 1..320 samples of 16kHz mono PCM");
    if (!std::all_of(samples, samples + count, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Non-finite Raw10 audio");
    if (epoch != epoch_ || generation != generation_ || firstSample != nextSample_)
        reset(epoch, generation, firstSample);
    nextSample_ = firstSample + count;
    Raw10Batch result;
    result.streamEpoch = epoch;
    result.generation = generation;
    if (!enabled_) { origin_ = nextSample_; return result; }
    frontend_->AcceptWaveform(16000, samples, static_cast<int32_t>(count));
    while (nextFeature_ < static_cast<uint64_t>(frontend_->NumFramesReady())) {
        if (result.count == result.frames.size()) throw std::runtime_error("Unexpected Raw10 frontend batch size");
        auto& frame = result.frames[result.count++];
        frame.featureIndex = nextFeature_;
        std::copy_n(frontend_->GetFrame(static_cast<int32_t>(nextFeature_)), frame.features.size(), frame.features.begin());
        infer(frame);
        if (nextFeature_ >= 4) {
            frame.hasSourceCell = true;
            frame.sourceStart = origin_ + (nextFeature_ - 4) * 160;
            frame.sourceEnd = frame.sourceStart + 160;
            frame.decision = policy_.observe(frame.sourceStart, frame.sourceEnd, frame.logits);
        }
        ++nextFeature_;
        frontend_->Pop(1);
        ++popped_;
    }
    return result;
}

}
