#include "hearlo/ReplayCAPI.h"
#include "hearlo/AnalysisResampler.hpp"
#include "hearlo/RateConverter.hpp"
#include "hearlo/DelayLine.hpp"
#include "hearlo/LogMelFeatures.hpp"
#include <memory>
#include "../Shared/ProcessingStrength.hpp"

extern "C" void* hearlo_replay_create(uint32_t rate, uint32_t delay, uint32_t attack, uint32_t release) {
    try {
        auto line = std::make_unique<hearlo::DelayLine>(rate, 1, delay, attack, release);
        line->setEnabled(true);
        line->reset(1, 1);
        return line.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void hearlo_replay_destroy(void* context) {
    delete static_cast<hearlo::DelayLine*>(context);
}

extern "C" void* hearlo_replay_create_decibel_fade(uint32_t rate, uint32_t delay,
                                                   uint32_t attack, uint32_t release) {
    try {
        auto line = std::make_unique<hearlo::DelayLine>(rate, 1, delay, attack, release,
                                                      hearlo::FadeCurve::decibels);
        line->setEnabled(true);
        line->reset(1, 1);
        return line.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" int hearlo_replay_submit(void* context, uint64_t start, uint64_t end, float gain) {
    return static_cast<hearlo::DelayLine*>(context)->submit({1, 1, start, end, gain});
}

extern "C" int hearlo_replay_submit_for_model(void* context, uint64_t start, uint64_t end, float gain, int qwen) {
    return static_cast<hearlo::DelayLine*>(context)->submit({1, 1, start, end, gain,
        hearlo::processingReleaseFrames(qwen != 0, gain),
        gain == 0 ? hearlo::FadeCurve::instant :
        hearlo::processingUsesDecibelFade(qwen != 0, gain) ? hearlo::FadeCurve::decibels : hearlo::FadeCurve::amplitude});
}

extern "C" void hearlo_replay_process(void* context, const float* input, float* output, uint32_t frames) {
    static_cast<hearlo::DelayLine*>(context)->process(input, output, frames);
}

extern "C" void* hearlo_rate_create(uint32_t inputRate, uint32_t outputRate, uint32_t channels) {
    try {
        return new hearlo::RateConverter(inputRate, outputRate, channels);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void hearlo_rate_destroy(void* context) {
    delete static_cast<hearlo::RateConverter*>(context);
}

extern "C" void hearlo_rate_reset(void* context) {
    static_cast<hearlo::RateConverter*>(context)->reset();
}

extern "C" uint64_t hearlo_rate_capacity(void* context, uint32_t frames) {
    return static_cast<hearlo::RateConverter*>(context)->outputCapacityFor(frames);
}

extern "C" int hearlo_rate_process(void* context, const float* input, uint32_t frames,
                                  float* output, uint32_t capacity, uint32_t* written) {
    return static_cast<hearlo::RateConverter*>(context)->process(input, frames, output, capacity, *written);
}

extern "C" void* hearlo_analysis_create(uint32_t channels, uint64_t epoch) {
    try {
        auto resampler = std::make_unique<hearlo::AnalysisResampler>(channels);
        resampler->reset(epoch);
        return resampler.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void hearlo_analysis_destroy(void* context) {
    delete static_cast<hearlo::AnalysisResampler*>(context);
}

extern "C" void hearlo_analysis_reset(void* context, uint64_t epoch) {
    static_cast<hearlo::AnalysisResampler*>(context)->reset(epoch);
}

extern "C" int hearlo_analysis_process(void* context, const float* input, uint32_t frames,
                                      float* output, uint32_t capacity, uint32_t* written) {
    return static_cast<hearlo::AnalysisResampler*>(context)->process(input, frames, output, capacity, *written);
}

extern "C" int hearlo_analysis_map(void* context, uint64_t epoch, uint64_t start, uint64_t end,
                                  uint64_t* sourceStart, uint64_t* sourceEnd) {
    hearlo::SourceInterval result{};
    if (!static_cast<hearlo::AnalysisResampler*>(context)->mapInterval(epoch, start, end, result)) return false;
    *sourceStart = result.start;
    *sourceEnd = result.end;
    return true;
}

extern "C" void* hearlo_features_create(void) {
    try {
        return new hearlo::LogMelFeatures();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void hearlo_features_destroy(void* context) {
    delete static_cast<hearlo::LogMelFeatures*>(context);
}

extern "C" void hearlo_features_reset(void* context) {
    static_cast<hearlo::LogMelFeatures*>(context)->reset();
}

extern "C" uint32_t hearlo_features_capacity(void* context, uint32_t samples) {
    return static_cast<hearlo::LogMelFeatures*>(context)->outputCapacityFor(samples);
}

extern "C" int hearlo_features_process(void* context, const float* input, uint32_t samples,
                                      float* output, uint32_t capacity, uint32_t* written) {
    return static_cast<hearlo::LogMelFeatures*>(context)->process(input, samples, output, capacity, *written);
}
