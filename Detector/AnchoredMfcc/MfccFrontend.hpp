#pragma once

#include <kaldi-native-fbank/csrc/online-feature.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace hearlo {

struct MfccFrame {
    uint64_t index = 0, sourceStart = 0, sourceEnd = 0;
    std::array<float, 13> values{};
};

struct MfccBatch {
    bool reset = false;
    uint32_t count = 0;
    std::array<MfccFrame, 2> frames{};
};

// Streaming worker input for the mfa-linear trial detector.
// Coordinates remain in the incoming 16kHz analysis domain. AnalysisFeed owns
// the FIR-delay compensation when these coordinates later map to playback.
class MfccFrontend {
public:
    void reset(uint64_t epoch, uint64_t generation, uint64_t firstSample) {
        if (std::fegetround() != FE_TONEAREST)
            throw std::runtime_error("MFCC PCM rounding requires round-to-nearest-even");
        knf::MfccOptions options;
        options.frame_opts.samp_freq = 16000;
        options.frame_opts.frame_length_ms = 25;
        options.frame_opts.frame_shift_ms = 10;
        options.frame_opts.dither = 0;
        options.frame_opts.preemph_coeff = .97f;
        options.frame_opts.remove_dc_offset = true;
        options.frame_opts.window_type = "povey";
        options.frame_opts.round_to_power_of_two = true;
        options.frame_opts.snip_edges = false;
        options.mel_opts.num_bins = 23;
        options.mel_opts.low_freq = 20;
        options.mel_opts.high_freq = 7800;
        options.num_ceps = 13;
        options.use_energy = false;
        options.energy_floor = 0;
        options.raw_energy = true;
        options.cepstral_lifter = 22;
        options.htk_compat = false;
        frontend_ = std::make_unique<knf::OnlineMfcc>(options);
        epoch_ = epoch;
        generation_ = generation;
        origin_ = nextSample_ = firstSample;
        nextFeature_ = 0;
    }

    MfccBatch process(uint64_t epoch, uint64_t generation, uint64_t firstSample,
                      const float* samples, uint32_t count) {
        if (!samples || !count || count > 320)
            throw std::invalid_argument("MFCC requires 1..320 analysis samples");
        std::array<float, 320> scaled{};
        for (uint32_t i = 0; i < count; ++i) {
            scaled[i] = std::nearbyint(samples[i] * 32768.f);
            if (!std::isfinite(scaled[i])) throw std::invalid_argument("Nonfinite MFCC PCM");
        }
        MfccBatch result;
        if (!frontend_ || epoch != epoch_ || generation != generation_ || firstSample != nextSample_) {
            reset(epoch, generation, firstSample);
            result.reset = true;
        }
        frontend_->AcceptWaveform(16000, scaled.data(), static_cast<int32_t>(count));
        nextSample_ = firstSample + count;
        while (nextFeature_ < static_cast<uint64_t>(frontend_->NumFramesReady())) {
            if (result.count == result.frames.size()) throw std::runtime_error("Unexpected MFCC batch size");
            auto& frame = result.frames[result.count++];
            frame.index = nextFeature_;
            frame.sourceStart = origin_ + nextFeature_ * 160;
            frame.sourceEnd = frame.sourceStart + 160;
            std::copy_n(frontend_->GetFrame(static_cast<int32_t>(nextFeature_)), 13, frame.values.data());
            ++nextFeature_;
            frontend_->Pop(1);
        }
        return result;
    }

    uint64_t nextSample() const noexcept { return nextSample_; }
    uint64_t retainedFrames() const noexcept {
        return frontend_ ? static_cast<uint64_t>(frontend_->NumFramesReady()) - nextFeature_ : 0;
    }

private:
    std::unique_ptr<knf::OnlineMfcc> frontend_;
    uint64_t epoch_ = 0, generation_ = 0, origin_ = 0, nextSample_ = 0, nextFeature_ = 0;
};

}
