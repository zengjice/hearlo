#include "hearlo/DelayLine.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hearlo {

DelayLine::DelayLine(uint32_t sampleRate, uint32_t channels, uint32_t delayFrames,
                     uint32_t attackFrames, uint32_t releaseFrames, FadeCurve fadeCurve)
    : channels_(channels), delayFrames_(delayFrames), capacity_(delayFrames + 1),
      attackFrames_(std::max(1u, attackFrames)), releaseFrames_(std::max(1u, releaseFrames)),
      controlReleaseFrames_(std::min(releaseFrames_, std::max(1u, sampleRate / 100))),
      fadeCurve_(fadeCurve) {
    if (sampleRate == 0 || channels == 0 || channels > 8 || delayFrames > sampleRate)
        throw std::invalid_argument("Invalid audio format or delay greater than one second");
    samples_.resize(static_cast<size_t>(capacity_) * channels);
    gains_.resize(capacity_, 1.0f);
    revisions_.resize(capacity_, 0);
}

void DelayLine::reset(uint64_t streamEpoch, uint64_t configRevision) noexcept {
    epoch_ = streamEpoch;
    captured_ = 0;
    revision_.store(configRevision, std::memory_order_relaxed);
    playbackRevision_ = configRevision;
    revisionReleaseFrames_ = revisionRemaining_ = 0;
    revisionStartGain_ = lastGain_ = 1.0f;
    envelope_ = {};
    bypassMix_ = enabled_.load(std::memory_order_relaxed) ? 0.0f : 1.0f;
    std::fill(samples_.begin(), samples_.end(), 0.0f);
    std::fill(gains_.begin(), gains_.end(), 1.0f);
    std::fill(revisions_.begin(), revisions_.end(), 0);
    DetectionSpan span{};
    while (spans_.pop(span)) {}
    publishedCaptured_.store(0, std::memory_order_relaxed);
    publishedPlayed_.store(0, std::memory_order_relaxed);
    accepted_.store(0, std::memory_order_relaxed);
    expired_.store(0, std::memory_order_relaxed);
    rejected_.store(0, std::memory_order_relaxed);
    dropped_.store(0, std::memory_order_relaxed);
    staleStream_.store(0, std::memory_order_relaxed);
    staleConfig_.store(0, std::memory_order_relaxed);
    invalid_.store(0, std::memory_order_relaxed);
    applied_ = {};
    appliedSequence_.store(0, std::memory_order_relaxed);
    for (auto& value : publishedApplied_) value.store(0, std::memory_order_relaxed);
}

bool DelayLine::submit(const DetectionSpan& span) noexcept {
    if (spans_.push(span)) return true;
    dropped_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

void DelayLine::setEnabled(bool enabled) noexcept {
    enabled_.store(enabled, std::memory_order_release);
}

void DelayLine::setConfigRevision(uint64_t revision) noexcept {
    revision_.store(revision, std::memory_order_release);
}

void DelayLine::applyPending(uint64_t revision, EffectSampleData* sample) noexcept {
    const uint64_t played = captured_ > delayFrames_ ? captured_ - delayFrames_ : 0;
    DetectionSpan span{};
    // A fixed drain limit prevents a busy producer extending the callback indefinitely.
    for (size_t count = 0; count < 128 && spans_.pop(span); ++count) {
        const auto attackFrames = span.attackFrames ? span.attackFrames : attackFrames_;
        const auto releaseFrames = span.releaseFrames ? span.releaseFrames : releaseFrames_;
        const auto curve = fadeCurve_ != FadeCurve::amplitude ? fadeCurve_ : span.fadeCurve;
        auto record = [&](EffectDecisionStatus status) {
            if (sample) sample->decision({span.streamEpoch, span.configRevision, span.startSample,
                span.endSample, captured_, played, span.gain, status, releaseFrames,
                curve == FadeCurve::decibels, curve == FadeCurve::instant, attackFrames});
        };
        const bool invalid = span.endSample <= span.startSample || span.endSample > captured_ ||
            !std::isfinite(span.gain) || span.gain < 0.0f || span.gain > 1.0f ||
            (curve == FadeCurve::instant && span.gain != 0);
        if (span.streamEpoch != epoch_ || span.configRevision != revision || invalid) {
            record(invalid ? EffectDecisionStatus::invalid : span.streamEpoch != epoch_ ?
                EffectDecisionStatus::staleStream : EffectDecisionStatus::staleConfig);
            // Count malformed results even when they also belong to an old configuration.
            if (invalid) invalid_.fetch_add(1, std::memory_order_relaxed);
            else if (span.streamEpoch != epoch_) staleStream_.fetch_add(1, std::memory_order_relaxed);
            else staleConfig_.fetch_add(1, std::memory_order_relaxed);
            rejected_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (span.endSample <= played) {
            record(EffectDecisionStatus::expired);
            expired_.fetch_add(1, std::memory_order_relaxed);
            ++applied_.expiredSpans;
            continue;
        }
        auto start = std::max(span.startSample, played);
        const auto end = span.endSample;
        // Continue the same envelope before its release reaches playback; late extensions
        // keep their own attack so already-audible recovery cannot jump back down.
        if (envelope_.streamEpoch == epoch_ && envelope_.configRevision == revision &&
            span.gain == envelope_.gain && attackFrames == envelope_.attackFrames && releaseFrames == envelope_.releaseFrames && curve == envelope_.fadeCurve && start >= envelope_.startSample &&
            (start < envelope_.endSample || (span.gain == 0 && start == envelope_.endSample)) &&
            end >= envelope_.endSample &&
            envelope_.endSample > releaseFrames && played < envelope_.endSample - releaseFrames) {
            start = envelope_.startSample;
        }
        envelope_ = {epoch_, revision, start, end, span.gain, releaseFrames, curve, attackFrames};
        // Log gain eases perceived level without growing the accepted interval.
        // An exact mute has no logarithm and retains the amplitude curve.
        const bool decibels = curve == FadeCurve::decibels && span.gain > 0;
        const float logGain = decibels ? std::log(span.gain) : 0;
        for (uint64_t frame = std::max(start, played); frame < end; ++frame) {
            const float attack = std::min(1.0f, static_cast<float>(frame - start) / attackFrames);
            const float release = std::min(1.0f, static_cast<float>(end - frame - 1) / releaseFrames);
            const float ramp = std::min(attack, release);
            const float smooth = std::min(1.0f, ramp * ramp * (3.0f - 2.0f * ramp));
            const float gain = curve == FadeCurve::instant ? 0 :
                decibels ? (smooth == 1 ? span.gain : std::exp(logGain * smooth))
                                       : 1.0f - (1.0f - span.gain) * smooth;
            const auto index = frame % capacity_;
            if (revisions_[index] != revision) gains_[index] = 1.0f;
            gains_[index] = std::min(gains_[index], gain);
            revisions_[index] = revision;
        }
        accepted_.fetch_add(1, std::memory_order_relaxed);
        record(EffectDecisionStatus::accepted);
        ++applied_.acceptedSpans;
    }
}

void DelayLine::process(const float* input, float* output, uint32_t frameCount) noexcept {
    process(input, output, frameCount, nullptr);
}

void DelayLine::process(const float* input, float* output, uint32_t frameCount, float* appliedGains,
                        float* original, EffectSampleData* sample) noexcept {
    const bool enabled = enabled_.load(std::memory_order_acquire);
    lastBlockEnabled_ = enabled;
    const auto revision = revision_.load(std::memory_order_acquire);
    if (applied_.revision != revision) applied_ = {revision, 0, 0, 0, 0, 0, 0};
    if (revision != playbackRevision_) {
        envelope_ = {};
        const uint64_t played = captured_ > delayFrames_ ? captured_ - delayFrames_ : 0;
        uint32_t tail = 0;
        // Release only inside the old contiguous envelope at the playback cursor.
        // Later old plans are revoked; edits without a new envelope keep the deadline.
        while (tail < controlReleaseFrames_ && played + tail < captured_) {
            const auto index = (played + tail) % capacity_;
            if (revisions_[index] != playbackRevision_ || gains_[index] == 1.0f) break;
            ++tail;
        }
        revisionReleaseFrames_ = revisionRemaining_ = std::max(tail, revisionRemaining_);
        revisionStartGain_ = lastGain_;
        playbackRevision_ = revision;
    }
    applyPending(revision, sample);
    // A softer word envelope must not slow explicit bypass or stale-plan revocation.
    const float mixStep = 1.0f / controlReleaseFrames_;
    for (uint32_t frame = 0; frame < frameCount; ++frame) {
        float applied = 0;
        const auto write = captured_ % capacity_;
        for (uint32_t channel = 0; channel < channels_; ++channel)
            samples_[write * channels_ + channel] = input[frame * channels_ + channel];
        gains_[write] = 1.0f;
        revisions_[write] = revision;
        bypassMix_ = enabled ? std::max(0.0f, bypassMix_ - mixStep)
                             : std::min(1.0f, bypassMix_ + mixStep);
        if (captured_ >= delayFrames_) {
            const auto read = (captured_ - delayFrames_) % capacity_;
            const float requested = revisions_[read] == revision ? gains_[read] : 1.0f;
            float gain = requested + (1.0f - requested) * bypassMix_;
            const bool releasingPreviousRevision = revisionRemaining_ > 1;
            if (revisionRemaining_ && --revisionRemaining_) {
                const float mix = 1.0f - static_cast<float>(revisionRemaining_) / revisionReleaseFrames_;
                gain = revisionStartGain_ + (gain - revisionStartGain_) * mix;
            }
            lastGain_ = gain;
            applied = gain;
            bool signal = false;
            for (uint32_t channel = 0; channel < channels_; ++channel) {
                const auto sample = samples_[read * channels_ + channel];
                if (original) original[frame * channels_ + channel] = sample;
                signal = signal || sample != 0.0f;
                output[frame * channels_ + channel] = sample * gain;
            }
            ++applied_.frames;
            if (signal) {
                ++applied_.signalFrames;
                // A revoked envelope's release cannot certify the new configuration.
                if (!releasingPreviousRevision) {
                    if (gain < 0.999f) ++applied_.attenuatedFrames;
                    if (gain <= 0.5011872f) ++applied_.deepFrames;
                }
            }
        } else {
            std::fill_n(output + frame * channels_, channels_, 0.0f);
            if (original) std::fill_n(original + frame * channels_, channels_, 0.0f);
        }
        if (appliedGains) appliedGains[frame] = applied;
        ++captured_;
    }
    publishedCaptured_.store(captured_, std::memory_order_release);
    publishedPlayed_.store(captured_ > delayFrames_ ? captured_ - delayFrames_ : 0,
                           std::memory_order_release);
    // Publish once per block; a reader must never mix counters from two revisions.
    appliedSequence_.fetch_add(1);
    const std::array<uint64_t, 7> values{applied_.revision, applied_.frames, applied_.signalFrames,
        applied_.attenuatedFrames, applied_.deepFrames, applied_.acceptedSpans, applied_.expiredSpans};
    for (size_t i = 0; i < values.size(); ++i) publishedApplied_[i].store(values[i]);
    appliedSequence_.fetch_add(1);
}

AppliedGainStatistics DelayLine::appliedGainStatistics() const noexcept {
    const auto before = appliedSequence_.load();
    if (before & 1) return {};
    std::array<uint64_t, 7> values{};
    for (size_t i = 0; i < values.size(); ++i) values[i] = publishedApplied_[i].load();
    if (before != appliedSequence_.load()) return {};
    return {values[0], values[1], values[2], values[3], values[4], values[5], values[6]};
}

DelayStatistics DelayLine::statistics() const noexcept {
    return {publishedCaptured_.load(std::memory_order_acquire),
            publishedPlayed_.load(std::memory_order_acquire),
            accepted_.load(std::memory_order_relaxed), expired_.load(std::memory_order_relaxed),
            rejected_.load(std::memory_order_relaxed), dropped_.load(std::memory_order_relaxed),
            staleStream_.load(std::memory_order_relaxed), staleConfig_.load(std::memory_order_relaxed),
            invalid_.load(std::memory_order_relaxed)};
}

}
