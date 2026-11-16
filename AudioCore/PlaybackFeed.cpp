#include "hearlo/PlaybackFeed.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <mach/mach_time.h>

namespace hearlo {

void PlaybackFeed::validateCallback(uint32_t deviceRate, uint32_t frames) {
    if (!frames || frames > maxFrames || uint64_t(frames) * 1000 > uint64_t(deviceRate) * 20)
        throw std::invalid_argument("Unsupported output callback frames: " + std::to_string(frames) + " at " + std::to_string(deviceRate));
}

PlaybackFeed::PlaybackFeed(uint32_t deviceRate, uint32_t callbackFrames, uint32_t delayFrames,
                           AnalysisFeed* analysis, uint64_t streamEpoch)
    : callbackFrames_(callbackFrames), capture_(deviceRate, 48000, 2), output_(48000, deviceRate, 2),
      line_(48000, 2, delayFrames, 48000 * 15 / 1000, 48000 * 30 / 1000), analysis_(analysis) {
    validateCallback(deviceRate, callbackFrames);
    line_.reset(streamEpoch, 1);
    outputQueue_.write(converted_.data(), callbackFrames);
}

bool PlaybackFeed::OutputRing::write(const float* samples, uint32_t frames) noexcept {
    const auto end = write_.load(std::memory_order_relaxed);
    if (frames > capacity - (end - read_.load(std::memory_order_acquire))) return false;
    const auto position = end % capacity;
    const auto first = std::min<uint64_t>(frames, capacity - position);
    std::memcpy(samples_.data() + position * 2, samples, first * 2 * sizeof(float));
    std::memcpy(samples_.data(), samples + first * 2, (frames - first) * 2 * sizeof(float));
    write_.store(end + frames, std::memory_order_release);
    return true;
}

bool PlaybackFeed::OutputRing::read(float* samples, uint32_t frames) noexcept {
    const auto start = read_.load(std::memory_order_relaxed);
    if (frames > write_.load(std::memory_order_acquire) - start) return false;
    const auto position = start % capacity;
    const auto first = std::min<uint64_t>(frames, capacity - position);
    std::memcpy(samples, samples_.data() + position * 2, first * 2 * sizeof(float));
    std::memcpy(samples + first * 2, samples_.data(), (frames - first) * 2 * sizeof(float));
    read_.store(start + frames, std::memory_order_release);
    return true;
}

void PlaybackFeed::fail(PlaybackFault fault) noexcept {
    auto expected = PlaybackFault::none;
    fault_.compare_exchange_strong(expected, fault);
}

bool PlaybackFeed::exchange(const float* input, float* output, uint32_t frames, uint64_t callbackHostTime) noexcept {
    std::fill_n(output, frames * 2, 0.0f);
    if (frames != callbackFrames_) fail(PlaybackFault::callbackSize);
    if (fault_.load() != PlaybackFault::none) return false;
    if (!outputQueue_.read(output, frames)) {
        fail(PlaybackFault::outputUnderflow);
        return false;
    }
    Block block;
    block.callbackHostTime = callbackHostTime;
    std::copy_n(input, frames * 2, block.samples.data());
    if (!inputQueue_.push(block)) {
        fail(PlaybackFault::inputOverflow);
        std::fill_n(output, frames * 2, 0.0f);
        return false;
    }
    captured_.fetch_add(frames, std::memory_order_relaxed);
    played_.fetch_add(frames, std::memory_order_relaxed);
    return true;
}

bool PlaybackFeed::pendingHostTime(uint64_t& time) const noexcept {
    if (prepared_) { time = preparedHostTime_; return true; }
    const auto* block = inputQueue_.front();
    if (!block) return false;
    time = block->callbackHostTime;
    return true;
}

PlaybackRead PlaybackFeed::process() noexcept {
    const auto state = prepare();
    return state == PlaybackRead::processed ? render() : state;
}

PlaybackRead PlaybackFeed::prepare() noexcept {
    if (fault_.load() != PlaybackFault::none) return PlaybackRead::failed;
    if (prepared_) return PlaybackRead::processed;
    Block block;
    if (!inputQueue_.pop(block)) return PlaybackRead::empty;
    uint32_t normalized = 0;
    if (!capture_.process(block.samples.data(), callbackFrames_, normalized_.data(), normalized_.size() / 2, normalized)) {
        fail(PlaybackFault::conversion);
        return PlaybackRead::failed;
    }
    preparedFrames_ = normalized;
    preparedHostTime_ = block.callbackHostTime;
    prepared_ = true;
    if (analysis_) analysis_->submit(normalized_.data(), normalized, normalizedFrames_.load());
    return PlaybackRead::processed;
}

PlaybackRead PlaybackFeed::render() noexcept {
    if (fault_.load() != PlaybackFault::none) return PlaybackRead::failed;
    if (!prepared_) return PlaybackRead::empty;
    const auto normalized = preparedFrames_;
    uint32_t converted = 0;
    EffectSample::Access capture(effectSample);
    const auto sourceStart = static_cast<int64_t>(normalizedFrames_.load()) - line_.delayFrames();
    line_.process(normalized_.data(), processed_.data(), normalized, appliedGains_.data(),
                  capture.data ? original_.data() : nullptr, capture.data);
    if (capture.data) {
        const auto gain = line_.appliedGainStatistics();
        capture.data->audio(original_.data(), processed_.data(), appliedGains_.data(), normalized,
                            sourceStart, preparedHostTime_, gain.revision, line_.lastBlockEnabled(), mach_absolute_time());
    }
    if (!output_.process(processed_.data(), normalized, converted_.data(), converted_.size() / 2, converted)) {
        fail(PlaybackFault::conversion);
        return PlaybackRead::failed;
    }
    if (!outputQueue_.write(converted_.data(), converted)) {
        fail(PlaybackFault::outputOverflow);
        return PlaybackRead::failed;
    }
    prepared_ = false;
    normalizedFrames_.fetch_add(normalized, std::memory_order_relaxed);
    generated_.fetch_add(converted, std::memory_order_release);
    return PlaybackRead::processed;
}

PlaybackStatistics PlaybackFeed::statistics() const noexcept {
    return {captured_.load(), normalizedFrames_.load(), generated_.load(), played_.load(), fault_.load()};
}

}
