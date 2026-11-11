#pragma once
#include <CoreAudio/CoreAudio.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hearlo::measurement {
enum class Failure { none, layout, timestamp, capacity, nonfinite };
struct BlockStamp { uint64_t frame; uint32_t count; double sampleTime; uint64_t hostTicks; };

inline uint32_t frames(const AudioBufferList* buffers, uint32_t channels) {
    if (!buffers || !buffers->mNumberBuffers) return 0;
    uint32_t count = 0, totalChannels = 0;
    for (uint32_t i = 0; i < buffers->mNumberBuffers; ++i) {
        const auto& b = buffers->mBuffers[i];
        if (!b.mData || !b.mNumberChannels || b.mNumberChannels > channels ||
            b.mDataByteSize % (sizeof(float) * b.mNumberChannels)) return 0;
        const auto n = b.mDataByteSize / (sizeof(float) * b.mNumberChannels);
        if (!n || (i && n != count)) return 0;
        count = static_cast<uint32_t>(n);
        totalChannels += b.mNumberChannels;
    }
    return totalChannels == channels ? count : 0;
}

inline void clear(AudioBufferList* buffers) {
    if (!buffers) return;
    for (uint32_t i = 0; i < buffers->mNumberBuffers; ++i)
        if (buffers->mBuffers[i].mData)
            std::memset(buffers->mBuffers[i].mData, 0, buffers->mBuffers[i].mDataByteSize);
}

struct BlockLog {
    const uint32_t quantum;
    const uint64_t capacity;
    std::vector<BlockStamp> blocks;
    size_t blockCount = 0;
    std::atomic<uint64_t> frameCount{0};
    std::atomic<Failure> failure{Failure::none};

    BlockLog(uint32_t q, uint64_t maximumFrames) : quantum(q), capacity(maximumFrames) {
        if (!q || !maximumFrames) throw std::invalid_argument("Empty measurement capacity");
        blocks.resize((maximumFrames + q - 1) / q);
    }

    bool ready(uint32_t count, const AudioTimeStamp* time) {
        if (failure.load(std::memory_order_relaxed) != Failure::none) return false;
        Failure reason = Failure::none;
        if (count != quantum) reason = Failure::layout;
        else if (!time || (time->mFlags & kAudioTimeStampSampleHostTimeValid) != kAudioTimeStampSampleHostTimeValid ||
                 !time->mHostTime || !std::isfinite(time->mSampleTime)) reason = Failure::timestamp;
        else if (frameCount.load(std::memory_order_relaxed) + count > capacity || blockCount == blocks.size())
            reason = Failure::capacity;
        if (reason != Failure::none) failure.store(reason, std::memory_order_relaxed);
        return reason == Failure::none;
    }

    void commit(uint32_t count, const AudioTimeStamp& time) {
        const auto offset = frameCount.load(std::memory_order_relaxed);
        blocks[blockCount++] = {offset, count, time.mSampleTime, time.mHostTime};
        frameCount.store(offset + count, std::memory_order_release);
    }
};

struct InputRecording {
    BlockLog log;
    const uint32_t channels;
    std::vector<float> samples;
    InputRecording(uint32_t q, uint64_t capacity, uint32_t c)
        : log(q, capacity), channels(c), samples(capacity) {}

    void record(const AudioBufferList* buffers, const AudioTimeStamp* time) {
        const auto count = frames(buffers, channels);
        if (!log.ready(count, time)) return;
        const auto& first = buffers->mBuffers[0];
        const auto* input = static_cast<const float*>(first.mData);
        const auto offset = log.frameCount.load(std::memory_order_relaxed);
        for (uint32_t f = 0; f < count; ++f) {
            const auto value = input[f * first.mNumberChannels];
            if (!std::isfinite(value)) {
                log.failure.store(Failure::nonfinite, std::memory_order_relaxed);
                return;
            }
            samples[offset + f] = value;
        }
        log.commit(count, *time);
    }
};

struct StimulusPlayback {
    static constexpr uint64_t notStarted = std::numeric_limits<uint64_t>::max();
    BlockLog log;
    const uint32_t channels;
    const std::vector<float> signal;
    std::atomic<bool> requested{false};
    std::atomic<uint64_t> startFrame{notStarted};

    StimulusPlayback(uint32_t q, uint64_t capacity, uint32_t c, std::vector<float> data)
        : log(q, capacity), channels(c), signal(std::move(data)) {
        if (signal.empty() || signal.size() > capacity) throw std::invalid_argument("Invalid stimulus length");
        for (const float sample : signal)
            if (!std::isfinite(sample) || std::abs(sample) > .010001f)
                throw std::invalid_argument("Stimulus exceeds -40dBFS peak or is nonfinite");
    }

    void render(AudioBufferList* buffers, const AudioTimeStamp* time) {
        const auto count = frames(buffers, channels);
        clear(buffers);
        if (!log.ready(count, time)) return;
        const auto offset = log.frameCount.load(std::memory_order_relaxed);
        auto start = startFrame.load(std::memory_order_relaxed);
        if (start == notStarted && requested.load(std::memory_order_acquire)) {
            start = offset;
            startFrame.store(start, std::memory_order_release);
        }
        if (start != notStarted) {
            for (uint32_t i = 0; i < buffers->mNumberBuffers; ++i) {
                auto& b = buffers->mBuffers[i];
                auto* data = static_cast<float*>(b.mData);
                for (uint32_t f = 0; f < count; ++f) {
                    const auto sample = offset + f - start;
                    const auto value = sample < signal.size() ? signal[sample] : 0.f;
                    for (uint32_t c = 0; c < b.mNumberChannels; ++c)
                        data[f * b.mNumberChannels + c] = value;
                }
            }
        }
        log.commit(count, *time);
    }
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);
} // namespace hearlo::measurement
