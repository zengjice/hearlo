#pragma once

#include "hearlo/AnalysisFeed.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace hearlo {

struct DetectorPacket {
    uint64_t streamEpoch = 0, generation = 0, firstSample = 0;
    std::array<float, 320> samples{};
};

// One analysis-worker owner. The worker stops reading AnalysisFeed while an XPC
// request is outstanding; only a sub-packet tail remains here between requests.
class DetectorPacketBuffer {
public:
    bool ready() const noexcept { return count_ >= 320; }
    void reset() noexcept { epoch_ = generation_ = first_ = 0; count_ = 0; }

    void append(const AnalysisChunk& chunk) {
        if (!chunk.frames) return;
        if (!chunk.streamEpoch || !chunk.generation || chunk.frames > chunk.samples.size() || ready())
            throw std::invalid_argument("Invalid or unconsumed detector packet");
        if (chunk.streamEpoch != epoch_ || chunk.generation != generation_) {
            epoch_ = chunk.streamEpoch;
            generation_ = chunk.generation;
            first_ = chunk.firstSample;
            count_ = 0;
        }
        if (chunk.firstSample != first_ + count_)
            throw std::invalid_argument("Analysis chunk is discontinuous within its generation");
        std::copy_n(chunk.samples.data(), chunk.frames, samples_.data() + count_);
        count_ += chunk.frames;
    }

    DetectorPacket take() {
        if (!ready()) throw std::logic_error("Detector packet is incomplete");
        DetectorPacket packet;
        packet.streamEpoch = epoch_;
        packet.generation = generation_;
        packet.firstSample = first_;
        std::copy_n(samples_.data(), packet.samples.size(), packet.samples.data());
        count_ -= static_cast<uint32_t>(packet.samples.size());
        first_ += packet.samples.size();
        std::memmove(samples_.data(), samples_.data() + packet.samples.size(), count_ * sizeof(float));
        return packet;
    }

private:
    std::array<float, 320 + 86> samples_{};
    uint64_t epoch_ = 0, generation_ = 0, first_ = 0;
    uint32_t count_ = 0;
};

}
