#pragma once
#include <cstdint>

namespace hearlo {

// Require 100ms of successfully processed contiguous audio before gain resumes.
// This delays only detection activation; playback continues with original gain.
class DetectorWarmup {
public:
    bool observe(uint64_t epoch, uint64_t generation, uint64_t first, uint64_t next) noexcept {
        if (epoch != epoch_ || generation != generation_ || first != next_)
            samples_ = 0;
        epoch_ = epoch;
        generation_ = generation;
        next_ = next;
        if (next <= first || next - first > 320) { samples_ = 0; return false; }
        samples_ += static_cast<uint32_t>(next - first);
        return samples_ >= 1600;
    }
private:
    uint64_t epoch_ = 0, generation_ = 0, next_ = 0;
    uint32_t samples_ = 0;
};
}
