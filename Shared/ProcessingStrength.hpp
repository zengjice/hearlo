#pragma once
#include <cmath>
#include <cstdint>

namespace hearlo {

enum class ProcessingStrength { gentle, strong, mute };

inline float processingGain(ProcessingStrength strength) noexcept {
    if (strength == ProcessingStrength::mute) return 0;
    return std::pow(10.f, (strength == ProcessingStrength::gentle ? -9.f : -18.f) / 20);
}

// Zero keeps the delay-line default for existing non-mute presets.
inline uint32_t processingAttackFrames(float gain) noexcept {
    return gain == 0 ? 144u : 0u;
}

inline uint32_t processingReleaseFrames(bool qwen, float gain) noexcept {
    if (gain == 0) return 144;
    return qwen && gain == processingGain(ProcessingStrength::strong) ? 384u : 1440u;
}

inline bool processingUsesDecibelFade(bool qwen, float gain) noexcept {
    return qwen && gain == processingGain(ProcessingStrength::strong);
}

constexpr const char* strengthName(ProcessingStrength strength) noexcept {
    if (strength == ProcessingStrength::mute) return "mute";
    return strength == ProcessingStrength::gentle ? "gentle" : "strong";
}

}
