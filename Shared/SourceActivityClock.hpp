#pragma once
#include <cstdint>
#include <time.h>

namespace hearlo {

// The system clock includes sleep and has the same origin in AudioProbe, Bridge and the UI.
inline uint64_t continuousMicroseconds() noexcept { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000; }
constexpr uint64_t maximumSourceObservationAgeUs = 400000;

}
