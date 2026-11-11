#pragma once
#include <CoreAudio/AudioServerPlugIn.h>

namespace hearlo::driver {
constexpr AudioObjectID speaker = 2;
constexpr AudioObjectID speakerStream = 3;
constexpr AudioObjectID monitor = 4;
constexpr AudioObjectID monitorStream = 5;
constexpr Float64 defaultSampleRate = 48000;
constexpr UInt32 channels = 2;
constexpr UInt32 loopbackDelay = 256;
constexpr UInt32 clockPeriod = 16384;
constexpr UInt32 ringFrames = 32768;
constexpr const char* speakerUID = "com.gravtice.hearlo.audio.speaker";
constexpr const char* monitorUID = "com.gravtice.hearlo.audio.monitor";
}
