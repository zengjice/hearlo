#pragma once
#include <CoreAudio/CoreAudio.h>
#include <cstddef>

namespace hearlo {

// The processing path stays stereo; only the device boundary mixes down to mono.
struct OutputBufferLayout {
    UInt32 channels = 2;

    UInt32 frames(const AudioBufferList* buffers, UInt32 maximum) const noexcept {
        if (!buffers || (channels != 1 && channels != 2)) return 0;
        UInt32 totalChannels = 0, result = 0;
        for (UInt32 i = 0; i < buffers->mNumberBuffers; ++i) {
            const auto& b = buffers->mBuffers[i];
            if (!b.mData || !b.mNumberChannels || b.mNumberChannels > channels) return 0;
            const auto bytesPerFrame = static_cast<UInt32>(sizeof(float)) * b.mNumberChannels;
            if (b.mDataByteSize % bytesPerFrame) return 0;
            const auto count = b.mDataByteSize / bytesPerFrame;
            if (!count || count > maximum || (result && result != count)) return 0;
            result = count;
            totalChannels += b.mNumberChannels;
            if (totalChannels > channels) return 0;
        }
        return totalChannels == channels ? result : 0;
    }

    bool writeStereo(const float* input, AudioBufferList* buffers, UInt32 count) const noexcept {
        if (!count || frames(buffers, count) != count) return false;
        UInt32 offset = 0;
        for (UInt32 b = 0; b < buffers->mNumberBuffers; ++b) {
            auto& buffer = buffers->mBuffers[b];
            auto* data = static_cast<float*>(buffer.mData);
            for (UInt32 f = 0; f < count; ++f) {
                if (channels == 1) data[f] = .5f * input[f * 2] + .5f * input[f * 2 + 1];
                else for (UInt32 c = 0; c < buffer.mNumberChannels; ++c)
                    data[f * buffer.mNumberChannels + c] = input[f * 2 + offset + c];
            }
            offset += buffer.mNumberChannels;
        }
        return true;
    }
};
}
