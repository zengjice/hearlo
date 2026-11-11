#pragma once
#include <CoreAudio/CoreAudio.h>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hearlo {

struct InputStreamSelection {
    UInt32 first = 0;
    UInt32 count = 0;

    // Physical subdevice inputs precede the appended stereo tap/monitor.
    static InputStreamSelection select(const std::vector<UInt32>& physical,
                                       const std::vector<UInt32>& aggregate) {
        if (aggregate.size() <= physical.size())
            throw std::runtime_error("Cannot isolate the stereo source from physical inputs");
        for (size_t i = 0; i < physical.size(); ++i)
            if (!physical[i] || aggregate[i] != physical[i])
                throw std::runtime_error("Cannot isolate the stereo source from physical inputs");
        UInt32 channels = 0;
        for (size_t i = physical.size(); i < aggregate.size(); ++i) {
            if (!aggregate[i] || aggregate[i] > 2)
                throw std::runtime_error("Cannot isolate the stereo source from physical inputs");
            channels += aggregate[i];
        }
        if (channels != 2)
            throw std::runtime_error("Cannot isolate the stereo source from physical inputs");
        return {static_cast<UInt32>(physical.size()), static_cast<UInt32>(aggregate.size())};
    }

    template <typename WriteUsage, typename ReadUsage>
    void configure(void* io, WriteUsage write, ReadUsage read) const {
        if (!first) return;
        UInt32 size = static_cast<UInt32>(offsetof(AudioHardwareIOProcStreamUsage, mStreamIsOn) + sizeof(UInt32) * count);
        std::vector<std::byte> bytes(size);
        auto* usage = reinterpret_cast<AudioHardwareIOProcStreamUsage*>(bytes.data());
        usage->mIOProc = io;
        usage->mNumberStreams = count;
        for (UInt32 i = 0; i < count; ++i) usage->mStreamIsOn[i] = i >= first;
        write(size, usage);
        // Require readback to supply disabled flags, not the prior request.
        for (UInt32 i = 0; i < count; ++i) usage->mStreamIsOn[i] = UINT32_MAX;
        read(size, usage);
        if (size != bytes.size() || usage->mNumberStreams != count)
            throw std::runtime_error("Physical input streams were not disabled");
        for (UInt32 i = 0; i < count; ++i)
            if (bool(usage->mStreamIsOn[i]) != (i >= first))
                throw std::runtime_error("Physical input streams were not disabled");
    }

    bool copyStereo(const AudioBufferList* input, float* output, UInt32 frames) const noexcept {
        if (!input || input->mNumberBuffers != count || first >= count) return false;
        UInt32 channels = 0;
        for (UInt32 i = first; i < count; ++i) {
            const auto& buffer = input->mBuffers[i];
            if (!buffer.mData || !buffer.mNumberChannels || buffer.mNumberChannels > 2 ||
                buffer.mDataByteSize != static_cast<size_t>(frames) * buffer.mNumberChannels * sizeof(float))
                return false;
            channels += buffer.mNumberChannels;
        }
        if (channels != 2) return false;
        UInt32 offset = 0;
        for (UInt32 i = first; i < count; ++i) {
            const auto& buffer = input->mBuffers[i];
            const auto* data = static_cast<const float*>(buffer.mData);
            for (UInt32 frame = 0; frame < frames; ++frame)
                for (UInt32 channel = 0; channel < buffer.mNumberChannels; ++channel)
                    output[frame * 2 + offset + channel] = data[frame * buffer.mNumberChannels + channel];
            offset += buffer.mNumberChannels;
        }
        return true;
    }
};

}
