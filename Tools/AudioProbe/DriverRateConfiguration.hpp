#pragma once

#include <CoreAudio/CoreAudio.h>
#include <array>

namespace hearlo {
struct DriverRateState {
    Float64 rate;
    bool running;
    bool supportsTarget;
};

enum class DriverRateStatus { configured, busy, unsupported, requestRejected, confirmationIncomplete };

struct DriverRateResult {
    DriverRateStatus status = DriverRateStatus::configured;
    AudioObjectID failedDevice = kAudioObjectUnknown;
    OSStatus error = noErr;
    std::array<Float64, 2> initial{};
    std::array<Float64, 2> observed{};
    std::array<bool, 2> requested{};
};

// Control-thread operation. Poll supplies the deadline/cancellation policy; it never starts I/O.
template <typename Read, typename Request, typename Poll>
DriverRateResult configureIdleDriverRate(const std::array<AudioObjectID, 2>& devices, Float64 target,
                                         Read read, Request request, Poll poll) {
    DriverRateResult result;
    const std::array<DriverRateState, 2> states{read(devices[0], target), read(devices[1], target)};
    for (size_t i = 0; i < devices.size(); ++i)
        result.initial[i] = result.observed[i] = states[i].rate;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (!states[i].supportsTarget || (target != 44100 && target != 48000)) {
            result.status = DriverRateStatus::unsupported;
            result.failedDevice = devices[i];
            return result;
        }
        if (states[i].running) {
            result.status = DriverRateStatus::busy;
            result.failedDevice = devices[i];
            return result;
        }
    }
    const auto finish = [&](DriverRateStatus status, AudioObjectID device, OSStatus error = noErr) {
        result.status = status;
        result.failedDevice = device;
        result.error = error;
        for (size_t i = 0; i < devices.size(); ++i) result.observed[i] = read(devices[i], target).rate;
        return result;
    };
    for (size_t i = 0; i < devices.size(); ++i) {
        if (result.observed[i] == target) continue;
        if (!poll()) return finish(DriverRateStatus::confirmationIncomplete, devices[i]);
        const auto status = request(devices[i], target);
        if (status != noErr) return finish(DriverRateStatus::requestRejected, devices[i], status);
        result.requested[i] = true;
        while (true) {
            result.observed[i] = read(devices[i], target).rate;
            if (result.observed[i] == target) break;
            if (!poll()) return finish(DriverRateStatus::confirmationIncomplete, devices[i]);
        }
    }
    auto completed = finish(DriverRateStatus::configured, kAudioObjectUnknown);
    for (size_t i = 0; i < devices.size(); ++i) {
        if (completed.observed[i] != target) {
            completed.status = DriverRateStatus::confirmationIncomplete;
            completed.failedDevice = devices[i];
        }
    }
    return completed;
}
}
