#include "DriverIDs.hpp"
#include <CoreFoundation/CFPlugInCOM.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

using namespace hearlo::driver;

namespace {
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<Float64>::is_always_lock_free);
constexpr uint64_t emptyStamp = std::numeric_limits<uint64_t>::max();
struct Frame {
    std::atomic<uint64_t> stamp{emptyStamp};
    std::atomic<uint64_t> stereo{0};
};
std::array<Frame, ringFrames> ring;
std::atomic<UInt32> references{1};
std::atomic<UInt32> speakerClients{0}, monitorClients{0};
std::atomic<bool> speakerActive{true}, monitorActive{true};
std::atomic<UInt64> anchor{0}, clockSeed{1};
std::atomic<Float64> speakerRate{defaultSampleRate}, monitorRate{defaultSampleRate};
UInt64 speakerPendingRate = 0, monitorPendingRate = 0;
double ticksPerSecond = 0;
std::mutex lifecycleMutex;
AudioServerPlugInHostRef host = nullptr;
AudioObjectID speakerRequest = speaker, monitorRequest = monitor;

bool isDevice(AudioObjectID id) { return id == speaker || id == monitor; }
bool isStream(AudioObjectID id) { return id == speakerStream || id == monitorStream; }
bool isObject(AudioObjectID id) { return id == kAudioObjectPlugInObject || isDevice(id) || isStream(id); }
bool isInput(AudioObjectID id) { return id == monitor || id == monitorStream; }
bool matchesScope(AudioObjectID id, AudioObjectPropertyScope scope) {
    return scope == kAudioObjectPropertyScopeGlobal ||
           scope == (isInput(id) ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput);
}

Float64 rateFor(AudioObjectID id) { return (isInput(id) ? monitorRate : speakerRate).load(); }
bool supportedRate(Float64 rate) { return rate == 44100 || rate == 48000; }
bool running() { return speakerClients.load() != 0 || monitorClients.load() != 0; }
UInt64& pendingRateFor(AudioObjectID device) { return device == monitor ? monitorPendingRate : speakerPendingRate; }

void resetClock() {
    for (auto& frame : ring) frame.stamp.store(emptyStamp);
    anchor.store(mach_absolute_time());
    clockSeed.fetch_add(1);
}

AudioStreamBasicDescription format(Float64 rate) {
    return {rate, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked,
            channels * sizeof(Float32), 1, channels * sizeof(Float32), channels, 32, 0};
}

void requestConfiguration(void* context) {
    const auto device = *static_cast<AudioObjectID*>(context);
    UInt64 action = 0;
    {
        std::lock_guard<std::mutex> guard(lifecycleMutex);
        action = pendingRateFor(device);
    }
    if (!action) return;
    const auto status = host->RequestDeviceConfigurationChange(host, device, action, nullptr);
    if (status != noErr) {
        std::lock_guard<std::mutex> guard(lifecycleMutex);
        if (pendingRateFor(device) == action) pendingRateFor(device) = 0;
    }
}

OSStatus requestRate(AudioObjectID device, Float64 rate) {
    if (!supportedRate(rate)) return kAudioDeviceUnsupportedFormatError;
    {
        std::lock_guard<std::mutex> guard(lifecycleMutex);
        auto& pending = pendingRateFor(device);
        if (pending) return pending == rate ? noErr : kAudioHardwareIllegalOperationError;
        if (rateFor(device) == rate) return noErr;
        // Both ends must be stopped before changing their shared loopback time line.
        if (running() || !host || !host->RequestDeviceConfigurationChange)
            return kAudioHardwareIllegalOperationError;
        pending = static_cast<UInt64>(rate);
    }
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
                     device == speaker ? &speakerRequest : &monitorRequest, requestConfiguration);
    return noErr;
}

OSStatus propertySize(AudioObjectID id, const AudioObjectPropertyAddress* address, UInt32* size) {
    if (!isObject(id)) return kAudioHardwareBadObjectError;
    if (!address || !size) return kAudioHardwareIllegalOperationError;
    switch (address->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner: *size = sizeof(UInt32); return noErr;
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer: *size = sizeof(CFStringRef); return noErr;
        case kAudioObjectPropertyOwnedObjects:
            *size = id == kAudioObjectPlugInObject ? 2 * sizeof(AudioObjectID) :
                    (isDevice(id) && matchesScope(id, address->mScope) ? sizeof(AudioObjectID) : 0);
            return noErr;
        default: break;
    }
    if (id == kAudioObjectPlugInObject) {
        switch (address->mSelector) {
            case kAudioPlugInPropertyBundleID:
            case kAudioPlugInPropertyResourceBundle: *size = sizeof(CFStringRef); return noErr;
            case kAudioPlugInPropertyDeviceList: *size = 2 * sizeof(AudioObjectID); return noErr;
            case kAudioPlugInPropertyTranslateUIDToDevice: *size = sizeof(AudioObjectID); return noErr;
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    if (isDevice(id)) {
        switch (address->mSelector) {
            case kAudioDevicePropertyDeviceUID:
            case kAudioDevicePropertyModelUID: *size = sizeof(CFStringRef); return noErr;
            case kAudioDevicePropertyTransportType:
            case kAudioDevicePropertyRelatedDevices:
            case kAudioDevicePropertyClockDomain:
            case kAudioDevicePropertyDeviceIsAlive:
            case kAudioDevicePropertyDeviceIsRunning:
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            case kAudioDevicePropertyLatency:
            case kAudioDevicePropertySafetyOffset:
            case kAudioDevicePropertyZeroTimeStampPeriod:
            case kAudioDevicePropertyClockAlgorithm:
            case kAudioDevicePropertyClockIsStable:
            case kAudioDevicePropertyIsHidden: *size = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyStreams:
                *size = matchesScope(id, address->mScope) ? sizeof(AudioObjectID) : 0; return noErr;
            case kAudioObjectPropertyControlList: *size = 0; return noErr;
            case kAudioDevicePropertyNominalSampleRate: *size = sizeof(Float64); return noErr;
            case kAudioDevicePropertyAvailableNominalSampleRates: *size = 2 * sizeof(AudioValueRange); return noErr;
            case kAudioDevicePropertyPreferredChannelsForStereo: *size = 2 * sizeof(UInt32); return noErr;
            case kAudioDevicePropertyPreferredChannelLayout:
                *size = offsetof(AudioChannelLayout, mChannelDescriptions); return noErr;
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    switch (address->mSelector) {
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency: *size = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat: *size = sizeof(AudioStreamBasicDescription); return noErr;
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats: *size = 2 * sizeof(AudioStreamRangedDescription); return noErr;
        default: return kAudioHardwareUnknownPropertyError;
    }
}

Boolean hasProperty(AudioServerPlugInDriverRef, AudioObjectID id, pid_t,
                    const AudioObjectPropertyAddress* address) {
    UInt32 size = 0;
    return propertySize(id, address, &size) == noErr;
}

OSStatus isSettable(AudioServerPlugInDriverRef driver, AudioObjectID id, pid_t pid,
                   const AudioObjectPropertyAddress* address, Boolean* result) {
    if (!result) return kAudioHardwareIllegalOperationError;
    if (!hasProperty(driver, id, pid, address)) return kAudioHardwareUnknownPropertyError;
    *result = (isStream(id) && (address->mSelector == kAudioStreamPropertyIsActive ||
                address->mSelector == kAudioStreamPropertyVirtualFormat ||
                address->mSelector == kAudioStreamPropertyPhysicalFormat)) ||
              (isDevice(id) && address->mSelector == kAudioDevicePropertyNominalSampleRate);
    return noErr;
}

OSStatus getSize(AudioServerPlugInDriverRef, AudioObjectID id, pid_t,
                 const AudioObjectPropertyAddress* address, UInt32, const void*, UInt32* size) {
    return propertySize(id, address, size);
}

OSStatus getData(AudioServerPlugInDriverRef, AudioObjectID id, pid_t,
                 const AudioObjectPropertyAddress* address, UInt32 qualifierSize, const void* qualifier,
                 UInt32 capacity, UInt32* written, void* output) {
    if (!written) return kAudioHardwareIllegalOperationError;
    *written = 0;
    UInt32 size = 0;
    const auto status = propertySize(id, address, &size);
    if (status != noErr) return status;
    if (capacity < size) return kAudioHardwareBadPropertySizeError;
    if (size && !output) return kAudioHardwareIllegalOperationError;
    *written = size;
    if (!size) return noErr;
    const auto selector = address->mSelector;
    const auto integer = [&](UInt32 value) { std::memcpy(output, &value, sizeof(value)); };
    const auto string = [&](CFStringRef value) {
        CFRetain(value);
        std::memcpy(output, &value, sizeof(value));
    };
    switch (selector) {
        case kAudioObjectPropertyBaseClass: integer(kAudioObjectClassID); return noErr;
        case kAudioObjectPropertyClass:
            integer(id == kAudioObjectPlugInObject ? kAudioPlugInClassID : isDevice(id) ? kAudioDeviceClassID : kAudioStreamClassID);
            return noErr;
        case kAudioObjectPropertyOwner:
            integer(id == kAudioObjectPlugInObject ? kAudioObjectUnknown : isDevice(id) ? kAudioObjectPlugInObject :
                    (isInput(id) ? monitor : speaker)); return noErr;
        case kAudioObjectPropertyName:
            string(id == kAudioObjectPlugInObject ? CFSTR("Hearlo Audio") : isInput(id) ? CFSTR("Hearlo Monitor") : CFSTR("Hearlo Speaker"));
            return noErr;
        case kAudioObjectPropertyManufacturer: string(CFSTR("Hearlo")); return noErr;
        case kAudioObjectPropertyOwnedObjects:
            if (id == kAudioObjectPlugInObject) { const AudioObjectID devices[] = {speaker, monitor}; std::memcpy(output, devices, size); }
            else integer(isInput(id) ? monitorStream : speakerStream);
            return noErr;
        default: break;
    }
    if (id == kAudioObjectPlugInObject) {
        switch (selector) {
            case kAudioPlugInPropertyBundleID: string(CFSTR("com.gravtice.hearlo.audio.driver")); return noErr;
            case kAudioPlugInPropertyResourceBundle: string(CFSTR("")); return noErr;
            case kAudioPlugInPropertyDeviceList: {
                const AudioObjectID devices[] = {speaker, monitor}; std::memcpy(output, devices, size); return noErr;
            }
            case kAudioPlugInPropertyTranslateUIDToDevice: {
                if (qualifierSize != sizeof(CFStringRef) || !qualifier) return kAudioHardwareBadPropertySizeError;
                CFStringRef uid = *static_cast<const CFStringRef*>(qualifier);
                if (!uid) return kAudioHardwareIllegalOperationError;
                integer(CFEqual(uid, CFSTR("com.gravtice.hearlo.audio.speaker")) ? speaker :
                        CFEqual(uid, CFSTR("com.gravtice.hearlo.audio.monitor")) ? monitor : kAudioObjectUnknown);
                return noErr;
            }
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    if (isDevice(id)) {
        switch (selector) {
            case kAudioDevicePropertyDeviceUID: string(isInput(id) ? CFSTR("com.gravtice.hearlo.audio.monitor") : CFSTR("com.gravtice.hearlo.audio.speaker")); return noErr;
            case kAudioDevicePropertyModelUID: string(CFSTR("com.gravtice.hearlo.audio.model.v1")); return noErr;
            case kAudioDevicePropertyTransportType: integer(kAudioDeviceTransportTypeVirtual); return noErr;
            case kAudioDevicePropertyRelatedDevices: integer(isInput(id) ? speaker : monitor); return noErr;
            case kAudioDevicePropertyClockDomain: integer(0x48656172); return noErr;
            case kAudioDevicePropertyClockAlgorithm: integer(kAudioDeviceClockAlgorithmRaw); return noErr;
            case kAudioDevicePropertyClockIsStable:
            case kAudioDevicePropertyDeviceIsAlive: integer(1); return noErr;
            case kAudioDevicePropertyDeviceIsRunning:
                integer((isInput(id) ? monitorClients.load() : speakerClients.load()) > 0); return noErr;
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
                integer(id == speaker && address->mScope == kAudioObjectPropertyScopeOutput); return noErr;
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice: integer(0); return noErr;
            case kAudioDevicePropertyLatency: integer(isInput(id) ? loopbackDelay : 0); return noErr;
            case kAudioDevicePropertySafetyOffset: integer(0); return noErr;
            case kAudioDevicePropertyZeroTimeStampPeriod: integer(clockPeriod); return noErr;
            case kAudioDevicePropertyIsHidden: integer(isInput(id)); return noErr;
            case kAudioDevicePropertyStreams: integer(isInput(id) ? monitorStream : speakerStream); return noErr;
            case kAudioDevicePropertyNominalSampleRate: {
                const auto rate = rateFor(id); std::memcpy(output, &rate, size); return noErr;
            }
            case kAudioDevicePropertyAvailableNominalSampleRates: {
                const AudioValueRange ranges[] = {{44100, 44100}, {48000, 48000}};
                std::memcpy(output, ranges, size); return noErr;
            }
            case kAudioDevicePropertyPreferredChannelsForStereo: {
                const UInt32 stereo[] = {1, 2}; std::memcpy(output, stereo, size); return noErr;
            }
            case kAudioDevicePropertyPreferredChannelLayout: {
                AudioChannelLayout layout{}; layout.mChannelLayoutTag = kAudioChannelLayoutTag_Stereo;
                std::memcpy(output, &layout, size); return noErr;
            }
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    switch (selector) {
        case kAudioStreamPropertyIsActive: integer(isInput(id) ? monitorActive.load() : speakerActive.load()); return noErr;
        case kAudioStreamPropertyDirection: integer(isInput(id)); return noErr;
        case kAudioStreamPropertyTerminalType: integer(kAudioStreamTerminalTypeLine); return noErr;
        case kAudioStreamPropertyStartingChannel: integer(1); return noErr;
        case kAudioStreamPropertyLatency: integer(0); return noErr;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat: {
            const auto value = format(rateFor(id)); std::memcpy(output, &value, size); return noErr;
        }
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats: {
            const AudioStreamRangedDescription values[] = {{format(44100), {44100, 44100}},
                                                           {format(48000), {48000, 48000}}};
            std::memcpy(output, values, size); return noErr;
        }
        default: return kAudioHardwareUnknownPropertyError;
    }
}

OSStatus setData(AudioServerPlugInDriverRef driver, AudioObjectID id, pid_t pid,
                 const AudioObjectPropertyAddress* address, UInt32, const void*, UInt32 size, const void* data) {
    Boolean settable = false;
    auto status = isSettable(driver, id, pid, address, &settable);
    if (status != noErr) return status;
    if (!settable || !data) return kAudioHardwareIllegalOperationError;
    if (address->mSelector == kAudioStreamPropertyIsActive) {
        if (size != sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
        (isInput(id) ? monitorActive : speakerActive).store(*static_cast<const UInt32*>(data) != 0);
        if (host) host->PropertiesChanged(host, id, 1, address);
        return noErr;
    }
    if (address->mSelector == kAudioDevicePropertyNominalSampleRate) {
        if (size != sizeof(Float64)) return kAudioHardwareBadPropertySizeError;
        return requestRate(id, *static_cast<const Float64*>(data));
    }
    if (size != sizeof(AudioStreamBasicDescription)) return kAudioHardwareBadPropertySizeError;
    const auto value = *static_cast<const AudioStreamBasicDescription*>(data);
    const auto supported = format(value.mSampleRate);
    if (value.mFormatID != supported.mFormatID || value.mFormatFlags != supported.mFormatFlags ||
        value.mBytesPerFrame != supported.mBytesPerFrame || value.mFramesPerPacket != 1 ||
        value.mBytesPerPacket != supported.mBytesPerPacket || value.mChannelsPerFrame != channels ||
        value.mBitsPerChannel != 32) return kAudioDeviceUnsupportedFormatError;
    return requestRate(isInput(id) ? monitor : speaker, value.mSampleRate);
}

OSStatus initialize(AudioServerPlugInDriverRef, AudioServerPlugInHostRef newHost) {
    host = newHost;
    mach_timebase_info_data_t info{};
    mach_timebase_info(&info);
    ticksPerSecond = 1e9 * info.denom / info.numer;
    anchor.store(mach_absolute_time());
    return noErr;
}

OSStatus startIO(AudioServerPlugInDriverRef, AudioObjectID device, UInt32) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    std::lock_guard<std::mutex> guard(lifecycleMutex);
    if (speakerPendingRate || monitorPendingRate) return kAudioHardwareIllegalOperationError;
    if (speakerRate.load() != monitorRate.load()) return kAudioDeviceUnsupportedFormatError;
    if (!running()) resetClock();
    (device == monitor ? monitorClients : speakerClients).fetch_add(1);
    return noErr;
}

OSStatus stopIO(AudioServerPlugInDriverRef, AudioObjectID device, UInt32) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    std::lock_guard<std::mutex> guard(lifecycleMutex);
    auto& clients = device == monitor ? monitorClients : speakerClients;
    if (clients.load() == 0) return kAudioHardwareIllegalOperationError;
    clients.fetch_sub(1);
    return noErr;
}

OSStatus zeroTime(AudioServerPlugInDriverRef, AudioObjectID device, UInt32,
                  Float64* sample, UInt64* time, UInt64* seed) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    if (!sample || !time || !seed || ticksPerSecond == 0) return kAudioHardwareIllegalOperationError;
    const auto origin = anchor.load();
    const auto now = mach_absolute_time();
    const double periodTicks = ticksPerSecond / rateFor(device) * clockPeriod;
    const auto periods = static_cast<UInt64>((now - origin) / periodTicks);
    *sample = static_cast<double>(periods * clockPeriod);
    *time = origin + static_cast<UInt64>(periods * periodTicks);
    *seed = clockSeed.load();
    return noErr;
}

OSStatus willDoIO(AudioServerPlugInDriverRef, AudioObjectID device, UInt32, UInt32 operation,
                  Boolean* willDo, Boolean* inPlace) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    if (!willDo || !inPlace) return kAudioHardwareIllegalOperationError;
    *willDo = (device == speaker && operation == kAudioServerPlugInIOOperationWriteMix) ||
              (device == monitor && operation == kAudioServerPlugInIOOperationReadInput);
    *inPlace = true;
    return noErr;
}

OSStatus ioBoundary(AudioServerPlugInDriverRef, AudioObjectID device, UInt32, UInt32, UInt32,
                    const AudioServerPlugInIOCycleInfo*) {
    return isDevice(device) ? noErr : kAudioHardwareBadDeviceError;
}

OSStatus doIO(AudioServerPlugInDriverRef, AudioObjectID device, AudioObjectID stream, UInt32,
               UInt32 operation, UInt32 frameCount, const AudioServerPlugInIOCycleInfo* cycle,
               void* buffer, void*) {
    if (!cycle || !buffer || frameCount > ringFrames) return kAudioHardwareIllegalOperationError;
    auto* samples = static_cast<float*>(buffer);
    if (device == speaker && stream == speakerStream && operation == kAudioServerPlugInIOOperationWriteMix) {
        if (!speakerActive.load()) return noErr;
        if (!std::isfinite(cycle->mOutputTime.mSampleTime) || cycle->mOutputTime.mSampleTime < 0)
            return kAudioHardwareIllegalOperationError;
        const auto start = static_cast<uint64_t>(cycle->mOutputTime.mSampleTime);
        for (UInt32 i = 0; i < frameCount; ++i) {
            auto& frame = ring[(start + i) % ringFrames];
            uint64_t packed = 0;
            std::memcpy(&packed, samples + i * channels, sizeof(packed));
            // Atomic payload plus invalidation prevents concurrent readers accepting a torn wrap.
            frame.stamp.store(emptyStamp);
            frame.stereo.store(packed);
            frame.stamp.store(start + i);
        }
        return noErr;
    }
    if (device == monitor && stream == monitorStream && operation == kAudioServerPlugInIOOperationReadInput) {
        std::fill_n(samples, frameCount * channels, 0.0f);
        if (!monitorActive.load() || !std::isfinite(cycle->mInputTime.mSampleTime) ||
            cycle->mInputTime.mSampleTime < loopbackDelay) return noErr;
        const auto start = static_cast<uint64_t>(cycle->mInputTime.mSampleTime) - loopbackDelay;
        for (UInt32 i = 0; i < frameCount; ++i) {
            auto& frame = ring[(start + i) % ringFrames];
            if (frame.stamp.load() != start + i) continue;
            const auto packed = frame.stereo.load();
            if (frame.stamp.load() == start + i) std::memcpy(samples + i * channels, &packed, sizeof(packed));
        }
        return noErr;
    }
    return kAudioHardwareIllegalOperationError;
}

OSStatus createDevice(AudioServerPlugInDriverRef, CFDictionaryRef, const AudioServerPlugInClientInfo*, AudioObjectID*) {
    return kAudioHardwareUnsupportedOperationError;
}
OSStatus destroyDevice(AudioServerPlugInDriverRef, AudioObjectID) { return kAudioHardwareUnsupportedOperationError; }
OSStatus clientChanged(AudioServerPlugInDriverRef, AudioObjectID device, const AudioServerPlugInClientInfo*) {
    return isDevice(device) ? noErr : kAudioHardwareBadDeviceError;
}
OSStatus performConfiguration(AudioServerPlugInDriverRef, AudioObjectID device, UInt64 action, void* info) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    if (info || !supportedRate(static_cast<Float64>(action))) return kAudioDeviceUnsupportedFormatError;
    std::lock_guard<std::mutex> guard(lifecycleMutex);
    auto& pending = pendingRateFor(device);
    if (pending != action) return kAudioHardwareIllegalOperationError;
    pending = 0;
    if (running()) return kAudioHardwareIllegalOperationError;
    (device == monitor ? monitorRate : speakerRate).store(static_cast<Float64>(action));
    resetClock();
    return noErr;
}
OSStatus abortConfiguration(AudioServerPlugInDriverRef, AudioObjectID device, UInt64 action, void* info) {
    if (!isDevice(device)) return kAudioHardwareBadDeviceError;
    std::lock_guard<std::mutex> guard(lifecycleMutex);
    auto& pending = pendingRateFor(device);
    if (info || pending != action || !action) return kAudioHardwareIllegalOperationError;
    pending = 0;
    return noErr;
}
ULONG addRef(void*) { return references.fetch_add(1) + 1; }
ULONG release(void*) {
    auto current = references.load();
    while (current && !references.compare_exchange_weak(current, current - 1)) {}
    return current ? current - 1 : 0;
}
HRESULT queryInterface(void* driver, REFIID uuid, LPVOID* result) {
    if (!result) return E_POINTER;
    *result = nullptr;
    const auto requested = CFUUIDCreateFromUUIDBytes(nullptr, uuid);
    const bool matches = CFEqual(requested, kAudioServerPlugInDriverInterfaceUUID) || CFEqual(requested, IUnknownUUID);
    CFRelease(requested);
    if (!matches) return E_NOINTERFACE;
    *result = driver;
    addRef(driver);
    return S_OK;
}

AudioServerPlugInDriverInterface interface{
    nullptr, queryInterface, addRef, release, initialize, createDevice, destroyDevice,
    clientChanged, clientChanged, performConfiguration, abortConfiguration,
    hasProperty, isSettable, getSize, getData, setData,
    startIO, stopIO, zeroTime, willDoIO, ioBoundary, doIO, ioBoundary
};
AudioServerPlugInDriverInterface* interfacePointer = &interface;
}

extern "C" __attribute__((visibility("default"))) void* HearloDriverFactory(CFAllocatorRef, CFUUIDRef type) {
    return type && CFEqual(type, kAudioServerPlugInTypeUUID) ? &interfacePointer : nullptr;
}
