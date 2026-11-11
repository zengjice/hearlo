#include "DriverIDs.hpp"
#include "DriverRateConfiguration.hpp"
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

using namespace hearlo::driver;
namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
template <typename T>
T property(AudioServerPlugInDriverRef driver, AudioObjectID object, AudioObjectPropertySelector selector,
           AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    AudioObjectPropertyAddress address{selector, scope, kAudioObjectPropertyElementMain};
    T result{};
    UInt32 written = 0;
    require((*driver)->GetPropertyData(driver, object, 0, &address, 0, nullptr, sizeof(T), &written, &result) == noErr,
            "Property read succeeds");
    require(written == sizeof(T), "Property size matches caller type");
    return result;
}

template <typename T>
OSStatus setProperty(AudioServerPlugInDriverRef driver, AudioObjectID object,
                     AudioObjectPropertySelector selector, const T& value) {
    AudioObjectPropertyAddress address{selector, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    return (*driver)->SetPropertyData(driver, object, 0, &address, 0, nullptr, sizeof(T), &value);
}

struct Request { AudioObjectID device; UInt64 action; void* info; };
std::mutex requestMutex;
std::condition_variable requestCondition;
std::deque<Request> requests;
std::atomic<OSStatus> hostRequestStatus{noErr};
AudioServerPlugInDriverRef activeDriver = nullptr;

OSStatus requestedChange(AudioServerPlugInHostRef, AudioObjectID device, UInt64 action, void* info) {
    const auto status = hostRequestStatus.load();
    // Host calls may reenter the driver's property interface.
    const auto rate = property<Float64>(activeDriver, device, kAudioDevicePropertyNominalSampleRate);
    require(rate == 44100 || rate == 48000, "Reentrant property read sees a supported rate");
    {
        std::lock_guard<std::mutex> guard(requestMutex);
        requests.push_back({device, action, info});
    }
    requestCondition.notify_one();
    return status;
}

Request nextRequest() {
    std::unique_lock<std::mutex> guard(requestMutex);
    require(requestCondition.wait_for(guard, std::chrono::seconds(2), [] { return !requests.empty(); }),
            "Driver submits its configuration request to the host");
    const auto result = requests.front();
    requests.pop_front();
    return result;
}

template <typename Predicate>
void waitFor(Predicate predicate, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!predicate()) {
        require(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

Request requestRate(AudioServerPlugInDriverRef driver, AudioObjectID object,
                    AudioObjectPropertySelector selector, Float64 rate) {
    const auto device = object == monitor || object == monitorStream ? monitor : speaker;
    const auto before = property<Float64>(driver, device, kAudioDevicePropertyNominalSampleRate);
    OSStatus status;
    if (selector == kAudioDevicePropertyNominalSampleRate) {
        status = setProperty(driver, object, selector, rate);
    } else {
        auto format = property<AudioStreamBasicDescription>(driver, object, selector);
        format.mSampleRate = rate;
        status = setProperty(driver, object, selector, format);
    }
    require(status == noErr, "Supported rate request is accepted");
    const auto request = nextRequest();
    require(request.device == device && request.action == rate && request.info == nullptr,
            "Configuration request identifies the owning device and desired rate");
    require(property<Float64>(driver, device, kAudioDevicePropertyNominalSampleRate) == before,
            "Setter never changes the format before host permission");
    return request;
}

void applyRate(AudioServerPlugInDriverRef driver, AudioObjectID object,
               AudioObjectPropertySelector selector, Float64 rate) {
    const auto device = object == monitor || object == monitorStream ? monitor : speaker;
    if (property<Float64>(driver, device, kAudioDevicePropertyNominalSampleRate) == rate) return;
    const auto request = requestRate(driver, object, selector, rate);
    require((*driver)->PerformDeviceConfigurationChange(driver, request.device, request.action, request.info) == noErr,
            "Host-authorized rate change succeeds while both devices are stopped");
    require(property<Float64>(driver, device, kAudioDevicePropertyNominalSampleRate) == rate,
            "Device reports the committed nominal rate");
    const auto stream = device == monitor ? monitorStream : speakerStream;
    for (auto format : {kAudioStreamPropertyVirtualFormat, kAudioStreamPropertyPhysicalFormat})
        require(property<AudioStreamBasicDescription>(driver, stream, format).mSampleRate == rate,
                "Both stream formats track the committed device rate");
}

void verifyFormats(AudioServerPlugInDriverRef driver) {
    for (auto device : {speaker, monitor}) {
        const auto rates = property<std::array<AudioValueRange, 2>>(driver, device, kAudioDevicePropertyAvailableNominalSampleRates);
        require(rates[0].mMinimum == 44100 && rates[0].mMaximum == 44100 &&
                rates[1].mMinimum == 48000 && rates[1].mMaximum == 48000, "Both devices expose discrete 44.1/48kHz rates");
    }
    for (auto stream : {speakerStream, monitorStream}) {
        for (auto selector : {kAudioStreamPropertyAvailableVirtualFormats, kAudioStreamPropertyAvailablePhysicalFormats}) {
            const auto formats = property<std::array<AudioStreamRangedDescription, 2>>(driver, stream, selector);
            for (size_t i = 0; i < formats.size(); ++i) {
                const auto rate = i == 0 ? 44100 : 48000;
                const auto& format = formats[i];
                require(format.mFormat.mSampleRate == rate && format.mSampleRateRange.mMinimum == rate &&
                        format.mSampleRateRange.mMaximum == rate && format.mFormat.mChannelsPerFrame == 2 &&
                        format.mFormat.mBytesPerFrame == 8 && format.mFormat.mBitsPerChannel == 32,
                        "Both stream rate entries retain stereo Float32 PCM geometry");
            }
        }
    }
    AudioObjectPropertyAddress address{kAudioDevicePropertyAvailableNominalSampleRates,
                                       kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    UInt32 written = 99;
    AudioValueRange shortBuffer{};
    require((*driver)->GetPropertyData(driver, speaker, 0, &address, 0, nullptr, sizeof(shortBuffer), &written, &shortBuffer)
            == kAudioHardwareBadPropertySizeError && written == 0, "Short rate-list buffers are rejected without a partial result");
}

void verifyConfiguration(AudioServerPlugInDriverRef driver) {
    for (const auto rate : {0.0, 32000.0, 96000.0, std::numeric_limits<double>::quiet_NaN()})
        require(setProperty(driver, speaker, kAudioDevicePropertyNominalSampleRate, rate) == kAudioDeviceUnsupportedFormatError,
                "Unsupported and nonfinite nominal rates are rejected");
    const auto original = property<AudioStreamBasicDescription>(driver, speakerStream, kAudioStreamPropertyPhysicalFormat);
    for (unsigned field = 0; field < 7; ++field) {
        auto invalid = original;
        invalid.mSampleRate = 44100;
        switch (field) {
            case 0: invalid.mFormatID = kAudioFormatMPEG4AAC; break;
            case 1: invalid.mFormatFlags |= kAudioFormatFlagIsNonInterleaved; break;
            case 2: invalid.mBytesPerFrame = 4; break;
            case 3: invalid.mFramesPerPacket = 2; break;
            case 4: invalid.mBytesPerPacket = 4; break;
            case 5: invalid.mChannelsPerFrame = 1; break;
            case 6: invalid.mBitsPerChannel = 16; break;
        }
        require(setProperty(driver, speakerStream, kAudioStreamPropertyPhysicalFormat, invalid) == kAudioDeviceUnsupportedFormatError,
                "A supported rate does not permit an incompatible PCM layout");
    }
    auto request = requestRate(driver, speaker, kAudioDevicePropertyNominalSampleRate, 44100);
    for (auto device : {speaker, monitor})
        require((*driver)->StartIO(driver, device, 100) == kAudioHardwareIllegalOperationError,
                "Pending configuration cannot race with starting either side");
    require((*driver)->PerformDeviceConfigurationChange(driver, monitor, request.action, nullptr) == kAudioHardwareIllegalOperationError,
            "Host permission for one device cannot reconfigure its peer");
    require((*driver)->AbortDeviceConfigurationChange(driver, request.device, request.action, nullptr) == noErr,
            "Host may cancel a pending rate change");
    require(property<Float64>(driver, speaker, kAudioDevicePropertyNominalSampleRate) == 48000, "Abort preserves the original rate");
    applyRate(driver, speakerStream, kAudioStreamPropertyPhysicalFormat, 44100);
    require(property<Float64>(driver, monitor, kAudioDevicePropertyNominalSampleRate) == 48000,
            "Committing the speaker does not change an unauthorized monitor format");
    for (auto device : {speaker, monitor})
        require((*driver)->StartIO(driver, device, 100) == kAudioDeviceUnsupportedFormatError,
                "Different endpoint rates cannot start a corrupt loopback");
    request = requestRate(driver, monitorStream, kAudioStreamPropertyVirtualFormat, 44100);
    require((*driver)->AbortDeviceConfigurationChange(driver, request.device, request.action, nullptr) == noErr,
            "Peer cancellation leaves its format unchanged");
    applyRate(driver, speaker, kAudioDevicePropertyNominalSampleRate, 48000);
    hostRequestStatus.store(kAudioHardwareUnsupportedOperationError);
    requestRate(driver, speaker, kAudioDevicePropertyNominalSampleRate, 44100);
    waitFor([&] { return setProperty(driver, speaker, kAudioDevicePropertyNominalSampleRate, Float64{48000}) == noErr; },
            "Host rejection releases the pending change");
    hostRequestStatus.store(noErr);
    require(property<Float64>(driver, speaker, kAudioDevicePropertyNominalSampleRate) == 48000,
            "Rejected host request preserves the original format");
}

void verifyPairConfiguration(AudioServerPlugInDriverRef driver) {
    using hearlo::DriverRateStatus;
    const std::array<AudioObjectID, 2> devices{monitor, speaker};
    unsigned attempts = 0, pending = 0;
    const auto read = [&](AudioObjectID device, Float64 target) {
        const auto rates = property<std::array<AudioValueRange, 2>>(driver, device,
            kAudioDevicePropertyAvailableNominalSampleRates);
        bool supported = false;
        for (const auto& rate : rates) supported |= target >= rate.mMinimum && target <= rate.mMaximum;
        return hearlo::DriverRateState{property<Float64>(driver, device, kAudioDevicePropertyNominalSampleRate),
            property<UInt32>(driver, device, kAudioDevicePropertyDeviceIsRunning) != 0, supported};
    };
    const auto request = [&](AudioObjectID device, Float64 target) {
        ++attempts;
        const auto status = setProperty(driver, device, kAudioDevicePropertyNominalSampleRate, target);
        if (status == noErr) ++pending;
        return status;
    };
    const auto poll = [&] {
        if (pending) {
            const auto change = nextRequest();
            --pending;
            require((*driver)->PerformDeviceConfigurationChange(driver, change.device, change.action, change.info) == noErr,
                    "Pair coordinator waits for the real host-authorized commit");
        }
        return true;
    };
    const auto idleAt = [&](Float64 monitorRate, Float64 speakerRate) {
        const auto m = read(monitor, monitorRate), s = read(speaker, speakerRate);
        require(!m.running && !s.running && m.rate == monitorRate && s.rate == speakerRate,
                "Observed pair rates match the driver and the coordinator never starts audio");
    };
    const auto configure = [&](Float64 target) {
        require(pending == 0, "No unhandled request before the next configuration");
        attempts = 0;
        return hearlo::configureIdleDriverRate(devices, target, read, request, poll);
    };
    for (const Float64 target : {44100, 48000}) {
        auto result = configure(target);
        require(result.status == DriverRateStatus::configured && attempts == 2 &&
                result.requested == std::array<bool, 2>{true, true} &&
                result.initial == std::array<Float64, 2>{target == 44100 ? 48000.0 : 44100.0,
                                                        target == 44100 ? 48000.0 : 44100.0} &&
                result.observed == std::array<Float64, 2>{target, target}, "Idle pair changes in both directions");
        idleAt(target, target);
        result = configure(target);
        require(result.status == DriverRateStatus::configured && attempts == 0 &&
                result.requested == std::array<bool, 2>{false, false}, "Matching rates are a read-only no-op");
    }
    for (const auto active : devices) {
        require((*driver)->StartIO(driver, active, 300) == noErr, "Prepare an active endpoint");
        const auto result = configure(44100);
        require(result.status == DriverRateStatus::busy && result.failedDevice == active && attempts == 0,
                "Either active endpoint prevents any pair mutation");
        require((*driver)->StopIO(driver, active, 300) == noErr, "Stop the test endpoint");
        idleAt(48000, 48000);
    }
    auto result = hearlo::configureIdleDriverRate(devices, 44100,
        [&](AudioObjectID device, Float64 target) {
            auto state = read(device, target);
            if (device == speaker) state.supportsTarget = false;
            return state;
        }, request, poll);
    require(result.status == DriverRateStatus::unsupported && result.failedDevice == speaker && attempts == 0,
            "Unsupported second endpoint is detected before changing the first");
    result = configure(32000);
    require(result.status == DriverRateStatus::unsupported && attempts == 0, "Unsupported target cannot mutate the pair");
    result = hearlo::configureIdleDriverRate(devices, 44100, read, request, [] { return false; });
    require(result.status == DriverRateStatus::confirmationIncomplete && attempts == 0,
            "Cancellation before the first request leaves the pair unchanged");

    result = hearlo::configureIdleDriverRate(devices, 44100, read,
        [&](AudioObjectID device, Float64 target) {
            require((*driver)->StartIO(driver, speaker, 300) == noErr, "Simulate a client starting after preflight");
            return request(device, target);
        }, poll);
    require(result.status == DriverRateStatus::requestRejected && result.failedDevice == monitor &&
            result.error == kAudioHardwareIllegalOperationError && !result.requested[0] && pending == 0,
            "Real driver rejects the preflight-to-request activity race");
    require((*driver)->StopIO(driver, speaker, 300) == noErr, "Stop the racing client");
    idleAt(48000, 48000);

    attempts = 0;
    result = hearlo::configureIdleDriverRate(devices, 44100, read,
        [&](AudioObjectID device, Float64 target) {
            return device == speaker ? kAudioHardwareIllegalOperationError : request(device, target);
        }, poll);
    require(result.status == DriverRateStatus::requestRejected && result.failedDevice == speaker &&
            result.observed == std::array<Float64, 2>{44100, 48000} &&
            result.requested == std::array<bool, 2>{true, false}, "Second setter failure reports the partial configuration");
    idleAt(44100, 48000);
    require((*driver)->StartIO(driver, monitor, 300) == kAudioDeviceUnsupportedFormatError,
            "Partial pair cannot start a mismatched loopback");
    result = configure(44100);
    require(result.status == DriverRateStatus::configured && attempts == 1 &&
            result.requested == std::array<bool, 2>{false, true}, "Retry only requests the missing endpoint");
    require(configure(48000).status == DriverRateStatus::configured, "Restore the original pair");

    attempts = 0;
    result = hearlo::configureIdleDriverRate(devices, 44100, read, request, [&] {
        if (attempts == 1 && pending == 0) return false;
        return poll();
    });
    require(result.status == DriverRateStatus::confirmationIncomplete && attempts == 1 &&
            result.observed == std::array<Float64, 2>{44100, 48000}, "Expired deadline prevents the second request");
    require(configure(48000).status == DriverRateStatus::configured, "Recover after a between-device timeout");

    attempts = 0;
    result = hearlo::configureIdleDriverRate(devices, 44100, read, request, [&] {
        if (attempts == 2) return false;
        return poll();
    });
    require(result.status == DriverRateStatus::confirmationIncomplete && result.failedDevice == speaker &&
            result.requested == std::array<bool, 2>{true, true} && pending == 1 &&
            result.observed == std::array<Float64, 2>{44100, 48000}, "Timeout reports accepted but unconfirmed change");
    idleAt(44100, 48000);
    require((*driver)->StartIO(driver, monitor, 300) == kAudioHardwareIllegalOperationError,
            "Timed-out caller cannot start while the HAL request remains pending");
    poll();
    idleAt(44100, 44100);
    result = configure(44100);
    require(result.status == DriverRateStatus::configured && attempts == 0,
            "Late host commit remains possible after timeout and subsequent retry observes it");
    require(configure(48000).status == DriverRateStatus::configured, "Finish with the original stopped pair");
    idleAt(48000, 48000);
    std::cout << "PASS: idle pair coordinator, preflight, races, partial failure, retry and late HAL confirmation\n";
}
}

int main(int argc, char** argv) {
    require(argc == 2, "Driver bundle executable path is required");
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { std::cerr << dlerror() << '\n'; return 1; }
    auto factory = reinterpret_cast<void* (*)(CFAllocatorRef, CFUUIDRef)>(dlsym(library, "HearloDriverFactory"));
    require(factory != nullptr, "Published factory symbol exists in built bundle");
    auto driver = static_cast<AudioServerPlugInDriverRef>(factory(nullptr, kAudioServerPlugInTypeUUID));
    require(driver && *driver, "Factory returns AudioServerPlugIn interface");
    activeDriver = driver;
    AudioServerPlugInHostInterface testHost{};
    testHost.PropertiesChanged = [](AudioServerPlugInHostRef, AudioObjectID, UInt32,
                                    const AudioObjectPropertyAddress*) -> OSStatus { return noErr; };
    testHost.RequestDeviceConfigurationChange = requestedChange;
    require((*driver)->Initialize(driver, &testHost) == noErr, "Plugin initializes in the test host");
    require(property<UInt32>(driver, speaker, kAudioDevicePropertyIsHidden) == 0, "Speaker is visible");
    require(property<UInt32>(driver, monitor, kAudioDevicePropertyIsHidden) == 1, "Monitor is hidden");
    require(property<UInt32>(driver, monitor, kAudioDevicePropertyDeviceCanBeDefaultDevice,
                            kAudioObjectPropertyScopeInput) == 0, "Monitor cannot become default microphone");
    require(property<AudioObjectID>(driver, speaker, kAudioDevicePropertyStreams,
                                   kAudioObjectPropertyScopeOutput) == speakerStream, "Speaker has only output stream");
    AudioObjectPropertyAddress inputs{kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput, kAudioObjectPropertyElementMain};
    UInt32 size = 999;
    require((*driver)->GetPropertyDataSize(driver, speaker, 0, &inputs, 0, nullptr, &size) == noErr && size == 0,
            "Speaker exposes no microphone input");
    const auto asbd = property<AudioStreamBasicDescription>(driver, speakerStream, kAudioStreamPropertyPhysicalFormat);
    require(asbd.mSampleRate == defaultSampleRate && asbd.mChannelsPerFrame == 2 && asbd.mBitsPerChannel == 32,
            "Driver defaults to 48kHz stereo Float32");
    verifyFormats(driver);
    verifyConfiguration(driver);
    verifyPairConfiguration(driver);
    for (const Float64 rate : {44100, 48000}) {
        applyRate(driver, monitor, kAudioDevicePropertyNominalSampleRate, rate);
        applyRate(driver, speakerStream, kAudioStreamPropertyVirtualFormat, rate);
        require((*driver)->StartIO(driver, speaker, 100) == noErr, "Speaker starts");
        Float64 beforeSample = 0, afterSample = 0;
        UInt64 beforeTime = 0, afterTime = 0, beforeSeed = 0, afterSeed = 0;
        require((*driver)->GetZeroTimeStamp(driver, speaker, 100, &beforeSample, &beforeTime, &beforeSeed) == noErr,
                "Speaker clock is available");
        require((*driver)->StartIO(driver, monitor, 200) == noErr, "Monitor starts");
        require((*driver)->GetZeroTimeStamp(driver, monitor, 200, &afterSample, &afterTime, &afterSeed) == noErr && beforeSeed == afterSeed,
                "Starting monitor does not reset active speaker clock");
        waitFor([&] {
            require((*driver)->GetZeroTimeStamp(driver, speaker, 100, &afterSample, &afterTime, &afterSeed) == noErr,
                    "Active clock remains available");
            return afterSample > beforeSample;
        }, "Zero timestamp progresses at the selected sample rate");
        mach_timebase_info_data_t timebase{};
        mach_timebase_info(&timebase);
        const double expectedTicks = (afterSample - beforeSample) / rate * 1e9 * timebase.denom / timebase.numer;
        require(std::abs(static_cast<double>(afterTime - beforeTime) - expectedTicks) <= 1.1 && afterSeed == beforeSeed,
                "Sample/host-time slope matches the actual nominal rate within one mach tick");
        Float64 monitorSample = 0;
        UInt64 monitorTime = 0, monitorSeed = 0;
        require((*driver)->GetZeroTimeStamp(driver, monitor, 200, &monitorSample, &monitorTime, &monitorSeed) == noErr,
                "Monitor clock is available after a timestamp period");
        const double monitorTicks = (monitorSample - beforeSample) / rate * 1e9 * timebase.denom / timebase.numer;
        require(std::abs(static_cast<double>(monitorTime - beforeTime) - monitorTicks) <= 1.1 && monitorSeed == beforeSeed,
                "Monitor and speaker share the same rate and host-time anchor");
        const Float64 otherRate = rate == 44100 ? 48000 : 44100;
        require(setProperty(driver, speaker, kAudioDevicePropertyNominalSampleRate, otherRate) == kAudioHardwareIllegalOperationError,
                "Changing a running loopback is rejected without disturbing PCM");
        constexpr UInt32 count = 256;
        std::vector<float> source(count * 2), destination(count * 2);
        for (UInt32 i = 0; i < count * 2; ++i) source[i] = std::sin(i * 0.013f) * 0.1f;
        AudioServerPlugInIOCycleInfo cycle{};
        for (uint64_t start : {uint64_t{0}, uint64_t{ringFrames - 128}, uint64_t{ringFrames * 3}}) {
            cycle.mOutputTime.mSampleTime = start;
            require((*driver)->DoIOOperation(driver, speaker, speakerStream, 100, kAudioServerPlugInIOOperationWriteMix,
                                            count, &cycle, source.data(), nullptr) == noErr, "HAL write mix succeeds");
            cycle.mInputTime.mSampleTime = start + loopbackDelay;
            require((*driver)->DoIOOperation(driver, monitor, monitorStream, 200, kAudioServerPlugInIOOperationReadInput,
                                            count, &cycle, destination.data(), nullptr) == noErr, "HAL monitor read succeeds");
            require(source == destination, "PCM loopback is exact including ring boundary wrap");
        }
        cycle.mInputTime.mSampleTime = loopbackDelay;
        (*driver)->DoIOOperation(driver, monitor, monitorStream, 200, kAudioServerPlugInIOOperationReadInput,
                                 count, &cycle, destination.data(), nullptr);
        for (float value : destination) require(value == 0, "Overwritten old frames never replay newer audio");
        require((*driver)->StopIO(driver, speaker, 100) == noErr, "Speaker stops independently");
        require(setProperty(driver, speaker, kAudioDevicePropertyNominalSampleRate, otherRate) == kAudioHardwareIllegalOperationError,
                "Inactive endpoint cannot change while its peer is running");
        require((*driver)->StopIO(driver, monitor, 200) == noErr, "Monitor stops independently");
        require((*driver)->StartIO(driver, monitor, 200) == noErr, "Monitor restarts after both endpoints stop");
        require((*driver)->GetZeroTimeStamp(driver, monitor, 200, &monitorSample, &monitorTime, &monitorSeed) == noErr &&
                monitorSeed != beforeSeed, "Restart publishes a new clock seed");
        cycle.mInputTime.mSampleTime = ringFrames * 3 + loopbackDelay;
        (*driver)->DoIOOperation(driver, monitor, monitorStream, 200, kAudioServerPlugInIOOperationReadInput,
                                 count, &cycle, destination.data(), nullptr);
        for (float value : destination) require(value == 0, "Restart does not replay prior session audio");
        (*driver)->StopIO(driver, monitor, 200);
        std::cout << "PASS: " << rate << " Hz shared clock, exact PCM, wraparound and restart\n";
    }
    std::cout << "PASS: HAL topology, format lists, deferred commit, abort, host rejection and idle rate changes\n";
    std::cout << "Scope: test host only; macOS installation and physical audio are not verified.\n";
}
