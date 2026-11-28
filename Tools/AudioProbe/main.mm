#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#import <Security/Security.h>
#include <mach/mach_time.h>
#include "hearlo/AnalysisFeed.hpp"
#include "hearlo/PlaybackFeed.hpp"
#include "DriverRateConfiguration.hpp"
#include "OutputRouteValidation.hpp"
#include "InputStreamSelection.hpp"
#include "OutputBufferLayout.hpp"
#include "PlaybackWorker.hpp"
#include "AnalysisWake.hpp"
#include "ProcessExitWatch.hpp"
#include "ProcessExclusionCache.hpp"
#include "AsyncDiscovery.hpp"
#include "../../Shared/ProcessResourcesJSON.h"
#include "../../Shared/SourceActivityClock.hpp"
#include "RouteLock.hpp"
#include "ProcessingControl.hpp"
#include "EffectSampleWriter.hpp"
#ifdef HEARLO_WITH_DETECTOR
#include "DetectorPipeline.hpp"
#include "DetectorRequestMetricsJSON.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
struct OutputUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };
class AudioActivity {
public:
    AudioActivity() : token_([NSProcessInfo.processInfo
        beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
        reason:@"Hearlo live audio forwarding"]) {}
    ~AudioActivity() { [NSProcessInfo.processInfo endActivity:token_]; }
    AudioActivity(const AudioActivity&) = delete;
    AudioActivity& operator=(const AudioActivity&) = delete;
private:
    id<NSObject> token_;
};
volatile sig_atomic_t interrupted = 0;
void handleSignal(int) { interrupted = 1; }
void check(OSStatus status, const char* action) {
    if (status != noErr) throw std::runtime_error(std::string(action) + ": OSStatus " + std::to_string(status));
}
double numericOption(const char* text) {
    size_t consumed = 0;
    const std::string value(text);
    const double number = std::stod(value, &consumed);
    if (consumed != value.size()) throw std::runtime_error("Invalid numeric option: " + value);
    return number;
}
void emit(NSDictionary* value) {
    NSData* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:nil];
    fwrite(data.bytes, 1, data.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}
AudioObjectPropertyAddress address(AudioObjectPropertySelector selector,
                                    AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    return {selector, scope, kAudioObjectPropertyElementMain};
}
template <typename T>
T get(AudioObjectID object, AudioObjectPropertySelector selector,
      AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    auto a = address(selector, scope);
    T value{};
    UInt32 size = sizeof(value);
    check(AudioObjectGetPropertyData(object, &a, 0, nullptr, &size, &value), "Read Core Audio property");
    return value;
}
template <typename T>
std::vector<T> list(AudioObjectID object, AudioObjectPropertySelector selector,
                    AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal,
                    const std::atomic_bool* cancelled = nullptr) {
    auto a = address(selector, scope);
    UInt32 size = 0;
    if (cancelled && cancelled->load()) return {};
    check(AudioObjectGetPropertyDataSize(object, &a, 0, nullptr, &size), "Read Core Audio list size");
    std::vector<T> result(size / sizeof(T));
    if (cancelled && cancelled->load()) return {};
    if (size) check(AudioObjectGetPropertyData(object, &a, 0, nullptr, &size, result.data()), "Read Core Audio list");
    result.resize(size / sizeof(T));
    return result;
}
NSString* stringProperty(AudioObjectID object, AudioObjectPropertySelector selector) {
    return CFBridgingRelease(get<CFStringRef>(object, selector));
}
UInt32 channels(AudioObjectID device, AudioObjectPropertyScope scope) {
    auto a = address(kAudioDevicePropertyStreamConfiguration, scope);
    UInt32 size = 0;
    check(AudioObjectGetPropertyDataSize(device, &a, 0, nullptr, &size), "Read channel layout size");
    std::vector<std::byte> bytes(size);
    check(AudioObjectGetPropertyData(device, &a, 0, nullptr, &size, bytes.data()), "Read channel layout");
    const auto* buffers = reinterpret_cast<const AudioBufferList*>(bytes.data());
    UInt32 count = 0;
    for (UInt32 i = 0; i < buffers->mNumberBuffers; ++i) count += buffers->mBuffers[i].mNumberChannels;
    return count;
}
AudioObjectID objectForIdentifier(AudioObjectPropertySelector selector, NSString* identifier) {
    auto a = address(selector);
    CFStringRef value = (__bridge CFStringRef)identifier;
    AudioObjectID result = kAudioObjectUnknown;
    UInt32 size = sizeof(result);
    check(AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, sizeof(value), &value, &size, &result), "Find Core Audio identifier");
    return result;
}
AudioDeviceID deviceForUID(NSString* uid) {
    const auto result = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, uid);
    if (result == kAudioObjectUnknown) throw OutputUnavailable("Audio device is not installed or connected: " + std::string(uid.UTF8String));
    return result;
}
std::vector<AudioDeviceID> validateOutputRoute(AudioDeviceID output) {
    std::vector<AudioDeviceID> aggregates;
    NSString* outputUID = stringProperty(output, kAudioDevicePropertyDeviceUID);
    hearlo::validateOutputRoute(outputUID ? outputUID.UTF8String : "", [&](const std::string& uid) {
        const auto device = deviceForUID(@(uid.c_str()));
        std::vector<std::string> members;
        if (get<AudioClassID>(device, kAudioObjectPropertyClass) == kAudioAggregateDeviceClassID) {
            aggregates.push_back(device);
            NSArray* values = CFBridgingRelease(get<CFArrayRef>(device, kAudioAggregateDevicePropertyFullSubDeviceList));
            if (!values) throw std::runtime_error("Aggregate output has no readable member list");
            for (NSString* member in values) members.emplace_back(member.UTF8String);
        }
        return members;
    });
    return aggregates;
}
UInt32 validateFloatOutput(AudioDeviceID device, AudioObjectPropertyScope scope) {
    const auto channelCount = channels(device, scope);
    if (channelCount != 1 && channelCount != 2)
        throw std::runtime_error("Output requires one or two channels");
    const auto rate = get<Float64>(device, kAudioDevicePropertyNominalSampleRate);
    hearlo::validateOutputSampleRate(rate);
    for (const auto stream : list<AudioStreamID>(device, kAudioDevicePropertyStreams, scope)) {
        const auto format = get<AudioStreamBasicDescription>(stream, kAudioStreamPropertyVirtualFormat);
        if (format.mSampleRate != rate || format.mBitsPerChannel != 32 ||
            format.mFormatID != kAudioFormatLinearPCM || !(format.mFormatFlags & kAudioFormatFlagIsFloat))
            throw std::runtime_error("S0 probe requires Float32 streams at the device sample rate");
    }
    return static_cast<UInt32>(rate);
}
std::vector<UInt32> inputStreamChannels(AudioDeviceID device) {
    std::vector<UInt32> result;
    for (const auto stream : list<AudioStreamID>(device, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput))
        result.push_back(get<AudioStreamBasicDescription>(stream, kAudioStreamPropertyVirtualFormat).mChannelsPerFrame);
    return result;
}

hearlo::InputStreamSelection selectSourceInput(AudioDeviceID device, const std::vector<UInt32>& physical) {
    const auto selection = hearlo::InputStreamSelection::select(physical, inputStreamChannels(device));
    const auto streams = list<AudioStreamID>(device, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput);
    const auto rate = get<Float64>(device, kAudioDevicePropertyNominalSampleRate);
    if (streams.size() != selection.count)
        throw std::runtime_error("Cannot isolate the stereo source from physical inputs");
    for (UInt32 i = selection.first; i < selection.count; ++i) {
        const auto format = get<AudioStreamBasicDescription>(streams[i], kAudioStreamPropertyVirtualFormat);
        if (format.mSampleRate != rate || format.mBitsPerChannel != 32 ||
            format.mFormatID != kAudioFormatLinearPCM || !(format.mFormatFlags & kAudioFormatFlagIsFloat))
            throw std::runtime_error("S0 probe requires Float32 streams at the device sample rate");
    }
    return selection;
}

void configureSourceInput(AudioDeviceID device, AudioDeviceIOProcID io, hearlo::InputStreamSelection selection) {
    const auto property = address(kAudioDevicePropertyIOProcStreamUsage, kAudioObjectPropertyScopeInput);
    selection.configure(reinterpret_cast<void*>(io),
        [&](UInt32 size, AudioHardwareIOProcStreamUsage* usage) {
            check(AudioObjectSetPropertyData(device, &property, 0, nullptr, size, usage), "Configure source input streams");
        },
        [&](UInt32& size, AudioHardwareIOProcStreamUsage* usage) {
            check(AudioObjectGetPropertyData(device, &property, 0, nullptr, &size, usage), "Verify source input streams");
        });
}
void showDevices() {
    NSMutableArray* values = [NSMutableArray array];
    const auto output = get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice);
    for (const auto device : list<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDevices)) {
        [values addObject:@{@"id":@(device), @"name":stringProperty(device, kAudioObjectPropertyName),
          @"uid":stringProperty(device, kAudioDevicePropertyDeviceUID),
          @"input_channels":@(channels(device, kAudioObjectPropertyScopeInput)),
          @"output_channels":@(channels(device, kAudioObjectPropertyScopeOutput)),
          @"sample_rate":@(get<Float64>(device, kAudioDevicePropertyNominalSampleRate)), @"default_output":@(device == output)}];
    }
    emit(@{@"devices":values});
}
int showDriverStatus() {
    const auto plugin = objectForIdentifier(kAudioHardwarePropertyTranslateBundleIDToPlugIn, @"com.gravtice.hearlo.audio.driver");
    const auto speaker = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, @"com.gravtice.hearlo.audio.speaker");
    const auto monitor = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, @"com.gravtice.hearlo.audio.monitor");
    NSMutableDictionary* result = [@{@"event":@"driver_status", @"plugin_id":@(plugin),
        @"speaker_id":@(speaker), @"monitor_id":@(monitor), @"audio_started":@NO} mutableCopy];
    if (!plugin && !speaker && !monitor) {
        result[@"state"] = @"not_loaded";
        emit(result);
        return 2;
    }
    bool valid = plugin && speaker && monitor;
    const auto speakerRate = speaker ? get<Float64>(speaker, kAudioDevicePropertyNominalSampleRate) : 0;
    const auto visible = list<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDevices);
    const auto defaultInput = get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice);
    for (const auto device : {speaker, monitor}) {
        if (!device) continue;
        const bool isMonitor = device == monitor;
        const auto inputs = channels(device, kAudioObjectPropertyScopeInput);
        const auto outputs = channels(device, kAudioObjectPropertyScopeOutput);
        const auto rate = isMonitor ? get<Float64>(device, kAudioDevicePropertyNominalSampleRate) : speakerRate;
        const bool hidden = get<UInt32>(device, kAudioDevicePropertyIsHidden) != 0;
        const bool listed = std::find(visible.begin(), visible.end(), device) != visible.end();
        const bool canBeDefaultInput = get<UInt32>(device, kAudioDevicePropertyDeviceCanBeDefaultDevice,
                                                   kAudioObjectPropertyScopeInput) != 0;
        result[isMonitor ? @"monitor" : @"speaker"] = @{@"input_channels":@(inputs), @"output_channels":@(outputs),
            @"sample_rate":@(rate), @"hidden":@(hidden), @"listed":@(listed),
            @"can_be_default_input":@(canBeDefaultInput), @"default_input":@(device == defaultInput)};
        valid = valid && inputs == (isMonitor ? 2 : 0) && outputs == (isMonitor ? 0 : 2) &&
                (rate == 44100 || rate == 48000) && rate == speakerRate &&
                hidden == isMonitor && listed != isMonitor && !canBeDefaultInput && device != defaultInput;
    }
    result[@"state"] = valid ? @"ready" : @"invalid_topology";
    emit(result);
    return valid ? 0 : 1;
}
int configureDriverRate(Float64 target) {
    const auto plugin = objectForIdentifier(kAudioHardwarePropertyTranslateBundleIDToPlugIn, @"com.gravtice.hearlo.audio.driver");
    const auto speaker = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, @"com.gravtice.hearlo.audio.speaker");
    const auto monitor = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, @"com.gravtice.hearlo.audio.monitor");
    NSMutableDictionary* output = [@{@"event":@"driver_rate_configuration", @"requested_sample_rate":@(target),
        @"plugin_id":@(plugin), @"speaker_id":@(speaker), @"monitor_id":@(monitor), @"audio_started":@NO} mutableCopy];
    if (!plugin || !speaker || !monitor) {
        output[@"state"] = @"not_loaded";
        emit(output);
        return 2;
    }
    const auto read = [](AudioObjectID device, Float64 rate) {
        const auto available = list<AudioValueRange>(device, kAudioDevicePropertyAvailableNominalSampleRates);
        return hearlo::DriverRateState{
            get<Float64>(device, kAudioDevicePropertyNominalSampleRate),
            get<UInt32>(device, kAudioDevicePropertyDeviceIsRunning) != 0,
            std::any_of(available.begin(), available.end(), [rate](const auto& range) {
                return rate >= range.mMinimum && rate <= range.mMaximum;
            })};
    };
    const auto request = [](AudioObjectID device, Float64 rate) {
        auto property = address(kAudioDevicePropertyNominalSampleRate);
        return AudioObjectSetPropertyData(device, &property, 0, nullptr, sizeof(rate), &rate);
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const auto result = hearlo::configureIdleDriverRate({monitor, speaker}, target, read, request, [&] {
        if (interrupted || std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return !interrupted && std::chrono::steady_clock::now() < deadline;
    });
    NSString* state = nil;
    switch (result.status) {
        case hearlo::DriverRateStatus::configured: state = @"configured"; break;
        case hearlo::DriverRateStatus::busy: state = @"busy"; break;
        case hearlo::DriverRateStatus::unsupported: state = @"unsupported"; break;
        case hearlo::DriverRateStatus::requestRejected: state = @"request_rejected"; break;
        case hearlo::DriverRateStatus::confirmationIncomplete: state = interrupted ? @"interrupted" : @"confirmation_incomplete"; break;
    }
    output[@"state"] = state;
    output[@"failed_device_id"] = @(result.failedDevice);
    output[@"os_status"] = @(result.error);
    output[@"initial_rates"] = @{@"monitor":@(result.initial[0]), @"speaker":@(result.initial[1])};
    output[@"observed_rates"] = @{@"monitor":@(result.observed[0]), @"speaker":@(result.observed[1])};
    output[@"requests_accepted"] = @{@"monitor":@(result.requested[0]), @"speaker":@(result.requested[1])};
    emit(output);
    return result.status == hearlo::DriverRateStatus::configured ? 0 : 1;
}

NSString* processExecutable(pid_t pid) {
    SecCodeRef code = nullptr;
    const auto attributes = @{(__bridge NSString*)kSecGuestAttributePid:@(pid)};
    if (SecCodeCopyGuestWithAttributes(nullptr, (__bridge CFDictionaryRef)attributes,
                                      kSecCSDefaultFlags, &code) != errSecSuccess) return nil;
    CFURLRef path = nullptr;
    const auto status = SecCodeCopyPath(reinterpret_cast<SecStaticCodeRef>(code), kSecCSDefaultFlags, &path);
    CFRelease(code);
    if (status != errSecSuccess) return nil;
    NSURL* url = CFBridgingRelease(path);
    NSNumber* directory = nil;
    if (![url getResourceValue:&directory forKey:NSURLIsDirectoryKey error:nil]) return nil;
    // A main executable is represented by its bundle; helpers may be individual files.
    NSURL* executable = directory.boolValue ? [NSBundle bundleWithURL:url].executableURL : url;
    return executable.URLByResolvingSymlinksInPath.URLByStandardizingPath.path;
}

NSDictionary* processDetails(AudioObjectID process, hearlo::ProcessExclusionCache* exclusions = nullptr,
                             const std::atomic_bool* cancelled = nullptr) {
    const auto read = [process, cancelled](AudioObjectPropertySelector selector, void* value, UInt32 size) {
        auto property = address(selector);
        if (cancelled && cancelled->load()) return false;
        const auto status = AudioObjectGetPropertyData(process, &property, 0, nullptr, &size, value);
        if (status == kAudioHardwareBadObjectError) return false;
        check(status, "Read audio process property");
        return true;
    };
    pid_t pid = 0;
    UInt32 playing = 0;
    CFStringRef identifier = nullptr;
    if (!read(kAudioProcessPropertyPID, &pid, sizeof(pid))) return nil;
    if (exclusions && exclusions->excludes(process, pid)) return nil;
    if (!read(kAudioProcessPropertyIsRunningOutput, &playing, sizeof(playing)) ||
        !read(kAudioProcessPropertyBundleID, &identifier, sizeof(identifier))) return nil;
    NSString* bundleID = CFBridgingRelease(identifier);
    return @{@"id":@(process), @"pid":@(pid), @"bundle_id":bundleID ?: @"", @"playing":@(playing != 0)};
}

NSBundle* appForPath(NSString* appPath) {
    const auto url = [NSURL fileURLWithPath:appPath].URLByResolvingSymlinksInPath.URLByStandardizingPath;
    NSBundle* app = [NSBundle bundleWithURL:url];
    if ([url.pathExtension caseInsensitiveCompare:@"app"] != NSOrderedSame || !app.bundleIdentifier.length ||
        !app.executablePath || ![NSFileManager.defaultManager isExecutableFileAtPath:app.executablePath])
        throw std::runtime_error("Selected app must be an existing application bundle with an executable");
    return app;
}

struct AppProcessCandidate {
    NSDictionary* details;
    std::unique_ptr<hearlo::ProcessExclusionCache::Watch> lifetime;
};
using AppProcessSelection = std::vector<AppProcessCandidate>;

using SourceClock = std::chrono::steady_clock;
struct AppSourceObservation {
    NSDictionary* activity = nil;
    uint64_t observedAtUs = 0;

    bool fresh(uint64_t nowUs) const {
        return observedAtUs && nowUs >= observedAtUs && nowUs - observedAtUs <= hearlo::maximumSourceObservationAgeUs;
    }
    bool idle(uint64_t nowUs) const {
        return [activity[@"state"] isEqual:@"idle"] && fresh(nowUs);
    }
    void update(const AppSourceObservation& next) {
        if (next.observedAtUs >= observedAtUs) *this = next;
    }
};

struct AppProcessDiscovery {
    AppProcessSelection candidates;
    AppSourceObservation source;
    bool complete = false;
};

struct AppDiscovery {
    hearlo::AsyncDiscovery<AppProcessDiscovery> membership{true};
    hearlo::AsyncDiscovery<AppSourceObservation> output;
    std::shared_ptr<hearlo::ProcessExclusionCache> exclusions = std::make_shared<hearlo::ProcessExclusionCache>();
    void invalidate() {
        // A superseded scan still owns its cache until it leaves the discovery queue.
        if (membership.invalidate()) exclusions = std::make_shared<hearlo::ProcessExclusionCache>();
        output.invalidate();
    }
};

struct AppSourcePoll {
    SourceClock::time_point lastCallback, nextRecheck{};
    uint64_t frames = 0;
    explicit AppSourcePoll(SourceClock::time_point now) : lastCallback(now) {}
    bool recheckDue(SourceClock::time_point now, uint64_t currentFrames, bool idle) {
        if (frames != currentFrames) {
            frames = currentFrames;
            lastCallback = now;
        }
        return !idle && now >= nextRecheck && now - lastCallback >= std::chrono::milliseconds(100);
    }
};

struct SourceProgress {
    bool confirmedIdle = false, reportedIdle = false;
    bool shouldReport(const AppSourceObservation& source, uint64_t nowUs, bool periodic) {
        const bool currentIdle = source.idle(nowUs);
        confirmedIdle |= currentIdle;
        if (!periodic && (!currentIdle || reportedIdle)) return false;
        if (currentIdle || ![source.activity[@"state"] isEqual:@"idle"]) reportedIdle = currentIdle;
        return true;
    }
};

bool validateCallbackStream(uint64_t callbacks, uint64_t layoutErrors, bool stopped, bool confirmedIdle) {
    const bool stoppedBeforeCallbacks = stopped && !callbacks && confirmedIdle;
    if (layoutErrors || (!callbacks && !stoppedBeforeCallbacks))
        throw std::runtime_error("Audio probe did not produce a valid continuous callback stream");
    return stoppedBeforeCallbacks;
}

AppSourceObservation selectedOutputActivity(NSDictionary<NSNumber*, NSNumber*>* bindings,
                                            const std::atomic_bool* cancelled = nullptr) {
    AppSourceObservation observation{nil, hearlo::continuousMicroseconds()};
    NSUInteger playing = 0;
    for (NSNumber* binding in bindings) {
        const AudioObjectID object = binding.unsignedIntValue;
        auto pidProperty = address(kAudioProcessPropertyPID);
        pid_t pid = 0;
        UInt32 size = sizeof(pid);
        if ((cancelled && cancelled->load()) ||
            AudioObjectGetPropertyData(object, &pidProperty, 0, nullptr, &size, &pid) != noErr ||
            pid != bindings[binding].intValue) return observation;
        auto playingProperty = address(kAudioProcessPropertyIsRunningOutput);
        UInt32 running = 0;
        size = sizeof(running);
        if ((cancelled && cancelled->load()) ||
            AudioObjectGetPropertyData(object, &playingProperty, 0, nullptr, &size, &running) != noErr)
            return observation;
        playing += running != 0;
    }
    observation.activity = @{@"state":playing ? @"playing" : @"idle", @"selected_processes":@(bindings.count),
                             @"playing_processes":@(playing)};
    return observation;
}

NSDictionary* appSourceActivity(NSDictionary* selection) {
    NSUInteger playing = 0;
    for (NSDictionary* process in selection[@"processes"])
        if ([process[@"playing"] boolValue]) ++playing;
    NSNumber* unresolvedPlaying = selection[@"unresolved_playing_processes"];
    const auto unresolved = [selection[@"unresolved_pids"] count];
    const auto possiblyPlaying = unresolvedPlaying ? unresolvedPlaying.unsignedIntegerValue : unresolved;
    return @{@"state":playing ? @"playing" : possiblyPlaying ? @"unknown" : @"idle",
        @"selected_processes":@([selection[@"processes"] count]), @"playing_processes":@(playing),
        @"unresolved_processes":@(unresolved), @"unresolved_playing_processes":@(possiblyPlaying)};
}

NSDictionary* sourceActivity(NSDictionary* observation, uint64_t observedAtUs) {
    if (!observation) return @{@"state":@"unknown"};
    NSMutableDictionary* result = [observation mutableCopy];
    result[@"observed_at_continuous_us"] = @(observedAtUs);
    return result;
}

NSDictionary* appProcesses(NSBundle* app, bool revalidate, hearlo::ProcessExclusionCache* exclusions = nullptr,
                           AppProcessSelection* candidates = nullptr, const std::atomic_bool* cancelled = nullptr) {
    NSString* prefix = [app.bundlePath stringByAppendingString:@"/Contents/"];
    NSMutableArray* values = [NSMutableArray array];
    NSMutableArray* unresolved = [NSMutableArray array];
    NSUInteger unresolvedPlaying = 0;
    const auto objects = list<AudioObjectID>(kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList,
                                            kAudioObjectPropertyScopeGlobal, cancelled);
    if (cancelled && cancelled->load()) return nil;
    if (exclusions && app) exclusions->beginPoll(prefix.fileSystemRepresentation, objects);
    for (const auto process : objects) {
        if (cancelled && cancelled->load()) return nil;
        NSDictionary* details = processDetails(process, app ? exclusions : nullptr, cancelled);
        if (cancelled && cancelled->load()) return nil;
        if (!details) continue;
        if (app) {
            const auto pid = [details[@"pid"] intValue];
            if (pid <= 0 || pid == getpid()) continue;
            auto watch = exclusions ? exclusions->watch(pid) : nullptr;
            NSString* executable = processExecutable(pid);
            if (cancelled && cancelled->load()) return nil;
            const bool wasPlaying = [details[@"playing"] boolValue];
            if (!executable) {
                [unresolved addObject:details[@"pid"]];
                unresolvedPlaying += wasPlaying;
                continue;
            }
            if (![executable hasPrefix:prefix]) {
                if (exclusions) exclusions->remember(process, pid, executable.fileSystemRepresentation, std::move(watch), [&] {
                    return [processExecutable(pid) isEqualToString:executable];
                });
                continue;
            }
            std::unique_ptr<hearlo::ProcessExclusionCache::Watch> lifetime;
            NSDictionary* selectedDetails = details;
            if (revalidate) {
                lifetime = std::make_unique<hearlo::ProcessExclusionCache::Watch>(pid);
                if (!lifetime->unchanged()) {
                    [unresolved addObject:details[@"pid"]];
                    unresolvedPlaying += wasPlaying;
                    continue;
                }
                auto property = address(kAudioHardwarePropertyTranslatePIDToProcessObject);
                AudioObjectID current = kAudioObjectUnknown;
                UInt32 size = sizeof(current);
                if (cancelled && cancelled->load()) return nil;
                const auto status = AudioObjectGetPropertyData(kAudioObjectSystemObject, &property, sizeof(pid), &pid,
                                                               &size, &current);
                if (cancelled && cancelled->load()) return nil;
                if (status != kAudioHardwareBadObjectError) check(status, "Revalidate app audio process");
                NSDictionary* latest = status == noErr && current == process ? processDetails(current, nullptr, cancelled) : nil;
                if (cancelled && cancelled->load()) return nil;
                if (status != noErr || current != process || !latest || [latest[@"pid"] intValue] != pid ||
                    !lifetime->unchanged() || ![processExecutable(pid) isEqualToString:executable] || !lifetime->unchanged()) {
                    [unresolved addObject:details[@"pid"]];
                    unresolvedPlaying += wasPlaying || [latest[@"playing"] boolValue];
                    continue;
                }
                selectedDetails = latest;
            }
            NSMutableDictionary* selected = [selectedDetails mutableCopy];
            selected[@"executable"] = executable;
            [values addObject:selected];
            if (candidates) candidates->push_back({selected, std::move(lifetime)});
        } else {
            [values addObject:details];
        }
    }
    if (app) {
        return @{@"processes":values, @"app_path":app.bundlePath, @"app_bundle_id":app.bundleIdentifier,
               @"unresolved_pids":unresolved, @"unresolved_playing_processes":@(unresolvedPlaying), @"audio_started":@NO,
               @"selection":@"executable_within_selected_app", @"requires_revalidation":@(!revalidate)};
    }
    return @{@"processes":values};
}

void showProcesses(NSString* appPath) {
    emit(appProcesses(appPath ? appForPath(appPath) : nil, false));
}

bool requestAppDiscovery(NSBundle* app, AppDiscovery& discovery) {
    return discovery.membership.request([app, exclusions = discovery.exclusions](const std::atomic_bool& cancelled) {
        AppProcessDiscovery result;
        // Include time spent in Core Audio when evaluating observation freshness.
        result.source.observedAtUs = hearlo::continuousMicroseconds();
        NSDictionary* selection = appProcesses(app, true, exclusions.get(), &result.candidates, &cancelled);
        if (!selection) return result;
        result.complete = [selection[@"unresolved_pids"] count] == 0;
        result.source.activity = appSourceActivity(selection);
        return result;
    });
}

constexpr UInt32 maxFrames = 8192;
class AnalysisWorker {
public:
    AnalysisWorker(UInt32 stallMilliseconds, uint64_t epoch)
        : feed_(epoch, [](void* context) noexcept { static_cast<hearlo::AnalysisWake*>(context)->notify(); }, wake_.get()),
          epoch_(epoch), stallMilliseconds_(stallMilliseconds) {}
    ~AnalysisWorker() { stop(); }
    hearlo::AnalysisFeed* feed() noexcept { return &feed_; }
    void start(hearlo::PlaybackFeed& playback, std::optional<float> threshold, const hearlo::ProcessingControl& control) {
        worker_ = std::thread([this, &playback, threshold, &control] { run(playback, threshold, control); });
    }
    void stop() {
        stopping_.store(true);
        wake();
        if (worker_.joinable()) worker_.join();
    }
    void wake() noexcept { wake_->notify(); }
    NSDictionary* snapshot() const {
        const auto s = feed_.statistics();
        NSMutableDictionary* result = [@{@"enabled":@YES, @"stream_epoch":@(epoch_), @"offered_frames":@(s.offeredFrames), @"queued_frames":@(s.queuedFrames),
            @"dropped_frames":@(s.droppedFrames), @"skipped_frames":@(s.skippedFrames),
            @"processed_frames":@(s.processedFrames), @"samples":@(s.analysisSamples),
            @"nonzero_samples":@(s.nonzeroSamples), @"segments":@(s.segments),
            @"stall_active":@(stallActive_.load()), @"stall_completed":@(stallCompleted_.load()),
            @"mapped_chunks":@(mapped_.load()), @"mapping_errors":@(mappingErrors_.load())} mutableCopy];
#ifdef HEARLO_WITH_DETECTOR
        const char* states[] = {"disabled", "configuring", "ready", "failed", "warming", "idle"};
        const auto error = detector_.errorMessage();
        const auto backlog = detector_.backlogSnapshot();
        const auto applied = appliedControlRequest_.load();
        result[@"detector"] = @{@"state":@(states[static_cast<unsigned>(detector_.state.load())]),
            @"applied_control_revision":@(hearlo::ProcessingControl::revision(applied)),
            @"applied_model":applied ? (hearlo::ProcessingControl::qwen(applied) ? @"qwen-metal" : @"light") : NSNull.null,
            @"applied_strength":applied ? @(hearlo::strengthName(hearlo::ProcessingControl::strength(applied))) : NSNull.null,
            @"requests":@(detector_.requests.load()), @"completed":@(detector_.completed.load()),
            @"submitted_spans":@(detector_.submittedSpans.load()), @"unmapped_spans":@(detector_.unmappedSpans.load()),
            @"failures":@(detector_.failures.load()), @"error":error.empty() ? NSNull.null : @(error.c_str()),
            @"backpressure_pauses":@(detector_.backpressurePauses.load()),
            @"backpressure_recoveries":@(detector_.backpressureRecoveries.load()),
            @"backpressure_aborts":@(detector_.backpressureAborts.load()),
            @"silence_pauses":@(detector_.silencePauses.load()),
            @"silence_resumes":@(detector_.silenceResumes.load()),
            @"request_timing":hearlo::detectorRequestMetricsJSON(detector_.requestTiming->snapshot()),
            @"resources":hearlo::processResourcesJSON(detector_.resources->snapshot()),
            @"last_backlog":@{@"failure_count":@(backlog.failureCount), @"pending_blocks":@(backlog.pendingBlocks),
                @"poll_gap_us":@(backlog.pollGapUs), @"previous_wait_us":@(backlog.previousWaitUs),
                @"requests":@(backlog.requests), @"completed":@(backlog.completed),
                @"pending_requests":@(backlog.pendingRequests), @"waited_for_detector":@(backlog.waitedForDetector),
                @"client_ready":@(backlog.clientReady)}};
#endif
        return result;
    }
    bool valid() const { return feed_.statistics().analysisSamples > 0 && mappingErrors_.load() == 0; }

private:
    void run(hearlo::PlaybackFeed& playback, std::optional<float> threshold, const hearlo::ProcessingControl& control) {
        @autoreleasepool {
#ifdef HEARLO_WITH_DETECTOR
            std::unique_ptr<hearlo::DetectorPipeline> detector;
            uint64_t appliedRequest = 0;
            uint64_t lastWaitUs = 0;
            bool waitedForDetector = false;
#else
            (void)playback;
            (void)threshold;
            (void)control;
#endif
            using Clock = std::chrono::steady_clock;
            hearlo::AnalysisChunk chunk{};
            for (;;) {
                @autoreleasepool {
#ifdef HEARLO_WITH_DETECTOR
                    if (stopping_.load()) detector.reset();
                    const auto request = control.value();
                    if (threshold && !stopping_.load() && request != appliedRequest) {
                        detector.reset();
                        playback.setProcessingEnabled(false);
                        appliedRequest = request;
                        const auto revision = hearlo::ProcessingControl::revision(request);
                        playback.setConfigRevision(revision);
                        detector_.state.store(hearlo::DetectorState::disabled);
                        try {
                            if (hearlo::ProcessingControl::enabled(request))
                                detector = std::make_unique<hearlo::DetectorPipeline>(feed_, playback, detector_, *threshold,
                                    revision, hearlo::processingGain(hearlo::ProcessingControl::strength(request)), wake_, hearlo::ProcessingControl::qwen(request));
                        } catch (const std::exception& error) {
                            detector_.fail(error.what());
                        }
                        appliedControlRequest_.store(request);
                    }
                    if (detector) {
                        try { detector->poll(lastWaitUs, waitedForDetector); }
                        catch (const std::exception& error) { detector.reset(); detector_.fail(error.what()); }
                        lastWaitUs = 0;
                        waitedForDetector = false;
                        if (detector && !detector->canRead()) {
                            const auto beforeWait = Clock::now();
                            wake_->waitForOneMillisecond();
                            lastWaitUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - beforeWait).count();
                            waitedForDetector = true;
                            continue;
                        }
                    }
#endif
                    const auto state = feed_.read(chunk);
                    if (state == hearlo::AnalysisRead::empty) {
                        if (stopping_.load()) return;
#ifdef HEARLO_WITH_DETECTOR
                        const auto beforeWait = Clock::now();
#endif
                        wake_->wait();
#ifdef HEARLO_WITH_DETECTOR
                        lastWaitUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - beforeWait).count();
                        waitedForDetector = false;
#endif
                        continue;
                    }
                    if (state == hearlo::AnalysisRead::ready && chunk.frames &&
                        chunk.firstSample + chunk.frames > hearlo::AnalysisResampler::groupDelay / hearlo::AnalysisResampler::ratio) {
                        hearlo::SourceInterval interval{};
                        if (feed_.mapInterval(chunk.streamEpoch, chunk.generation, chunk.firstSample, chunk.firstSample + chunk.frames, interval) &&
                            interval.start >= chunk.sourceOrigin)
                            mapped_.fetch_add(1);
                        else mappingErrors_.fetch_add(1);
                    }
#ifdef HEARLO_WITH_DETECTOR
                    if (detector && state == hearlo::AnalysisRead::ready) {
                        try { detector->consume(chunk); }
                        catch (const std::exception& error) { detector.reset(); detector_.fail(error.what()); }
                    }
#endif
                    if (stallMilliseconds_ && !stallCompleted_.load() && !stopping_.load() && feed_.statistics().processedFrames >= 24000) {
#ifdef HEARLO_WITH_DETECTOR
                        // Fault injection must exercise active decisions, not just model loading.
                        if (threshold && (detector_.state.load() != hearlo::DetectorState::ready ||
                                          !detector_.submittedSpans.load())) continue;
#endif
                        stallActive_.store(true);
                        const auto until = Clock::now() + std::chrono::milliseconds(stallMilliseconds_);
                        while (!stopping_.load() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        stallActive_.store(false);
                        stallCompleted_.store(!stopping_.load());
                    }
                }
            }
        }
    }
    std::shared_ptr<hearlo::AnalysisWake> wake_ = std::make_shared<hearlo::AnalysisWake>();
    hearlo::AnalysisFeed feed_;
    const uint64_t epoch_;
    const UInt32 stallMilliseconds_;
#ifdef HEARLO_WITH_DETECTOR
    hearlo::DetectorStatistics detector_;
    std::atomic<uint64_t> appliedControlRequest_{0};
#endif
    std::atomic<bool> stopping_{false}, stallActive_{false}, stallCompleted_{false};
    std::atomic<uint64_t> mapped_{0}, mappingErrors_{0};
    std::thread worker_;
};

struct Context {
    Context(UInt32 rate, UInt32 quantum, UInt32 delay, bool analyze, UInt32 stall, UInt32 playbackStall,
            uint64_t epoch, bool workgroup, std::optional<float> threshold, const hearlo::ProcessingControl& control)
        : analysis(analyze ? std::make_unique<AnalysisWorker>(stall, epoch) : nullptr),
          playback(rate, quantum, delay, analysis ? analysis->feed() : nullptr, epoch), sampleRate(rate), quantumFrames(quantum),
          worker(playback, rate, quantum, playbackStall, workgroup) {
        if (analysis) analysis->start(playback, threshold, control);
    }
    ~Context() { stopWorker(); }
    void stopWorker() {
        worker.stop();
        if (analysis) analysis->stop();
    }
    NSDictionary* playbackSnapshot() const {
        const auto s = playback.statistics();
        const auto w = worker.statistics();
        const auto d = playback.detectionStatistics();
        const auto gain = playback.appliedGainStatistics();
        return @{@"captured_frames":@(s.capturedFrames), @"normalized_frames":@(s.normalizedFrames),
                 @"device_sample_rate":@(sampleRate), @"dsp_sample_rate":@48000,
                 @"output_channels":@(outputLayout.channels), @"callback_frames":@(quantumFrames),
                 @"generated_frames":@(s.generatedFrames), @"played_frames":@(s.playedFrames),
                 @"fault":@(static_cast<uint32_t>(s.fault)),
                 @"applied_gain":@{@"revision":@(gain.revision), @"frames":@(gain.frames),
                     @"signal_frames":@(gain.signalFrames), @"attenuated_frames":@(gain.attenuatedFrames),
                     @"deep_frames":@(gain.deepFrames), @"accepted_spans":@(gain.acceptedSpans),
                     @"expired_spans":@(gain.expiredSpans)},
                 @"detection":@{@"accepted":@(d.acceptedSpans), @"expired":@(d.expiredSpans),
                     @"rejected":@(d.rejectedSpans), @"dropped":@(d.droppedSpans),
                     @"stale_stream":@(d.staleStreamSpans), @"stale_config":@(d.staleConfigSpans),
                     @"invalid":@(d.invalidSpans)},
                 @"worker":@{@"realtime_status":@(w.schedulingStatus), @"workgroup_enabled":@(w.workgroupEnabled),
                     @"workgroup_status":@(w.workgroupStatus), @"joins":@(w.joins), @"leaves":@(w.leaves),
                     @"intervals":@(w.intervals), @"finishes":@(w.finishes), @"late_intervals":@(w.lateIntervals),
                     @"render_delay_us":@(w.renderDelayUS), @"render_margin_min_us":@(w.renderMarginMinUS),
                     @"render_work_max_us":@(w.renderWorkMaxUS)}};
    }
    std::unique_ptr<AnalysisWorker> analysis;
    hearlo::PlaybackFeed playback;
    const UInt32 sampleRate, quantumFrames;
    std::array<float, maxFrames * 2> input{}, output{};
    bool tone = false;
    hearlo::InputStreamSelection inputSelection;
    hearlo::OutputBufferLayout outputLayout;
    uint64_t toneFrame = 0;
    std::atomic<uint64_t> callbacks{0}, frames{0}, nonzeroFrames{0}, nonzeroOutputFrames{0}, layoutErrors{0};
    std::atomic<uint64_t> firstNonzeroOutputHostTime{0};
    std::atomic<float> lastPeak{0};
    std::atomic<bool> formatChanged{false};
    hearlo::PlaybackWorker worker;
};

void clear(AudioBufferList* buffers) noexcept {
    if (!buffers) return;
    for (UInt32 i = 0; i < buffers->mNumberBuffers; ++i)
        if (buffers->mBuffers[i].mData) std::memset(buffers->mBuffers[i].mData, 0, buffers->mBuffers[i].mDataByteSize);
}
OSStatus audioCallback(AudioObjectID, const AudioTimeStamp* now, const AudioBufferList* input,
                       const AudioTimeStamp*, AudioBufferList* output, const AudioTimeStamp*, void* user) {
    auto& context = *static_cast<Context*>(user);
    clear(output);
    if (context.formatChanged.load()) return noErr;
    const auto count = context.outputLayout.frames(output, hearlo::PlaybackFeed::maxFrames);
    if (!count || (!context.tone && !context.inputSelection.copyStereo(input, context.input.data(), count))) {
        context.layoutErrors.fetch_add(1, std::memory_order_relaxed);
        return noErr;
    }
    if (context.tone) {
        for (UInt32 i = 0; i < count; ++i) {
            const float sample = 0.01f * std::sin(2.0 * M_PI * 440.0 * context.toneFrame++ / context.sampleRate);
            context.input[i * 2] = context.input[i * 2 + 1] = sample;
        }
    }
    float peak = 0;
    uint64_t nonzero = 0;
    for (UInt32 i = 0; i < count; ++i) {
        const float amplitude = std::max(std::abs(context.input[i * 2]), std::abs(context.input[i * 2 + 1]));
        peak = std::max(peak, amplitude);
        if (amplitude > 1e-6f) ++nonzero;
    }
    const auto hostTime = now && (now->mFlags & kAudioTimeStampHostTimeValid) ? now->mHostTime : 0;
    if (context.formatChanged.load() || !context.playback.exchange(context.input.data(), context.output.data(), count, hostTime)) return noErr;
    if (!context.outputLayout.writeStereo(context.output.data(), output, count)) {
        context.layoutErrors.fetch_add(1, std::memory_order_relaxed);
        return noErr;
    }
    {
        hearlo::EffectSample::Access capture(context.playback.effectSample);
        if (capture.data) capture.data->device(context.output.data(), count, context.frames.load(), hostTime);
    }
    uint64_t nonzeroOutput = 0;
    for (UInt32 i = 0; i < count; ++i) {
        const auto left = context.output[i * 2], right = context.output[i * 2 + 1];
        const auto level = context.outputLayout.channels == 1 ? std::abs(.5f * left + .5f * right)
            : std::max(std::abs(left), std::abs(right));
        if (level > 1e-6f) ++nonzeroOutput;
    }
    if (nonzeroOutput && !context.firstNonzeroOutputHostTime.load(std::memory_order_relaxed))
        context.firstNonzeroOutputHostTime.store(mach_absolute_time(), std::memory_order_relaxed);
    context.lastPeak.store(peak, std::memory_order_relaxed);
    context.nonzeroFrames.fetch_add(nonzero, std::memory_order_relaxed);
    context.nonzeroOutputFrames.fetch_add(nonzeroOutput, std::memory_order_relaxed);
    context.frames.fetch_add(count, std::memory_order_relaxed);
    context.callbacks.fetch_add(1, std::memory_order_relaxed);
    return noErr;
}

OSStatus formatChanged(AudioObjectID, UInt32, const AudioObjectPropertyAddress*, void* user) {
    static_cast<std::atomic<bool>*>(user)->store(true);
    return noErr;
}

class Session {
public:
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    AudioDeviceID device = kAudioObjectUnknown;
    AudioObjectID tap = kAudioObjectUnknown;
    AudioDeviceIOProcID io = nullptr;
    bool aggregate = false;
    bool started = false;
    void watch(AudioObjectID object, AudioObjectPropertySelector selector, std::atomic<bool>* changed,
               bool mayDisappear = false) {
        const auto property = address(selector);
        check(AudioObjectAddPropertyListener(object, &property, formatChanged, changed), "Watch audio format");
        watches.push_back({object, property, changed, mayDisappear});
    }
    ~Session() {
        OSStatus failure = noErr;
        const auto record = [&failure](OSStatus status) { if (failure == noErr) failure = status; };
        if (started) record(AudioDeviceStop(device, io));
        if (io) record(AudioDeviceDestroyIOProcID(device, io));
        for (const auto& watch : watches) {
            const auto status = AudioObjectRemovePropertyListener(watch.object, &watch.property, formatChanged, watch.changed);
            // A selected external device may have vanished before its listeners are removed.
            if (status != kAudioHardwareBadObjectError || !watch.mayDisappear) record(status);
        }
        if (aggregate) record(AudioHardwareDestroyAggregateDevice(device));
        if (@available(macOS 14.2, *)) { if (tap != kAudioObjectUnknown) record(AudioHardwareDestroyProcessTap(tap)); }
        if (failure != noErr) {
            // Never release callback state or start a second route after an unconfirmed teardown.
            emit(@{@"event":@"error", @"message":@"Route teardown failed; terminating without rebuilding", @"status":@(failure)});
            std::_Exit(1);
        }
    }
private:
    struct Watch {
        AudioObjectID object;
        AudioObjectPropertyAddress property;
        std::atomic<bool>* changed;
        bool mayDisappear;
    };
    std::vector<Watch> watches;
};

AudioObjectID processForPID(pid_t pid) {
    auto a = address(kAudioHardwarePropertyTranslatePIDToProcessObject);
    AudioObjectID process = kAudioObjectUnknown;
    UInt32 size = sizeof(process);
    check(AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, sizeof(pid), &pid, &size, &process), "Find audio process");
    if (!process) throw std::runtime_error("Target process has not registered an audio output stream");
    return process;
}

NSDictionary* validateOutputComposition(AudioDeviceID output) {
    validateFloatOutput(output, kAudioObjectPropertyScopeOutput);
    NSDictionary* originalComposition = nil;
    if (get<AudioClassID>(output, kAudioObjectPropertyClass) == kAudioAggregateDeviceClassID) {
        if (channels(output, kAudioObjectPropertyScopeInput) != 0)
            throw std::runtime_error("S0 output composition must not open physical input streams");
        originalComposition = CFBridgingRelease(get<CFDictionaryRef>(output, kAudioAggregateDevicePropertyComposition));
        if (!originalComposition) throw std::runtime_error("Aggregate output has no readable composition");
        NSArray* taps = CFBridgingRelease(get<CFArrayRef>(output, kAudioAggregateDevicePropertyTapList));
        if (!taps || taps.count || [originalComposition[@kAudioAggregateDeviceTapListKey] count])
            throw std::runtime_error("S0 output composition must not include existing audio taps");
        NSArray* subdevices = originalComposition[@kAudioAggregateDeviceSubDeviceListKey];
        if (!subdevices.count) throw std::runtime_error("Aggregate output has no device composition");
        NSMutableArray* copiedUIDs = [NSMutableArray array];
        for (NSDictionary* member in subdevices) {
            NSString* uid = member[@kAudioSubDeviceUIDKey];
            const auto device = deviceForUID(uid);
            if (get<AudioClassID>(device, kAudioObjectPropertyClass) == kAudioAggregateDeviceClassID)
                throw std::runtime_error("S0 output composition cannot contain nested aggregate subdevices");
            if (channels(device, kAudioObjectPropertyScopeInput) != 0)
                throw std::runtime_error("S0 output composition must not open physical input streams");
            [copiedUIDs addObject:uid];
        }
        NSArray* full = CFBridgingRelease(get<CFArrayRef>(output, kAudioAggregateDevicePropertyFullSubDeviceList));
        if (![copiedUIDs isEqualToArray:full]) throw std::runtime_error("Output composition changed while reading its members");
    }
    return originalComposition;
}

NSDictionary* outputReadiness(AudioDeviceID output) {
    validateOutputRoute(output);
    validateOutputComposition(output);
    if (!get<UInt32>(output, kAudioDevicePropertyDeviceIsAlive))
        throw OutputUnavailable("Output device is not alive");
    const auto rate = validateFloatOutput(output, kAudioObjectPropertyScopeOutput);
    const auto quantum = get<UInt32>(output, kAudioDevicePropertyBufferFrameSize);
    hearlo::PlaybackFeed::validateCallback(rate, quantum);
    return @{@"event":@"output_readiness", @"state":@"accepted", @"audio_started":@NO,
             @"output_uid":stringProperty(output, kAudioDevicePropertyDeviceUID),
             @"sample_rate":@(rate), @"output_channels":@(channels(output, kAudioObjectPropertyScopeOutput)),
             @"buffer_frames":@(quantum)};
}

NSDictionary* createAggregate(Session& session, AudioDeviceID output, NSArray* processes) {
    NSDictionary* originalComposition = validateOutputComposition(output);
    const auto outputRate = validateFloatOutput(output, kAudioObjectPropertyScopeOutput);
    hearlo::PlaybackFeed::validateCallback(outputRate, get<UInt32>(output, kAudioDevicePropertyBufferFrameSize));
    NSString* outputUID = stringProperty(output, kAudioDevicePropertyDeviceUID);
    NSMutableDictionary* description = nil;
    if (originalComposition) {
        // Preserve output ordering, clock and drift configuration without nesting the device itself.
        description = [originalComposition mutableCopy];
    } else {
        description = [@{@kAudioAggregateDeviceMainSubDeviceKey:outputUID,
            @kAudioAggregateDeviceSubDeviceListKey:@[@{@kAudioSubDeviceUIDKey:outputUID}]} mutableCopy];
    }
    description[@kAudioAggregateDeviceNameKey] = @"Hearlo S0 Private Route";
    description[@kAudioAggregateDeviceUIDKey] = NSUUID.UUID.UUIDString;
    description[@kAudioAggregateDeviceIsPrivateKey] = @YES;
    if (processes) {
        if (@available(macOS 14.2, *)) {
            auto* tapDescription = [[CATapDescription alloc] initStereoMixdownOfProcesses:processes];
            tapDescription.name = [NSString stringWithFormat:@"Hearlo S0 PID %d", getpid()];
            tapDescription.privateTap = YES;
            tapDescription.exclusive = NO;
            tapDescription.muteBehavior = CATapMutedWhenTapped;
            if (@available(macOS 26.0, *)) tapDescription.processRestoreEnabled = NO;
            check(AudioHardwareCreateProcessTap(tapDescription, &session.tap), "Create selected process tap");
            NSString* uid = stringProperty(session.tap, kAudioTapPropertyUID);
            description[@kAudioAggregateDeviceTapListKey] = @[@{@kAudioSubTapUIDKey:uid,
                @kAudioSubTapDriftCompensationKey:@YES}];
        } else {
            throw std::runtime_error("Process Tap requires macOS 14.2 or later");
        }
    } else {
        deviceForUID(@"com.gravtice.hearlo.audio.monitor");
        NSArray* subdevices = description[@kAudioAggregateDeviceSubDeviceListKey];
        description[@kAudioAggregateDeviceSubDeviceListKey] = [subdevices arrayByAddingObject:
            @{@kAudioSubDeviceUIDKey:@"com.gravtice.hearlo.audio.monitor", @kAudioSubDeviceDriftCompensationKey:@YES}];
    }
    check(AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)description, &session.device), "Create private aggregate");
    session.aggregate = true;
    if (processes) {
        // A new mixdown tap can retain 48kHz even when its aggregate reports 44.1kHz.
        const auto property = address(kAudioDevicePropertyNominalSampleRate);
        const Float64 nominalRate = outputRate;
        check(AudioObjectSetPropertyData(session.device, &property, 0, nullptr, sizeof(nominalRate), &nominalRate),
              "Configure private aggregate sample rate");
    }
    if (get<Float64>(session.device, kAudioDevicePropertyNominalSampleRate) != outputRate)
        throw std::runtime_error("Output sample rate changed while creating the private route");
    return originalComposition;
}

void emitControlStage(const char* stage, uint64_t epoch) {
    emit(@{@"event":@"control_stage", @"stage":@(stage), @"stream_epoch":@(epoch)});
}

NSArray* currentAppProcesses(AppProcessSelection& candidates) {
    NSMutableArray* selected = [NSMutableArray array];
    for (auto member = candidates.begin(); member != candidates.end();) {
        const pid_t pid = [member->details[@"pid"] intValue];
        const AudioObjectID object = [member->details[@"id"] unsignedIntValue];
        bool valid = member->lifetime && member->lifetime->unchanged();
        if (valid) {
            auto property = address(kAudioProcessPropertyPID);
            pid_t currentPID = 0;
            UInt32 size = sizeof(currentPID);
            const auto status = AudioObjectGetPropertyData(object, &property, 0, nullptr, &size, &currentPID);
            if (status != kAudioHardwareBadObjectError) check(status, "Revalidate selected process PID");
            valid = status == noErr && currentPID == pid;
        }
        if (valid) {
            auto property = address(kAudioHardwarePropertyTranslatePIDToProcessObject);
            AudioObjectID current = kAudioObjectUnknown;
            UInt32 size = sizeof(current);
            const auto status = AudioObjectGetPropertyData(kAudioObjectSystemObject, &property, sizeof(pid), &pid,
                                                          &size, &current);
            if (status != kAudioHardwareBadObjectError) check(status, "Revalidate selected audio object");
            valid = status == noErr && current == object && member->lifetime->unchanged();
        }
        if (valid) { [selected addObject:member->details]; ++member; }
        else member = candidates.erase(member);
    }
    return selected;
}

void updateAppTap(AudioObjectID tap, NSBundle* app, NSArray** previous, uint64_t epoch,
                  AppProcessSelection& candidates) {
    emitControlStage("app_discovery", epoch);
    NSArray* selected = currentAppProcesses(candidates);
    NSArray* ids = [selected valueForKey:@"id"];
    if (*previous && [[NSSet setWithArray:*previous] isEqualToSet:[NSSet setWithArray:ids]]) {
        emitControlStage("idle", epoch);
        return;
    }
    emitControlStage("tap_update", epoch);
    if (@available(macOS 14.2, *)) {
        CATapDescription* description = CFBridgingRelease(get<CFTypeRef>(tap, kAudioTapPropertyDescription));
        NSString* uuid = description.UUID.UUIDString;
        description.processes = ids;
        description.exclusive = NO;
        description.privateTap = YES;
        description.muteBehavior = CATapMutedWhenTapped;
        if (@available(macOS 26.0, *)) {
            description.bundleIDs = @[];
            description.processRestoreEnabled = NO;
        }
        auto property = address(kAudioTapPropertyDescription);
        CFTypeRef value = (__bridge CFTypeRef)description;
        check(AudioObjectSetPropertyData(tap, &property, 0, nullptr, sizeof(value), &value), "Update app tap processes");
        CATapDescription* observed = CFBridgingRelease(get<CFTypeRef>(tap, kAudioTapPropertyDescription));
        if (observed.processes.count != ids.count ||
            ![[NSSet setWithArray:observed.processes] isEqualToSet:[NSSet setWithArray:ids]] ||
            ![observed.UUID.UUIDString isEqualToString:uuid] || observed.isExclusive || !observed.isPrivate ||
            observed.isMono || !observed.isMixdown || observed.muteBehavior != CATapMutedWhenTapped)
            throw std::runtime_error("App tap process readback mismatch");
        if (@available(macOS 26.0, *)) {
            if (observed.isProcessRestoreEnabled) throw std::runtime_error("App tap process restore unexpectedly enabled");
        }
        *previous = ids;
        emit(@{@"event":@"app_sources_changed", @"app_path":app.bundlePath, @"stream_epoch":@(epoch),
               @"tap_id":@(tap), @"tap_uuid":uuid, @"processes":selected,
               @"waiting_for_source":@(ids.count == 0), @"host_time":@(mach_absolute_time())});
        emitControlStage("idle", epoch);
    } else {
        throw std::runtime_error("Process Tap requires macOS 14.2 or later");
    }
}

struct SegmentResult { const char* reason = nullptr; uint64_t detectedAt = 0; };

SegmentResult runSegment(const std::string& mode, NSString* uid, double seconds, pid_t pid, UInt32 delay,
                        double metricsMilliseconds, bool analysisEnabled, UInt32 analysisStallMilliseconds,
                        UInt32 playbackStallMilliseconds, uint64_t epoch, UInt32 rebuildAfterMilliseconds,
                        uint64_t recoveryStartedAt, std::chrono::steady_clock::time_point end, bool workgroup,
                        hearlo::ProcessExitWatch* targetProcess, NSBundle* app, std::optional<float> threshold,
                        hearlo::ProcessingControl& control, hearlo::ProcessingControlInput* controlInput,
                        hearlo::ProcessExitWatch* ownerProcess, hearlo::ControlHeartbeat* heartbeat,
                        AppDiscovery& discovery) {
    std::atomic<bool> sourcesChanged{false};
    NSArray* selectedProcesses = nil;
    AppProcessSelection candidates;
    NSDictionary<NSNumber*, NSNumber*>* bindings = nil;
    AppSourceObservation source;
    SourceProgress sourceProgress;
    bool membershipBacklogged = false;
    std::unique_ptr<Context> context;
    Session session;
    std::vector<AudioDeviceID> outputAggregates;
    NSDictionary* outputComposition = nil;
    std::vector<UInt32> physicalInputs;
    const auto output = uid ? deviceForUID(uid) : get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice);
    if (!output || !get<UInt32>(output, kAudioDevicePropertyDeviceIsAlive))
        throw OutputUnavailable("Selected output is no longer available");
    if (mode == "tone") {
        if (channels(output, kAudioObjectPropertyScopeInput) != 0)
            throw std::runtime_error("Tone generator requires an output-only device");
        session.device = output;
    } else {
        outputAggregates = validateOutputRoute(output);
        physicalInputs = inputStreamChannels(output);
        if (mode == "tap" && pid == getpid()) throw std::runtime_error("Cannot tap the forwarding process itself");
        NSArray* processes = mode == "tap" ? (app ? @[] : @[@(processForPID(pid))]) : nil;
        outputComposition = createAggregate(session, output, processes);
        if (app) {
            session.watch(kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList, &sourcesChanged);
        }
    }
    const auto rate = validateFloatOutput(session.device, kAudioObjectPropertyScopeOutput);
    const auto inputSelection = mode == "tone" ? hearlo::InputStreamSelection{} : selectSourceInput(session.device, physicalInputs);
    const auto quantum = get<UInt32>(session.device, kAudioDevicePropertyBufferFrameSize);
    const auto delayFrames = mode == "tone" ? 0 : delay;
    context = std::make_unique<Context>(rate, quantum, delayFrames, analysisEnabled, analysisStallMilliseconds, playbackStallMilliseconds, epoch, workgroup, threshold, control);
    hearlo::EffectSampleSession effectSample(context->playback.effectSample);
    context->tone = mode == "tone";
    context->inputSelection = inputSelection;
    context->outputLayout.channels = channels(session.device, kAudioObjectPropertyScopeOutput);
    const auto workerDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!context->worker.statistics().ready && std::chrono::steady_clock::now() < workerDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto workerState = context->worker.statistics();
    if (!workerState.ready || workerState.schedulingStatus != KERN_SUCCESS || workerState.workgroupStatus)
        throw std::runtime_error("Playback worker could not establish real-time scheduling/workgroup: " +
                                 std::to_string(workerState.schedulingStatus) + "/" + std::to_string(workerState.workgroupStatus));
    session.watch(session.device, kAudioDevicePropertyNominalSampleRate, &context->formatChanged);
    session.watch(session.device, kAudioDevicePropertyBufferFrameSize, &context->formatChanged);
    session.watch(output, kAudioDevicePropertyDeviceIsAlive, &context->formatChanged, true);
    for (const auto aggregate : outputAggregates) {
        session.watch(aggregate, kAudioAggregateDevicePropertyFullSubDeviceList, &context->formatChanged, true);
        session.watch(aggregate, kAudioAggregateDevicePropertyComposition, &context->formatChanged, true);
    }
    for (const auto scope : {kAudioObjectPropertyScopeInput, kAudioObjectPropertyScopeOutput})
        for (const auto stream : list<AudioStreamID>(session.device, kAudioDevicePropertyStreams, scope))
            session.watch(stream, kAudioStreamPropertyVirtualFormat, &context->formatChanged);
    if (!get<UInt32>(output, kAudioDevicePropertyDeviceIsAlive))
        throw OutputUnavailable("Selected output is no longer available");
    if (mode != "tone" && (validateOutputRoute(output) != outputAggregates || context->formatChanged.load() ||
        (outputComposition && ![outputComposition isEqualToDictionary:
            CFBridgingRelease(get<CFDictionaryRef>(output, kAudioAggregateDevicePropertyComposition))])))
        throw std::runtime_error("Output route changed during setup");
    check(AudioDeviceCreateIOProcID(session.device, audioCallback, context.get(), &session.io), "Create audio callback");
    if (mode != "tone") configureSourceInput(session.device, session.io, inputSelection);
    AppSourcePoll sourcePoll(SourceClock::now());
    auto nextDiscovery = SourceClock::now();
    if (app) {
        sourcesChanged.store(false);
        updateAppTap(session.tap, app, &selectedProcesses, epoch, candidates);
        if (requestAppDiscovery(app, discovery)) nextDiscovery = SourceClock::now() + std::chrono::milliseconds(250);
    }
    if (targetProcess && targetProcess->exited())
        throw std::runtime_error("Target process exited during route setup");
    if (metricsMilliseconds > 0)
        emit(@{@"event":@"route_prepared", @"mode":@(mode.c_str()), @"pid":@(getpid()), @"stream_epoch":@(epoch)});
    if (heartbeat) heartbeat->arm();
    check(AudioDeviceStart(session.device, session.io), "Start audio I/O");
    session.started = true;
    emit(@{@"event":@"started", @"mode":@(mode.c_str()), @"pid":@(getpid()),
           @"stream_epoch":@(epoch),
           @"delay_frames":@(delayFrames), @"dsp_sample_rate":@48000, @"device_sample_rate":@(rate),
           @"callback_frames":@(quantum), @"queue_prefill_ms":@(1000.0 * quantum / rate),
           @"source_input_streams":@(inputSelection.count - inputSelection.first),
           @"disabled_physical_input_streams":@(inputSelection.first),
           @"conversion_group_delay_ms":@(rate == 48000 ? 0 : 1000.0 * 96 / rate + 2),
           @"model":threshold ? ([app.infoDictionary[@"HearloModelKind"] isEqual:@"mfa-linear"] ?
                @"mfa-linear-trial" : @"acoustic-en-experimental") : @"none", @"duration_seconds":@(seconds),
           @"acoustic_threshold":threshold ? @(*threshold) : NSNull.null, @"model_quality_passed":@NO,
           @"worker_realtime_scheduling":@YES, @"workgroup_enabled":@(workgroup),
           @"playback_stall_ms":@(playbackStallMilliseconds),
           @"analysis_enabled":@(analysisEnabled), @"analysis_stall_ms":@(analysisStallMilliseconds)});
    const auto startedAt = std::chrono::steady_clock::now();
    SegmentResult result;
    std::optional<std::chrono::steady_clock::time_point> sourceDrainUntil;
    uint64_t sourceExitObservedAt = 0;
    bool sourceDrainCompleted = false;
    // Drain the decision buffer, queued output and one in-flight input callback.
    const double sourceDrainSeconds = targetProcess ? delayFrames / 48000.0 + 2.0 * quantum / rate +
        (rate == 48000 ? 0 : 96.0 / rate + .002) : 0;
    bool rebuildInjected = false;
    auto nextMetrics = [NSDate dateWithTimeIntervalSinceNow:(app ? 0 : metricsMilliseconds / 1000)];
    auto sampleSnapshot = [&] { return @{@"playback":context->playbackSnapshot(),
        @"analysis":context->analysis ? context->analysis->snapshot() : @{@"enabled":@NO}}; };
    auto emitSample = [&] { if (effectSample.present()) emit(@{@"event":@"effect_sample",@"sample":effectSample.snapshot()}); };
    while (!interrupted && std::chrono::steady_clock::now() < end) {
        @autoreleasepool {
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
            if (interrupted) break;
            if (ownerProcess && ownerProcess->exited()) {
                interrupted = 1;
                result = {"owner_process_exited", mach_absolute_time()};
                break;
            }
            if (controlInput) controlInput->poll([&](hearlo::ProcessingCommand command) {
                if (command == hearlo::ProcessingCommand::sample) {
                    effectSample.start(rate,context->outputLayout.channels,@{
                        @"stream_epoch":@(epoch),@"callback_frames":@(quantum),@"source_buffer_frames":@(delayFrames),
                        @"app_build":NSBundle.mainBundle.infoDictionary[@"CFBundleVersion"] ?: @"unknown",
                        @"selected_app_bundle_id":app.bundleIdentifier ?: @"",
                        @"initial_control":@(control.value()),@"light_threshold":threshold ? @(*threshold) : NSNull.null,
                        @"control_encoding_version":@2,@"control_encoding":@"revision=value>>4, enabled=value&1, strong=value&2, qwen=value&4, mute=value&8",
                        @"attack_ms":@15,@"mute_attack_ms":@3,@"qwen_confirmation_policy":@"original-entry-dual-continuation-v1",
                        @"qwen_action_heads":@2,@"playback_schedule":@"analyze-then-half-period-render-v1",
                        @"release_policy":@{@"id":@"short-mute-and-qwen-strong-v2",
                            @"default_frames48":@(hearlo::processingReleaseFrames(false,hearlo::processingGain(hearlo::ProcessingStrength::gentle))),
                            @"qwen_strong_frames48":@(hearlo::processingReleaseFrames(true,hearlo::processingGain(hearlo::ProcessingStrength::strong))),
                            @"mute_frames48":@(hearlo::processingReleaseFrames(true,0)),
                            @"scope":@"Effective attack_frames48 and release_frames48 are recorded with each playback decision"},
                        @"gentle_db":@(-9),@"strong_db":@(-18),@"mute_gain":@0,@"mute_timing":@"3ms in-interval amplitude edges to zero; duration preserved",
                        @"beginning":sampleSnapshot()});
                    emitSample();return;
                }
                if (command == hearlo::ProcessingCommand::mark) {
                    effectSample.mark(context->playback.statistics().normalizedFrames);emitSample();return;
                }
                if (command == hearlo::ProcessingCommand::finish) {
                    effectSample.finish(@"user_stopped",sampleSnapshot());emitSample();return;
                }
                if (command == hearlo::ProcessingCommand::disconnected)
                    effectSample.finish(@"controller_disconnected",sampleSnapshot());
                if (command == hearlo::ProcessingCommand::gentle || command == hearlo::ProcessingCommand::strong || command == hearlo::ProcessingCommand::mute)
                    control.request(true, command == hearlo::ProcessingCommand::mute ? hearlo::ProcessingStrength::mute : command == hearlo::ProcessingCommand::gentle ?
                        hearlo::ProcessingStrength::gentle : hearlo::ProcessingStrength::strong);
                else if (command == hearlo::ProcessingCommand::light || command == hearlo::ProcessingCommand::qwen)
                    control.requestModel(command == hearlo::ProcessingCommand::qwen);
                else control.request(command == hearlo::ProcessingCommand::resume);
                const auto request = control.value();
                effectSample.control(request,context->playback.statistics().normalizedFrames);
                if (context->analysis) context->analysis->wake();
                emit(@{@"event":@"processing_requested", @"stream_epoch":@(epoch),
                       @"enabled":@(hearlo::ProcessingControl::enabled(request)),
                       @"strength":@(hearlo::strengthName(hearlo::ProcessingControl::strength(request))),
                       @"control_revision":@(hearlo::ProcessingControl::revision(request)),
                       @"controller_disconnected":@(command == hearlo::ProcessingCommand::disconnected)});
            });
            effectSample.poll(effectSample.active() ? sampleSnapshot() : nil);
            if (targetProcess && targetProcess->exited()) {
                const auto now = std::chrono::steady_clock::now();
                if (!sourceDrainUntil) {
                    sourceExitObservedAt = mach_absolute_time();
                    sourceDrainUntil = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(sourceDrainSeconds));
                }
                if (now >= *sourceDrainUntil) {
                    sourceDrainCompleted = true;
                    result = {"target_process_exited", sourceExitObservedAt};
                    break;
                }
            }
            if (rebuildAfterMilliseconds && std::chrono::steady_clock::now() - startedAt >= std::chrono::milliseconds(rebuildAfterMilliseconds)) {
                rebuildInjected = true;
                context->formatChanged.store(true);
            }
            if (context->formatChanged.load() || context->worker.statistics().workgroupStatus ||
                context->playback.statistics().fault != hearlo::PlaybackFault::none ||
                context->layoutErrors.load()) {
                result = {rebuildInjected ? "injected_rebuild" : context->formatChanged.load() ? "format_change" :
                          context->layoutErrors.load() ? "layout_change" : context->worker.statistics().workgroupStatus ?
                          "workgroup_error" : "playback_deadline", mach_absolute_time()};
                break;
            }
            if (app) {
                const auto now = SourceClock::now();
                const bool changed = sourcesChanged.exchange(false);
                const bool invalid = std::any_of(candidates.begin(), candidates.end(), [](const auto& member) {
                    return !member.lifetime->unchanged();
                });
                if (changed || invalid) {
                    discovery.invalidate();
                    source = {};
                    bindings = nil;
                    nextDiscovery = now;
                }
                auto completed = discovery.membership.take();
                if (changed || invalid) {
                    membershipBacklogged = !requestAppDiscovery(app, discovery);
                    if (!membershipBacklogged) nextDiscovery = now + std::chrono::milliseconds(250);
                }
                if (completed) {
                    membershipBacklogged = false;
                    if (completed->error) std::rethrow_exception(completed->error);
                    candidates = std::move(completed->value->candidates);
                }
                // Only selected bindings and Tap writes stay on this thread; full discovery owns no route state.
                const auto candidateCount = candidates.size();
                if (completed || changed || invalid)
                    updateAppTap(session.tap, app, &selectedProcesses, epoch, candidates);
                if (completed && candidates.size() != candidateCount) {
                    discovery.invalidate();
                    source = {};
                    bindings = nil;
                    nextDiscovery = now;
                } else if (completed) {
                    NSMutableDictionary<NSNumber*, NSNumber*>* verified = completed->value->complete
                        ? [NSMutableDictionary dictionary] : nil;
                    for (const auto& member : candidates)
                        verified[member.details[@"id"]] = member.details[@"pid"];
                    if (bindings != verified && ![bindings isEqual:verified]) {
                        discovery.output.invalidate();
                        bindings = [verified copy];
                        source = {};
                    }
                    source.update(completed->value->source);
                }
                if (auto checked = discovery.output.take()) {
                    if (checked->error) std::rethrow_exception(checked->error);
                    source.update(*checked->value);
                }
                if (now >= nextDiscovery && requestAppDiscovery(app, discovery))
                    nextDiscovery = now + std::chrono::milliseconds(250);
                const bool recheck = sourcePoll.recheckDue(now, context->frames.load(),
                                                           source.idle(hearlo::continuousMicroseconds()));
                // Known membership can be checked without waiting for a scan of every application.
                if (recheck && bindings.count && !sourcesChanged.load() &&
                    discovery.output.request([bindings](const std::atomic_bool& cancelled) {
                        return selectedOutputActivity(bindings, &cancelled);
                    }))
                    sourcePoll.nextRecheck = now + std::chrono::milliseconds(100);
            }
            const auto observedSource = sourcesChanged.load() ? AppSourceObservation{} : source;
            const bool report = sourceProgress.shouldReport(observedSource, hearlo::continuousMicroseconds(),
                                                           nextMetrics.timeIntervalSinceNow <= 0);
            if (metricsMilliseconds > 0 && report) {
                emit(@{@"event":@"progress", @"mode":@(mode.c_str()), @"callbacks":@(context->callbacks.load()),
                       @"source_activity":sourceActivity(observedSource.activity, observedSource.observedAtUs),
                       @"source_membership_backlogged":@(membershipBacklogged),
                       @"source_input_streams":@(inputSelection.count - inputSelection.first),
                       @"disabled_physical_input_streams":@(inputSelection.first),
                       @"target_exited":@(sourceDrainUntil.has_value()),
                       @"stream_epoch":@(epoch),
                       @"frames":@(context->frames.load()), @"nonzero_input_frames":@(context->nonzeroFrames.load()),
                       @"nonzero_output_frames":@(context->nonzeroOutputFrames.load()),
                       @"layout_errors":@(context->layoutErrors.load()),
                       @"resources":hearlo::processResourcesJSON(), @"playback":context->playbackSnapshot(),
                       @"analysis":context->analysis ? context->analysis->snapshot() : @{@"enabled":@NO}});
                nextMetrics = [NSDate dateWithTimeIntervalSinceNow:metricsMilliseconds / 1000];
                emitSample();
            }
        }
    }
    check(AudioDeviceStop(session.device, session.io), "Stop audio I/O");
    session.started = false;
    context->stopWorker();
    effectSample.finish(result.reason ? @(result.reason) : @"route_stopped",sampleSnapshot());
    effectSample.wait();emitSample();
    const auto firstOutput = context->firstNonzeroOutputHostTime.load();
    mach_timebase_info_data_t timebase{};
    mach_timebase_info(&timebase);
    const double recoveryMilliseconds = recoveryStartedAt && firstOutput >= recoveryStartedAt
        ? static_cast<double>(firstOutput - recoveryStartedAt) * timebase.numer / timebase.denom / 1e6 : -1;
    emit(@{@"event":@"finished", @"mode":@(mode.c_str()), @"callbacks":@(context->callbacks.load()),
        @"source_input_streams":@(inputSelection.count - inputSelection.first),
        @"disabled_physical_input_streams":@(inputSelection.first),
        @"target_exited":@(sourceDrainUntil.has_value()), @"source_exit_observed_host_time":@(sourceExitObservedAt),
        @"source_drain_ms":@(sourceDrainSeconds * 1000),
        @"source_drain_completed":@(sourceDrainCompleted),
        @"stop_reason":result.reason ? @(result.reason) : @"completed",
        @"stream_epoch":@(epoch), @"rebuild_injected":@(rebuildInjected),
        @"first_nonzero_output_host_time":@(firstOutput), @"callback_recovery_ms":@(recoveryMilliseconds),
        @"frames":@(context->frames.load()), @"nonzero_input_frames":@(context->nonzeroFrames.load()),
        @"nonzero_output_frames":@(context->nonzeroOutputFrames.load()),
        @"layout_errors":@(context->layoutErrors.load()), @"last_input_peak":@(context->lastPeak.load()),
        @"resources":hearlo::processResourcesJSON(),
        @"playback":context->playbackSnapshot(), @"format_changed":@(context->formatChanged.load()),
        @"playback_stall_injected":@(context->worker.statistics().stallInjected),
        @"analysis":context->analysis ? context->analysis->snapshot() : @{@"enabled":@NO},
        @"measured_end_to_end_latency":@NO, @"recorded_audio":@([effectSample.snapshot()[@"frames"] unsignedLongLongValue]>0)});
    if (result.reason) return result;
    const bool stoppedWhileIdle = validateCallbackStream(context->callbacks.load(), context->layoutErrors.load(),
                                                        interrupted, sourceProgress.confirmedIdle);
    if (context->formatChanged.load() || context->worker.statistics().workgroupStatus ||
        context->playback.statistics().fault != hearlo::PlaybackFault::none)
        throw std::runtime_error("Playback deadline or format changed; stopping route");
    if (!context->tone && !app && !context->nonzeroFrames.load())
        throw std::runtime_error("No nonzero source samples observed; permissions and active source need verification");
    if (!stoppedWhileIdle && context->analysis && !context->analysis->valid())
        throw std::runtime_error("Analysis did not produce valid mapped samples");
    return {};
}

// A recovery worker observes the selected app before opening a Tap or output device.
bool waitForSelectedPlayback(NSBundle* app, SourceClock::time_point end, hearlo::ProcessExitWatch& owner,
                             hearlo::ControlHeartbeat& heartbeat, hearlo::ProcessingControlInput& input,
                             hearlo::ProcessingControl& control, AppDiscovery& discovery) {
    heartbeat.arm();
    SourceClock::time_point nextScan{}, nextReport{};
    std::optional<SourceClock::time_point> scanStarted;
    AppSourceObservation source;
    while (!interrupted && !owner.exited() && SourceClock::now() < end) {
        @autoreleasepool {
            input.poll([&](hearlo::ProcessingCommand command) {
                // While waiting, the Bridge only sends pings and a safety pause if the UI lease ends.
                if (command == hearlo::ProcessingCommand::pause || command == hearlo::ProcessingCommand::disconnected)
                    control.request(false);
            });
            if (auto completed = discovery.membership.take()) {
                scanStarted.reset();
                if (completed->error) std::rethrow_exception(completed->error);
                source = completed->value->source;
            }
            if (interrupted || owner.exited()) return false;
            const auto now = SourceClock::now();
            const bool fresh = source.fresh(hearlo::continuousMicroseconds());
            const bool playing = fresh && [source.activity[@"state"] isEqual:@"playing"];
            if (!playing && !scanStarted && now >= nextScan && requestAppDiscovery(app, discovery)) {
                scanStarted = now;
                nextScan = now + std::chrono::milliseconds(250);
            }
            if (playing || now >= nextReport) {
                const auto pendingMs = scanStarted ? std::chrono::duration_cast<std::chrono::milliseconds>(now - *scanStarted).count() : 0;
                emit(@{@"event":@"source_observed", @"stream_epoch":@1, @"source_scan_pending_ms":@(pendingMs),
                       @"source_activity":sourceActivity(fresh ? source.activity : nil, source.observedAtUs)});
                if (playing) return true;
                nextReport = now + std::chrono::milliseconds(100);
            }
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
            std::this_thread::sleep_until(now + std::chrono::milliseconds(50));
        }
    }
    return false;
}

void run(const std::string& mode, NSString* uid, double seconds, pid_t pid, UInt32 delay, double metricsMilliseconds,
         bool analysisEnabled, UInt32 analysisStallMilliseconds, UInt32 playbackStallMilliseconds,
         UInt32 rebuilds, UInt32 rebuildAfterMilliseconds, bool workgroup, NSBundle* app, std::optional<float> threshold,
         bool controlStdin, bool initiallyEnabled, pid_t ownerPID, bool controlHeartbeat,
         hearlo::ProcessingStrength strength, bool qwen, bool waitForSource) {
    hearlo::ProcessingControl control(initiallyEnabled, strength, qwen);
    std::unique_ptr<hearlo::ControlHeartbeat> heartbeat;
    if (controlHeartbeat) heartbeat = std::make_unique<hearlo::ControlHeartbeat>();
    std::unique_ptr<hearlo::ProcessingControlInput> controlInput;
    if (controlStdin) controlInput = std::make_unique<hearlo::ProcessingControlInput>(STDIN_FILENO, heartbeat.get());
    const auto end = seconds == 0 ? std::chrono::steady_clock::time_point::max() : std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
    std::optional<hearlo::ProcessExitWatch> targetProcess;
    if (mode == "tap" && !app) targetProcess.emplace(pid);
    std::optional<hearlo::ProcessExitWatch> ownerProcess;
    if (ownerPID) ownerProcess.emplace(ownerPID);
    uint64_t recoveryStartedAt = 0;
    AppDiscovery discovery;
    if (waitForSource && !waitForSelectedPlayback(app, end, *ownerProcess, *heartbeat, *controlInput, control, discovery)) return;
    const AudioActivity activity;
    for (uint64_t epoch = 1; ; ++epoch) {
        if (epoch > 1) discovery.invalidate();
        const double remaining = std::chrono::duration<double>(end - std::chrono::steady_clock::now()).count();
        if (interrupted) return;
        if (ownerProcess && ownerProcess->exited()) return;
        if (remaining <= 0) {
            if (recoveryStartedAt) throw std::runtime_error("Probe deadline expired before route recovery");
            return;
        }
        if (targetProcess && targetProcess->exited()) throw std::runtime_error("Target process exited; route stopped");
        const auto result = runSegment(mode, uid, remaining, pid, delay, metricsMilliseconds, analysisEnabled,
            epoch == 1 ? analysisStallMilliseconds : 0, epoch == 1 ? playbackStallMilliseconds : 0,
            epoch, epoch == 1 ? rebuildAfterMilliseconds : 0, recoveryStartedAt, end, workgroup,
            targetProcess ? &*targetProcess : nullptr, app, threshold, control, controlInput.get(),
            ownerProcess ? &*ownerProcess : nullptr, heartbeat.get(), discovery);
        if (targetProcess && targetProcess->exited()) throw std::runtime_error("Target process exited; route stopped");
        if (!result.reason || interrupted) return;
        if (epoch > rebuilds) throw std::runtime_error("Playback deadline or format changed; route rebuild limit reached");
        recoveryStartedAt = result.detectedAt;
        // runSegment has destroyed its Session and Context before control reaches this point.
        emit(@{@"event":@"route_rebuild", @"reason":@(result.reason), @"previous_stream_epoch":@(epoch),
               @"next_stream_epoch":@(epoch + 1), @"old_route_released":@YES});
    }
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::signal(SIGINT, handleSignal);
        std::signal(SIGTERM, handleSignal);
        try {
            if (argc < 2) throw std::runtime_error("Usage: HearloAudioProbe devices|driver-status|processes|output-check [--output UID]|output-ready|output-fallback|output-restore --output UID|driver-rate --sample-rate 44100|48000; tone|bridge|tap [--output UID] [--seconds N] [--pid PID | --app PATH] [--delay-ms N] [--metrics-ms N] [--analysis 0|1] [--acoustic-threshold P] [--control-stdin 0|1] [--control-heartbeat 0|1] [--processing-enabled 0|1] [--processing-strength gentle|strong|mute] [--owner-pid PID] [--route-lock PATH] [--workgroup 0|1] [--analysis-stall-ms N] [--playback-stall-ms N] [--rebuilds N] [--rebuild-after-ms N]");
            const std::string mode = argv[1];
            if (mode == "devices") { showDevices(); return 0; }
            if (mode == "driver-status") return showDriverStatus();
            if (mode == "output-ready" || mode == "output-fallback" || mode == "output-restore") {
                if (argc != 4 || std::string(argv[2]) != "--output")
                    throw std::runtime_error("Usage: output-ready|output-fallback|output-restore --output UID");
                NSString* uid = @(argv[3]);
                if (mode == "output-ready") { emit(outputReadiness(deviceForUID(uid))); return 0; }
                const auto original = objectForIdentifier(kAudioHardwarePropertyTranslateUIDToDevice, uid);
                if (original && get<UInt32>(original, kAudioDevicePropertyDeviceIsAlive)) {
                    if (mode == "output-fallback")
                        throw std::runtime_error("Original output is still available; automatic fallback refused");
                    NSMutableDictionary* result = [outputReadiness(original) mutableCopy];
                    result[@"event"] = @"output_restore";
                    result[@"preferred_output_uid"] = uid;
                    result[@"used_fallback"] = @NO;
                    emit(result);
                    return 0;
                }
                const auto output = get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice);
                if (!output || output == original) throw std::runtime_error("No different default output is available");
                const auto transport = get<UInt32>(output, kAudioDevicePropertyTransportType);
                if (transport == kAudioDeviceTransportTypeVirtual || transport == kAudioDeviceTransportTypeAggregate)
                    throw std::runtime_error("Automatic fallback requires a physical default output");
                NSMutableDictionary* result = [outputReadiness(output) mutableCopy];
                result[@"event"] = mode == "output-restore" ? @"output_restore" : @"output_fallback";
                result[@"unavailable_uid"] = uid;
                if (mode == "output-restore") {
                    result[@"preferred_output_uid"] = uid;
                    result[@"used_fallback"] = @YES;
                }
                emit(result);
                return 0;
            }
            if (mode == "output-check") {
                if (argc != 2 && (argc != 4 || std::string(argv[2]) != "--output"))
                    throw std::runtime_error("Usage: output-check [--output UID]");
                const auto output = argc == 4 ? deviceForUID(@(argv[3])) :
                    get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice);
                const auto aggregates = validateOutputRoute(output);
                emit(@{@"event":@"output_route_check", @"state":@"accepted", @"audio_started":@NO,
                       @"scope":@"Hearlo self-loop exclusion only", @"aggregate_count":@(aggregates.size()),
                       @"output_uid":stringProperty(output, kAudioDevicePropertyDeviceUID)});
                return 0;
            }
            if (mode == "driver-rate") {
                if (argc != 4 || std::string(argv[2]) != "--sample-rate" ||
                    (std::string(argv[3]) != "44100" && std::string(argv[3]) != "48000"))
                    throw std::runtime_error("Usage: driver-rate --sample-rate 44100|48000 (both Hearlo devices must be idle)");
                return configureDriverRate(std::string(argv[3]) == "44100" ? 44100 : 48000);
            }
            if (mode == "processes") {
                if (argc != 2 && (argc != 4 || std::string(argv[2]) != "--app"))
                    throw std::runtime_error("Usage: processes [--app /path/to/Application.app]");
                showProcesses(argc == 4 ? @(argv[3]) : nil);
                return 0;
            }
            if (mode != "tone" && mode != "bridge" && mode != "tap") throw std::runtime_error("Unknown probe mode");
            NSString* uid = nil;
            NSString* appPath = nil;
            NSString* routeLockPath = nil;
            double seconds = 5;
            pid_t pid = 0;
            bool pidSpecified = false;
            double delay = 100;
            double metricsMilliseconds = 0;
            bool analysisEnabled = false, workgroup = true;
            bool controlStdin = false, controlHeartbeat = false;
            bool waitForSource = false;
            bool initiallyEnabled = true, initialEnabledSpecified = false;
            auto strength = hearlo::ProcessingStrength::strong;
            bool qwen = false;
            double ownerPID = 0;
            std::optional<float> acousticThreshold;
            double analysisStallMilliseconds = 0;
            double playbackStallMilliseconds = 0;
            double rebuilds = 0, rebuildAfterMilliseconds = 0;
            for (int i = 2; i < argc; i += 2) {
                if (i + 1 >= argc) throw std::runtime_error("Missing option value");
                const std::string key = argv[i];
                if (key == "--output") uid = @(argv[i + 1]);
                else if (key == "--seconds") seconds = std::stod(argv[i + 1]);
                else if (key == "--pid") { pid = static_cast<pid_t>(std::stol(argv[i + 1])); pidSpecified = true; }
                else if (key == "--app") appPath = @(argv[i + 1]);
                else if (key == "--route-lock") routeLockPath = @(argv[i + 1]);
                else if (key == "--delay-ms") delay = std::stod(argv[i + 1]);
                else if (key == "--metrics-ms") metricsMilliseconds = std::stod(argv[i + 1]);
                else if (key == "--analysis") {
                    const std::string value = argv[i + 1];
                    if (value != "0" && value != "1") throw std::runtime_error("--analysis must be 0 or 1");
                    analysisEnabled = value == "1";
                }
                else if (key == "--workgroup") {
                    const std::string value = argv[i + 1];
                    if (value != "0" && value != "1") throw std::runtime_error("--workgroup must be 0 or 1");
                    workgroup = value == "1";
                }
                else if (key == "--analysis-stall-ms") analysisStallMilliseconds = std::stod(argv[i + 1]);
                else if (key == "--acoustic-threshold") acousticThreshold = static_cast<float>(numericOption(argv[i + 1]));
                else if (key == "--detector-model") {
                    const std::string value = argv[i+1];
                    if (value != "light" && value != "qwen-metal") throw std::runtime_error("Unknown detector model");
                    qwen = value == "qwen-metal";
                }
                else if (key == "--processing-strength") {
                    const std::string value = argv[i + 1];
                    if (value != "gentle" && value != "strong" && value != "mute") throw std::runtime_error("--processing-strength must be gentle, strong or mute");
                    strength = value == "mute" ? hearlo::ProcessingStrength::mute : value == "gentle" ? hearlo::ProcessingStrength::gentle : hearlo::ProcessingStrength::strong;
                }
                else if (key == "--control-stdin") {
                    const std::string value = argv[i + 1];
                    if (value != "0" && value != "1") throw std::runtime_error("--control-stdin must be 0 or 1");
                    controlStdin = value == "1";
                }
                else if (key == "--control-heartbeat") {
                    const std::string value = argv[i + 1];
                    if (value != "0" && value != "1") throw std::runtime_error("--control-heartbeat must be 0 or 1");
                    controlHeartbeat = value == "1";
                }
                else if (key == "--wait-for-source") {
                    const std::string value = argv[i + 1];
                    if (value != "1") throw std::runtime_error("--wait-for-source must be 1");
                    waitForSource = true;
                }
                else if (key == "--processing-enabled") {
                    const std::string value = argv[i + 1];
                    if (value != "0" && value != "1") throw std::runtime_error("--processing-enabled must be 0 or 1");
                    initiallyEnabled = value == "1";
                    initialEnabledSpecified = true;
                }
                else if (key == "--owner-pid") ownerPID = numericOption(argv[i + 1]);
                else if (key == "--playback-stall-ms") playbackStallMilliseconds = std::stod(argv[i + 1]);
                else if (key == "--rebuilds") rebuilds = numericOption(argv[i + 1]);
                else if (key == "--rebuild-after-ms") rebuildAfterMilliseconds = numericOption(argv[i + 1]);
                else throw std::runtime_error("Unknown option: " + key);
            }
            if (acousticThreshold) {
#ifdef HEARLO_WITH_DETECTOR
                if (!std::isfinite(*acousticThreshold) || *acousticThreshold <= 0 || *acousticThreshold > 1 || mode == "tone" || delay != 100)
                    throw std::runtime_error("Experimental acoustic detection requires tap/bridge, 100ms delay and a threshold in (0,1]");
                analysisEnabled = true;
#else
                throw std::runtime_error("This build does not include the experimental detector");
#endif
            }
            if (!std::isfinite(seconds) || seconds < 0 || seconds > 28800 ||
                (seconds == 0 && (!appPath || !controlStdin || !ownerPID)) ||
                !std::isfinite(delay) || delay < 0 || delay > 150 || (mode == "tap" && !appPath && pid <= 0))
                throw std::runtime_error("Invalid duration, delay or process ID");
            if (controlStdin && !acousticThreshold)
                throw std::runtime_error("Processing control requires an explicit experimental acoustic detector");
            if (initialEnabledSpecified && !controlStdin)
                throw std::runtime_error("Initial processing selection requires --control-stdin 1");
            if (ownerPID && (ownerPID != getppid() || mode != "tap" || !controlStdin))
                throw std::runtime_error("Owner PID must identify the supervising parent of a controlled tap");
            if (controlHeartbeat && (!ownerPID || !controlStdin))
                throw std::runtime_error("Control heartbeat requires a supervising parent and control input");
            if (waitForSource && (!appPath || !controlHeartbeat))
                throw std::runtime_error("Waiting for playback requires a supervised application tap");
            if (routeLockPath && (!ownerPID || !appPath || !routeLockPath.isAbsolutePath || routeLockPath.length > 4096))
                throw std::runtime_error("Route ownership lock requires an absolute path and a supervised application tap");
            if (appPath && (mode != "tap" || pidSpecified))
                throw std::runtime_error("--app is only valid for tap and cannot be combined with --pid");
            NSBundle* app = appPath ? appForPath(appPath) : nil;
            if (app && [NSBundle.mainBundle.executablePath.stringByResolvingSymlinksInPath
                        hasPrefix:[app.bundlePath stringByAppendingString:@"/Contents/"]])
                throw std::runtime_error("Cannot select the forwarding application's own bundle");
            if (!std::isfinite(metricsMilliseconds) ||
                (metricsMilliseconds != 0 && (metricsMilliseconds < 50 || metricsMilliseconds > 1000)))
                throw std::runtime_error("Metrics interval must be 0 or between 50 and 1000ms");
            if (!std::isfinite(analysisStallMilliseconds) || analysisStallMilliseconds < 0 || analysisStallMilliseconds > 2000 ||
                (analysisStallMilliseconds > 0 && !analysisEnabled))
                throw std::runtime_error("Analysis stall must be 0–2000ms and requires --analysis 1");
            if (!std::isfinite(playbackStallMilliseconds) || playbackStallMilliseconds < 0 || playbackStallMilliseconds > 2000)
                throw std::runtime_error("Playback stall must be 0–2000ms");
            if (!std::isfinite(rebuilds) || rebuilds < 0 || rebuilds > 20 || std::floor(rebuilds) != rebuilds ||
                !std::isfinite(rebuildAfterMilliseconds) || rebuildAfterMilliseconds < 0 || rebuildAfterMilliseconds > 2000 ||
                (rebuildAfterMilliseconds > 0 && (!rebuilds || playbackStallMilliseconds ||
                    rebuildAfterMilliseconds < 300 || rebuildAfterMilliseconds / 1000 + 1 >= seconds)) ||
                (mode == "tone" && (rebuilds || rebuildAfterMilliseconds)))
                throw std::runtime_error("Route rebuilds require tap/bridge, an integer 0–20 limit, and an optional 300–2000ms injection with one second remaining; no playback-stall combination");
            std::unique_ptr<hearlo::RouteLock> routeLock;
            if (routeLockPath) routeLock = std::make_unique<hearlo::RouteLock>(routeLockPath.fileSystemRepresentation);
            run(mode, uid, seconds, pid, static_cast<UInt32>(delay * 48), metricsMilliseconds,
                analysisEnabled, static_cast<UInt32>(analysisStallMilliseconds), static_cast<UInt32>(playbackStallMilliseconds),
                static_cast<UInt32>(rebuilds), static_cast<UInt32>(rebuildAfterMilliseconds), workgroup, app, acousticThreshold,
                controlStdin, initiallyEnabled, static_cast<pid_t>(ownerPID), controlHeartbeat, strength, qwen, waitForSource);
            return 0;
        } catch (const OutputUnavailable& error) {
            emit(@{@"event":@"error", @"code":@"output_unavailable", @"message":@(error.what())});
            return 1;
        } catch (const std::exception& error) {
            emit(@{@"event":@"error", @"message":@(error.what())});
            return 1;
        }
    }
}
