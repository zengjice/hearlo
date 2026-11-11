#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#include "MeasurementBuffer.hpp"
#include <mach/mach_time.h>
#include <sys/stat.h>
#include <poll.h>
#include <unistd.h>
#include <chrono>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <map>
#include <string>
#include <thread>

namespace {
using namespace hearlo::measurement;
volatile sig_atomic_t interrupted = 0;
void signalHandler(int) { interrupted = 1; }
void check(OSStatus status, const char* operation) {
    if (status != noErr) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}
AudioObjectPropertyAddress address(AudioObjectPropertySelector selector,
                                    AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    return {selector, scope, kAudioObjectPropertyElementMain};
}
template <typename T> T get(AudioObjectID object, AudioObjectPropertySelector selector,
                            AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    T result{}; UInt32 bytes = sizeof(result); auto a = address(selector, scope);
    check(AudioObjectGetPropertyData(object, &a, 0, nullptr, &bytes, &result), "Read property");
    if (bytes != sizeof(result)) throw std::runtime_error("Unexpected property size");
    return result;
}
std::vector<std::byte> propertyBytes(AudioObjectID object, AudioObjectPropertySelector selector,
                                   AudioObjectPropertyScope scope) {
    auto a = address(selector, scope); UInt32 bytes = 0;
    check(AudioObjectGetPropertyDataSize(object, &a, 0, nullptr, &bytes), "Read property size");
    std::vector<std::byte> result(bytes);
    check(AudioObjectGetPropertyData(object, &a, 0, nullptr, &bytes, result.data()), "Read property data");
    if (bytes != result.size()) throw std::runtime_error("Property changed during query");
    return result;
}
UInt32 channels(AudioDeviceID device, AudioObjectPropertyScope scope) {
    const auto bytes = propertyBytes(device, kAudioDevicePropertyStreamConfiguration, scope);
    const auto* layout = reinterpret_cast<const AudioBufferList*>(bytes.data());
    UInt32 count = 0;
    for (UInt32 i = 0; i < layout->mNumberBuffers; ++i) count += layout->mBuffers[i].mNumberChannels;
    return count;
}
void emit(FILE* stream, NSDictionary* value) {
    NSError* error = nil;
    NSData* bytes = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:&error];
    if (!bytes || fwrite(bytes.bytes, 1, bytes.length, stream) != bytes.length || fputc('\n', stream) == EOF || fflush(stream))
        throw std::runtime_error("Cannot write measurement metadata");
}
struct Device {
    AudioDeviceID id;
    UInt32 rate, quantum, channelCount;
    std::vector<AudioStreamID> streams;
    NSDictionary* description;
};
Device device(NSString* uid, bool input) {
    auto a = address(kAudioHardwarePropertyTranslateUIDToDevice);
    CFStringRef key = (__bridge CFStringRef)uid;
    AudioDeviceID id = 0; UInt32 bytes = sizeof(id);
    check(AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, sizeof(key), &key, &bytes, &id), "Find explicit device");
    if (!id) throw std::runtime_error("Requested device is unavailable");
    const auto transport = get<UInt32>(id, kAudioDevicePropertyTransportType);
    if (get<AudioClassID>(id, kAudioObjectPropertyClass) == kAudioAggregateDeviceClassID ||
        transport == kAudioDeviceTransportTypeVirtual ||
        [uid hasPrefix:@"com.gravtice.hearlo."] || [uid hasPrefix:@"com.hearlo."])
        throw std::runtime_error("Measurement requires separate physical input and output devices");
    const auto scope = input ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput;
    const auto opposite = input ? kAudioObjectPropertyScopeOutput : kAudioObjectPropertyScopeInput;
    const auto count = channels(id, scope);
    if (!count || count > 32 || channels(id, opposite))
        throw std::runtime_error("This measurement tool currently requires input-only and output-only devices");
    const auto rate = get<Float64>(id, kAudioDevicePropertyNominalSampleRate);
    const auto quantum = get<UInt32>(id, kAudioDevicePropertyBufferFrameSize);
    if ((rate != 44100 && rate != 48000) || quantum < 64 || quantum > 2048 || !get<UInt32>(id, kAudioDevicePropertyDeviceIsAlive))
        throw std::runtime_error("Unsupported sample rate, callback size or disconnected device");
    const auto raw = propertyBytes(id, kAudioDevicePropertyStreams, scope);
    if (raw.empty() || raw.size() % sizeof(AudioStreamID)) throw std::runtime_error("Invalid stream list");
    std::vector<AudioStreamID> streams(raw.size() / sizeof(AudioStreamID));
    std::memcpy(streams.data(), raw.data(), raw.size());
    for (const auto stream : streams) {
        const auto f = get<AudioStreamBasicDescription>(stream, kAudioStreamPropertyVirtualFormat);
        const bool planar = f.mFormatFlags & kAudioFormatFlagIsNonInterleaved;
        if (f.mFormatID != kAudioFormatLinearPCM || !(f.mFormatFlags & kAudioFormatFlagIsFloat) ||
            (f.mFormatFlags & kAudioFormatFlagIsBigEndian) || f.mBitsPerChannel != 32 || f.mSampleRate != rate ||
            f.mFramesPerPacket != 1 || !f.mChannelsPerFrame ||
            f.mBytesPerFrame != sizeof(float) * (planar ? 1 : f.mChannelsPerFrame))
            throw std::runtime_error("Measurement requires native Float32 PCM without format conversion");
    }
    NSString* name = CFBridgingRelease(get<CFStringRef>(id, kAudioObjectPropertyName));
    NSDictionary* description = @{@"uid":uid, @"id":@(id), @"name":name ?: @"",
        @"sample_rate":@(rate), @"quantum":@(quantum), @"channels":@(count), @"transport":@(transport)};
    return {id, static_cast<UInt32>(rate), quantum, count, std::move(streams), description};
}
NSDictionary* defaults() {
    return @{@"input":@(get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice)),
             @"output":@(get<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice))};
}
struct Session {
    AudioDeviceID id;
    AudioDeviceIOProcID io = nullptr;
    bool started = false;
    std::atomic<bool>& changed;
    std::vector<std::pair<AudioObjectID, AudioObjectPropertyAddress>> watches;
    Session(AudioDeviceID device, std::atomic<bool>& flag) : id(device), changed(flag) {}
    static OSStatus listener(AudioObjectID, UInt32, const AudioObjectPropertyAddress*, void* value) {
        static_cast<std::atomic<bool>*>(value)->store(true); return noErr;
    }
    void watch(AudioObjectID object, AudioObjectPropertySelector selector) {
        auto a = address(selector);
        check(AudioObjectAddPropertyListener(object, &a, listener, &changed), "Watch measurement format");
        watches.push_back({object, a});
    }
    void prepare(const Device& d, AudioDeviceIOProc callback, void* state) {
        for (auto selector : std::array<AudioObjectPropertySelector, 3>{kAudioDevicePropertyNominalSampleRate,
                kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyDeviceIsAlive})
            watch(id, selector);
        for (const auto stream : d.streams) watch(stream, kAudioStreamPropertyVirtualFormat);
        check(AudioDeviceCreateIOProcID(id, callback, state, &io), "Create measurement callback");
    }
    void start() { check(AudioDeviceStart(id, io), "Start explicit measurement device"); started = true; }
    void stop() { if (started) { check(AudioDeviceStop(id, io), "Stop measurement device"); started = false; } }
    ~Session() {
        OSStatus failure = noErr;
        if (started) failure = AudioDeviceStop(id, io);
        if (io && AudioDeviceDestroyIOProcID(id, io) != noErr) failure = -1;
        for (const auto& watch : watches)
            if (AudioObjectRemovePropertyListener(watch.first, &watch.second, listener, &changed) != noErr) failure = -1;
        if (failure != noErr) std::_Exit(1);
    }
};
struct IOState { InputRecording& input; StimulusPlayback& output; std::atomic<bool>& changed; };
OSStatus inputCallback(AudioObjectID, const AudioTimeStamp*, const AudioBufferList* input,
                       const AudioTimeStamp* time, AudioBufferList*, const AudioTimeStamp*, void* state) {
    auto& context = *static_cast<IOState*>(state);
    if (!context.changed.load()) context.input.record(input, time);
    return noErr;
}
OSStatus outputCallback(AudioObjectID, const AudioTimeStamp*, const AudioBufferList*,
                        const AudioTimeStamp*, AudioBufferList* output, const AudioTimeStamp* time, void* state) {
    auto& context = *static_cast<IOState*>(state);
    if (context.changed.load()) clear(output);
    else context.output.render(output, time);
    return noErr;
}
void authorizeMicrophone() {
    auto status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (status == AVAuthorizationStatusNotDetermined) {
        auto semaphore = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL) { dispatch_semaphore_signal(semaphore); }];
        if (dispatch_semaphore_wait(semaphore, dispatch_time(DISPATCH_TIME_NOW, 45 * NSEC_PER_SEC)))
            throw std::runtime_error("Microphone permission was not completed within 45 seconds");
        status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    }
    if (status != AVAuthorizationStatusAuthorized) throw std::runtime_error("Microphone permission is not authorized");
}
NSArray* timestamps(const BlockLog& log) {
    NSMutableArray* rows = [NSMutableArray arrayWithCapacity:log.blockCount];
    for (size_t i = 0; i < log.blockCount; ++i) {
        const auto& b = log.blocks[i];
        [rows addObject:@[@(b.frame), @(b.count), @(b.sampleTime), @(b.hostTicks)]];
    }
    return rows;
}
void measure(const Device& input, const Device& output, NSString* path) {
    struct stat pipeStatus{};
    if (fstat(STDOUT_FILENO, &pipeStatus) || !S_ISFIFO(pipeStatus.st_mode))
        throw std::runtime_error("Capture output must be a pipe to the in-memory analyzer");
    NSData* data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    if (!data || data.length % sizeof(float) || data.length < input.rate * 2 * sizeof(float) ||
        data.length > input.rate * 40 * sizeof(float)) throw std::runtime_error("Stimulus must contain 2 to 40 seconds of Float32 PCM");
    std::vector<float> signal(data.length / sizeof(float));
    std::memcpy(signal.data(), data.bytes, data.length);
    InputRecording capture(input.quantum, input.rate * 45, input.channelCount);
    StimulusPlayback source(output.quantum, output.rate * 60, output.channelCount, std::move(signal));
    authorizeMicrophone();
    const auto originalDefaults = defaults();
    std::atomic<bool> changed{false};
    IOState context{capture, source, changed};
    Session microphone(input.id, changed), speaker(output.id, changed);
    speaker.prepare(output, outputCallback, &context);
    microphone.prepare(input, inputCallback, &context);
    auto healthy = [&] {
        if (interrupted || changed || source.log.failure != Failure::none || capture.log.failure != Failure::none)
            throw std::runtime_error("Measurement interrupted, format changed, or callback rejected data");
    };
    auto awaitFrames = [&](const BlockLog& log) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!log.frameCount.load(std::memory_order_acquire)) {
            healthy();
            if (std::chrono::steady_clock::now() > end) throw std::runtime_error("No measurement callbacks");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    };
    if (![input.description isEqual:device(input.description[@"uid"], true).description] ||
        ![output.description isEqual:device(output.description[@"uid"], false).description])
        throw std::runtime_error("Device configuration changed before measurement started");
    healthy(); speaker.start(); awaitFrames(source.log);
    emit(stderr, @{@"event":@"source_ready", @"pid":@(getpid())});
    const auto setupDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (true) {
        healthy();
        if (std::chrono::steady_clock::now() > setupDeadline) throw std::runtime_error("GO was not received within 15 seconds");
        pollfd request{STDIN_FILENO, POLLIN, 0};
        const auto status = poll(&request, 1, 20);
        if (status < 0 && errno != EINTR) throw std::runtime_error("Cannot read measurement control pipe");
        if (status > 0) {
            char command[3]{};
            if (read(STDIN_FILENO, command, sizeof(command)) != sizeof(command) || std::memcmp(command, "GO\n", 3))
                throw std::runtime_error("Expected exactly GO followed by a newline");
            break;
        }
    }
    microphone.start(); awaitFrames(capture.log); source.requested.store(true, std::memory_order_release);
    emit(stderr, @{@"event":@"capture_started", @"channel":@0});
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(43);
    while (true) {
        healthy();
        if (std::chrono::steady_clock::now() > end) throw std::runtime_error("Measurement audio did not finish");
        pollfd control{STDIN_FILENO, POLLIN, 0};
        if (poll(&control, 1, 0) > 0) throw std::runtime_error("Measurement controller disconnected or sent unexpected data");
        const auto start = source.startFrame.load(std::memory_order_acquire);
        if (start != StimulusPlayback::notStarted && source.log.frameCount.load(std::memory_order_acquire) >= start + source.signal.size()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    speaker.stop(); microphone.stop(); healthy();
    if (![originalDefaults isEqual:defaults()] || ![input.description isEqual:device(input.description[@"uid"], true).description] ||
        ![output.description isEqual:device(output.description[@"uid"], false).description])
        throw std::runtime_error("Measurement device configuration changed");
    mach_timebase_info_data_t timebase{}; check(mach_timebase_info(&timebase), "Read mach timebase");
    const auto count = capture.log.frameCount.load();
    emit(stdout, @{@"schema":@1, @"sample_rate":@(input.rate), @"sample_count":@(count),
        @"capture_channels":@1, @"selected_input_channel":@0, @"capture":input.description, @"source":output.description,
        @"signal_frames":@(source.signal.size()), @"source_start_frame":@(source.startFrame.load()),
        @"output_frame_count":@(source.log.frameCount.load()), @"timebase":@[@(timebase.numer), @(timebase.denom)],
        @"input_blocks":timestamps(capture.log), @"output_blocks":timestamps(source.log),
        @"defaults_unchanged":@YES, @"format_changed":@NO});
    if (fwrite(capture.samples.data(), sizeof(float), count, stdout) != count || fflush(stdout))
        throw std::runtime_error("Cannot deliver complete capture to analyzer");
    std::fill(capture.samples.begin(), capture.samples.end(), 0.f);
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            signal(SIGINT, signalHandler); signal(SIGTERM, signalHandler); signal(SIGPIPE, SIG_IGN);
            if (argc < 2) throw std::runtime_error("Usage: HearloLatencyProbe inspect|measure --input UID --output UID [--stimulus FLOAT32_FILE --allow-microphone]");
            const std::string mode(argv[1]);
            std::map<std::string, std::string> options; bool allowed = false;
            for (int i = 2; i < argc; ++i) {
                const std::string key(argv[i]);
                if (key == "--allow-microphone" && !allowed) { allowed = true; continue; }
                if ((key != "--input" && key != "--output" && key != "--stimulus") || i + 1 == argc || options.count(key))
                    throw std::runtime_error("Unknown, duplicate or incomplete option");
                options.emplace(key, argv[++i]);
            }
            if ((mode != "inspect" && mode != "measure") || !options.count("--input") || !options.count("--output"))
                throw std::runtime_error("Select explicit input and output UIDs and a valid mode");
            if (mode == "inspect" && (allowed || options.count("--stimulus"))) throw std::runtime_error("Inspect does not accept recording options");
            if (mode == "measure" && (!allowed || !options.count("--stimulus")))
                throw std::runtime_error("Measurement requires an explicit --allow-microphone and stimulus");
            const auto input = device(@(options.at("--input").c_str()), true);
            const auto output = device(@(options.at("--output").c_str()), false);
            if (input.rate != output.rate) throw std::runtime_error("Input and output nominal rates must match; no device settings are changed");
            if (mode == "inspect") {
                emit(stdout, @{@"event":@"inspection", @"input":input.description, @"output":output.description,
                    @"microphone_authorization":@([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]),
                    @"audio_started":@NO, @"defaults":defaults()});
            } else measure(input, output, @(options.at("--stimulus").c_str()));
            return 0;
        } catch (const std::exception& error) {
            try { emit(stderr, @{@"event":@"error", @"message":@(error.what())}); } catch (...) {}
            return 1;
        }
    }
}
