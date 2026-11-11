#import <Foundation/Foundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#include "../AudioProbe/ProcessExitWatch.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

static int requestPermission() {
    if (@available(macOS 14.2, *)) {
        auto* description = [[CATapDescription alloc] initStereoMixdownOfProcesses:@[]];
        description.name = @"Hearlo system audio permission";
        description.privateTap = YES;
        description.exclusive = NO;
        description.muteBehavior = CATapUnmuted;
        if (@available(macOS 26.0, *)) description.processRestoreEnabled = NO;
        AudioObjectID tap = kAudioObjectUnknown;
        OSStatus status = AudioHardwareCreateProcessTap(description, &tap);
        if (status == noErr && tap != kAudioObjectUnknown) {
            const AudioObjectPropertyAddress property{kAudioTapPropertyDescription,
                kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
            CFTypeRef value = (__bridge CFTypeRef)description;
            status = AudioObjectSetPropertyData(tap, &property, 0, nullptr, sizeof(value), &value);
        } else if (status == noErr) {
            status = kAudioHardwareUnspecifiedError;
        }
        const OSStatus cleanup = tap == kAudioObjectUnknown ? noErr : AudioHardwareDestroyProcessTap(tap);
        // API completion is not proof of the user's TCC decision.
        return status == noErr && cleanup == noErr ? 0 : 1;
    }
    return 1;
}

int main(int argc, const char* argv[]) {
    if (argc != 2 || std::strcmp(argv[1], "--request") != 0) {
        std::fprintf(stderr, "Usage: HearloAudioPermission --request\n");
        return 2;
    }
    @autoreleasepool {
        try {
            const pid_t parent = getppid();
            if (parent <= 1) return 2;
            hearlo::ProcessExitWatch owner(parent);
            std::atomic<bool> finished{false};
            std::thread watcher([&] {
                while (!finished.load()) {
                    try { if (owner.exited()) _exit(2); }
                    catch (...) { _exit(2); }
                    usleep(100000);
                }
            });
            const int result = requestPermission();
            finished.store(true);
            watcher.join();
            return result;
        } catch (const std::exception&) { return 2; }
    }
}
