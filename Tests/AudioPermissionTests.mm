#import <Foundation/Foundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>

static OSStatus createStatus, writeStatus, destroyStatus;
static bool supplyObject = true, blockWrite = false;
static unsigned created, written, destroyed;
static void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

static void checkDescription(CATapDescription* description) API_AVAILABLE(macos(14.2)) {
    require(description.processes.count == 0 && !description.exclusive, "Tap must not select any process");
    require(description.privateTap && description.muteBehavior == CATapUnmuted, "Permission setup must not mute or publish a tap");
}
static OSStatus fakeCreate(CATapDescription* description, AudioObjectID* object) API_AVAILABLE(macos(14.2)) {
    ++created; checkDescription(description);
    *object = supplyObject ? 42 : kAudioObjectUnknown;
    return createStatus;
}
static OSStatus fakeWrite(AudioObjectID object, const AudioObjectPropertyAddress* property,
                          UInt32 qualifierSize, const void*, UInt32 size, const void* value) API_AVAILABLE(macos(14.2)) {
    ++written;
    require(object == 42 && property->mSelector == kAudioTapPropertyDescription &&
        property->mScope == kAudioObjectPropertyScopeGlobal && qualifierSize == 0 && size == sizeof(CFTypeRef), "Unexpected permission write");
    checkDescription((__bridge CATapDescription*)*static_cast<CFTypeRef const*>(value));
    if (blockWrite) {
        std::printf("waiting %d\n", getpid()); std::fflush(stdout);
        for (;;) pause();
    }
    return writeStatus;
}
static OSStatus fakeDestroy(AudioObjectID object) {
    ++destroyed; require(object == 42, "Cleanup must target only the created object"); return destroyStatus;
}

#define AudioHardwareCreateProcessTap fakeCreate
#define AudioObjectSetPropertyData fakeWrite
#define AudioHardwareDestroyProcessTap fakeDestroy
#define main permissionMain
#include "../Tools/AudioPermission/main.mm"
#undef main

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        const char* request[]{"test-permission", "--request"};
        if (argc == 2 && std::strcmp(argv[1], "--block") == 0) {
            blockWrite = true;
            return permissionMain(2, request);
        }
        try {
            const char* invalid[]{"test-permission", "--unknown"};
            require(permissionMain(1, invalid) == 2 && permissionMain(2, invalid) == 2 && created == 0, "Missing/invalid request must not call CoreAudio");
            struct Scenario { const char* name; OSStatus create, write, destroy; bool object; unsigned writes, destroys; int exit; };
            const Scenario scenarios[]{
                {"request_finished", 0, 0, 0, true, 1, 1, 0},
                {"create_failed", -1, 0, 0, false, 0, 0, 1},
                {"partial_create_cleanup", -1, 0, 0, true, 0, 1, 1},
                {"invalid_created_object", 0, 0, 0, false, 0, 0, 1},
                {"write_failed_cleanup", 0, -1, 0, true, 1, 1, 1},
                {"cleanup_failed", 0, 0, -1, true, 1, 1, 1}
            };
            for (const auto& scenario : scenarios) {
                createStatus = scenario.create; writeStatus = scenario.write; destroyStatus = scenario.destroy;
                supplyObject = scenario.object; created = written = destroyed = 0;
                require(permissionMain(2, request) == scenario.exit, "Incorrect request outcome");
                require(created == 1 && written == scenario.writes && destroyed == scenario.destroys, "Incorrect API call/cleanup counts");
                std::printf("PASS %s\n", scenario.name);
            }
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
    }
}
