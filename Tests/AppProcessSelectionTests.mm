#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/CATapDescription.h>
#include <thread>
#include <stdexcept>

static constexpr AudioObjectID memberObject = 0x7fff0021, testTap = 0x7fff0022;
static pid_t boundPID;
static AudioObjectID translatedObject = memberObject;
static OSStatus bindingError = noErr;
static CATapDescription* tapDescription;
static unsigned tapWrites = 0, bindingReads = 0;
static std::thread::id controlThread;

static void require(bool condition, const char* reason) { if (!condition) throw std::runtime_error(reason); }
static void passed(const char* name) { std::printf("PASS %s\n", name); }
static CATapDescription* copyTap(CATapDescription* source) {
    CATapDescription* result = [[CATapDescription alloc] initStereoMixdownOfProcesses:source.processes];
    result.UUID = source.UUID;
    result.privateTap = source.isPrivate;
    result.exclusive = source.isExclusive;
    result.muteBehavior = source.muteBehavior;
    if (@available(macOS 26.0, *)) {
        result.bundleIDs = source.bundleIDs;
        result.processRestoreEnabled = source.isProcessRestoreEnabled;
    }
    return result;
}
static OSStatus testRead(AudioObjectID object, const AudioObjectPropertyAddress* property, UInt32 qualifierSize,
                         const void* qualifier, UInt32* size, void* value) {
    if (object == memberObject && property->mSelector == kAudioProcessPropertyPID) {
        ++bindingReads;
        if (bindingError) return bindingError;
        *static_cast<pid_t*>(value) = boundPID;
        return noErr;
    }
    if (object == kAudioObjectSystemObject && property->mSelector == kAudioHardwarePropertyTranslatePIDToProcessObject) {
        ++bindingReads;
        *static_cast<AudioObjectID*>(value) = translatedObject;
        return noErr;
    }
    if (object == testTap && property->mSelector == kAudioTapPropertyDescription) {
        *static_cast<CFTypeRef*>(value) = CFBridgingRetain(copyTap(tapDescription));
        return noErr;
    }
    return AudioObjectGetPropertyData(object, property, qualifierSize, qualifier, size, value);
}
static OSStatus testWrite(AudioObjectID object, const AudioObjectPropertyAddress* property, UInt32 qualifierSize,
                          const void* qualifier, UInt32 size, const void* value) {
    if (object == testTap && property->mSelector == kAudioTapPropertyDescription) {
        require(std::this_thread::get_id() == controlThread, "Tap write escaped control thread");
        tapDescription = copyTap((__bridge CATapDescription*)*static_cast<const CFTypeRef*>(value));
        ++tapWrites;
        return noErr;
    }
    return AudioObjectSetPropertyData(object, property, qualifierSize, qualifier, size, value);
}
#define AudioObjectGetPropertyData testRead
#define AudioObjectSetPropertyData testWrite
#define main audioProbeMainForSelectionTests
#include "../Tools/AudioProbe/main.mm"
#undef main
#undef AudioObjectGetPropertyData
#undef AudioObjectSetPropertyData
#include <poll.h>

static AppProcessSelection candidate(pid_t pid) {
    AppProcessSelection selection;
    selection.push_back({@{@"id":@(memberObject), @"pid":@(pid), @"executable":@"/test/Contents/member"},
                        std::make_unique<hearlo::ProcessExclusionCache::Watch>(pid)});
    return selection;
}
template<class Predicate> static void until(Predicate predicate) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < end) {
        if (predicate()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error("Timed out waiting for owned process");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--child") {
        write(STDOUT_FILENO, "R", 1);
        char command = 0;
        if (read(STDIN_FILENO, &command, 1) == 1 && command == 'E') execl("/bin/sleep", "sleep", "10", nullptr);
        return 0;
    }
    @autoreleasepool {
        try {
            controlThread = std::this_thread::get_id();
            boundPID = getpid();
            tapDescription = [[CATapDescription alloc] initStereoMixdownOfProcesses:@[]];
            tapDescription.privateTap = YES;
            tapDescription.exclusive = NO;
            tapDescription.muteBehavior = CATapMutedWhenTapped;
            NSArray* previous = nil;
            auto selected = candidate(boundPID);
            updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected);
            require(tapWrites == 1 && previous.count == 1 && bindingReads == 2, "Live identity was not revalidated and applied");
            require(tapDescription.isPrivate && !tapDescription.isExclusive && tapDescription.muteBehavior == CATapMutedWhenTapped,
                    "Tap scope or mute policy changed");
            passed("live_binding_and_private_inclusive_tap");
            updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected);
            require(tapWrites == 1 && bindingReads == 4, "Unchanged set rewrote Tap or skipped binding check");
            passed("stable_set_revalidated_without_write");

            ++boundPID;
            updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected);
            require(tapWrites == 2 && previous.count == 0 && selected.empty(), "Reused audio object retained old PID");
            passed("changed_pid_clears_selection");
            boundPID = getpid();
            selected = candidate(boundPID);
            translatedObject = memberObject + 10;
            require(currentAppProcesses(selected).count == 0 && selected.empty(), "Changed inverse binding retained old object");
            translatedObject = memberObject;
            passed("changed_audio_object_rejected");

            selected = candidate(boundPID);
            bindingError = kAudioHardwareBadObjectError;
            require(currentAppProcesses(selected).count == 0 && selected.empty(), "Removed audio object survived");
            passed("removed_object_rejected");
            selected = candidate(boundPID);
            bindingError = kAudioHardwareUnspecifiedError;
            bool failed = false;
            try { updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected); }
            catch (const std::runtime_error&) { failed = true; }
            require(failed && tapWrites == 2, "Unexpected binding failure hidden or changed Tap");
            bindingError = noErr;
            passed("unexpected_error_stops_before_tap_write");

            for (const bool execute : {false, true}) {
                NSTask* child = [NSTask new];
                NSPipe* input = [NSPipe pipe]; NSPipe* output = [NSPipe pipe];
                child.executableURL = [NSURL fileURLWithPath:@(argv[0])].URLByResolvingSymlinksInPath;
                child.arguments = @[@"--child"];
                child.standardInput = input; child.standardOutput = output;
                NSError* error = nil;
                require([child launchAndReturnError:&error], "Cannot start identity test child");
                @try {
                    pollfd ready{output.fileHandleForReading.fileDescriptor, POLLIN, 0};
                    require(poll(&ready, 1, 2000) > 0, "Child not ready");
                    char value = 0; require(read(ready.fd, &value, 1) == 1 && value == 'R', "Invalid child readiness");
                    boundPID = child.processIdentifier;
                    selected = candidate(boundPID);
                    updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected);
                    require(previous.count == 1, "Child was not selected");
                    if (execute) [input.fileHandleForWriting writeData:[@"E" dataUsingEncoding:NSUTF8StringEncoding]];
                    else { [child terminate]; [child waitUntilExit]; }
                    until([&] { return !selected.front().lifetime->unchanged(); });
                    const auto readsBefore = bindingReads;
                    updateAppTap(testTap, NSBundle.mainBundle, &previous, 1, selected);
                    require(previous.count == 0 && selected.empty() && readsBefore == bindingReads,
                            "Invalid lifetime reached binding reads or remained tapped");
                    passed(execute ? "same_pid_exec_clears_tap" : "process_exit_clears_tap");
                } @finally { if (child.running) [child terminate]; [child waitUntilExit]; }
            }
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
