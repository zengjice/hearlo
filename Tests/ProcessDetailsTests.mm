#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#include <stdexcept>

static constexpr AudioObjectID fakeObject = 0x7fff0011;
static pid_t fakePID = 0;
static AudioObjectPropertySelector failingProperty = 0;
static OSStatus failingStatus = noErr;
static unsigned reads = 0;

static OSStatus testProperty(AudioObjectID object, const AudioObjectPropertyAddress* address, UInt32 qualifierSize,
                             const void* qualifier, UInt32* size, void* value) {
    if (object != fakeObject)
        return AudioObjectGetPropertyData(object, address, qualifierSize, qualifier, size, value);
    ++reads;
    if (address->mSelector == failingProperty) return failingStatus;
    switch (address->mSelector) {
        case kAudioProcessPropertyPID: *static_cast<pid_t*>(value) = fakePID; return noErr;
        case kAudioProcessPropertyIsRunningOutput: *static_cast<UInt32*>(value) = 1; return noErr;
        case kAudioProcessPropertyBundleID:
            *static_cast<CFStringRef*>(value) = static_cast<CFStringRef>(CFRetain(CFSTR("com.gravtice.hearlo.metadata.test")));
            return noErr;
        default: throw std::runtime_error("Unexpected metadata property");
    }
}
#define AudioObjectGetPropertyData testProperty
#define main audioProbeMainForDetailsTests
#include "../Tools/AudioProbe/main.mm"
#undef main
#undef AudioObjectGetPropertyData

static void require(bool condition, const char* reason) { if (!condition) throw std::runtime_error(reason); }
static void passed(const char* name) { std::printf("PASS %s\n", name); }

int main(int argc, const char* argv[]) {
    (void)argc;
    @autoreleasepool {
        try {
            fakePID = getpid();
            NSString* path = [NSURL fileURLWithPath:@(argv[0])].URLByResolvingSymlinksInPath.path;
            hearlo::ProcessExclusionCache cache;
            cache.beginPoll("outside-selected-scope", {fakeObject});
            cache.remember(fakeObject, fakePID, path.fileSystemRepresentation, cache.watch(fakePID), [] { return true; });
            require(cache.size() == 1, "Prepare real process exclusion");
            require(!processDetails(fakeObject, &cache) && reads == 1, "Excluded metadata must read PID only");
            passed("stable_cached_exclusion");

            failingProperty = kAudioProcessPropertyBundleID;
            failingStatus = kAudioHardwareUnspecifiedError;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 1, "Do not query irrelevant outside properties");
            passed("cached_irrelevant_metadata_error");

            failingProperty = 0;
            ++fakePID;
            reads = 0;
            NSDictionary* changed = processDetails(fakeObject, &cache);
            require(changed && reads == 3 && cache.size() == 0 && [changed[@"pid"] intValue] == fakePID,
                    "PID change must invalidate exclusion and read all metadata");
            passed("pid_change_invalidates");

            reads = 0;
            NSDictionary* expected = @{@"id":@(fakeObject), @"pid":@(fakePID), @"playing":@YES,
                                       @"bundle_id":@"com.gravtice.hearlo.metadata.test"};
            require([processDetails(fakeObject) isEqualToDictionary:expected] && reads == 3, "Keep complete unfiltered metadata");
            passed("unfiltered_metadata");

            failingProperty = kAudioProcessPropertyPID;
            failingStatus = kAudioHardwareBadObjectError;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 1, "Missing PID must skip");
            passed("missing_pid");

            failingProperty = kAudioProcessPropertyIsRunningOutput;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 2, "Missing output object must skip");
            passed("missing_output_object");

            failingProperty = kAudioProcessPropertyBundleID;
            failingStatus = kAudioHardwareUnspecifiedError;
            bool failed = false;
            try { (void)processDetails(fakeObject, &cache); } catch (const std::runtime_error&) { failed = true; }
            require(failed, "Preserve relevant metadata failures");
            passed("uncached_error_preserved");
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
